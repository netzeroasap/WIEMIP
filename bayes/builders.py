"""
Hierarchical process model in the (B, tau, rho, eta_p, delta_p, omega_p)
parameterisation of PAPERS/LandBayes.pdf, extended with additive processes.

For an ESM quantity X_m (e.g. beta_land) with multiplicative processes p
and additive processes q, each switched on/off by the lookup L_m:

    Level 1   X_hat_m = X_m                                 (V = 0 by default)
    Level 2   X_m = B_m * prod_p (eta^p_m)^{L^p_m} + sum_q L^q_m delta^q_m
    Level 3a  baseline_scale="log":    log B_m = log B + u_m + u_common
              baseline_scale="linear":     B_m =     B + u_m + u_common
                  u_common ~ N(0, rho tau^2)
                  u_m      ~ N(0, (1 - rho) tau^2)
    Level 3b  log eta^p_m = log eta_p + d^p_m + d^p_common
                  d^p_common ~ N(0, rho omega_p^2)
                  d^p_m      ~ N(0, (1 - rho) omega_p^2)
              delta^q_m = delta_q + e^q_m + e^q_common
                  e^q_common ~ N(0, rho omega_q^2)
                  e^q_m      ~ N(0, (1 - rho) omega_q^2)

The same rho is shared between the baseline and every process (eqs. 9-10).
The real-world value is  X = B * prod_p eta_p + sum_q delta_q.

prior_on="baseline" (default) puts the prior on B (log B for a log
baseline). prior_on="total" puts it on the real-world X instead (log X
for a log baseline) and derives the baseline:
    log B = log X - sum_p log eta_p                  (log baseline)
        B = (X - sum_q delta_q) / prod_p eta_p       (linear baseline)
The map (B, eta, delta) <-> (X, eta, delta) is a change of variables, so
this is the same likelihood with a different (and usually more intuitive)
prior: X is something people have a feel for; B, the value with every
process switched off, is a counterfactual.

With only multiplicative processes and a log baseline this is exactly the
paper's model (likelihood in log space). Additive processes are defined in
the units of X, so whenever they are present the likelihood is in linear
space.

Default priors: log B ~ N(0, 10) (Table 1) or, for a linear baseline,
B ~ N(0, 100); tau ~ HalfNormal(0.5) (Table 1; for a linear baseline tau
is in units of X, so set it); rho ~ Beta(2, 2) (Table 1). Process priors
are process-specific; the defaults (log eta ~ N(0, 0.5), omega_p ~
HalfNormal(0.25); delta ~ N(0, 50), omega_q ~ HalfNormal(5)) are
placeholders and should be set per process.
"""

import numpy as np
import pymc as pm
import pytensor.tensor as pt


DEFAULT_LOG_B = {"mu": 0.0, "sigma": 10.0}
DEFAULT_LINEAR_B = {"mu": 0.0, "sigma": 100.0}
DEFAULT_LOG_X = DEFAULT_LOG_B
DEFAULT_LINEAR_X = DEFAULT_LINEAR_B
DEFAULT_TAU = {"sigma": 0.5}
DEFAULT_RHO = {"alpha": 2.0, "beta": 2.0}
DEFAULT_LOG_ETA = {"mu": 0.0, "sigma": 0.5}
DEFAULT_OMEGA_MULT = {"sigma": 0.25}
DEFAULT_DELTA = {"mu": 0.0, "sigma": 50.0}
DEFAULT_OMEGA_ADD = {"sigma": 5.0}
DEFAULT_KAPPA = {"mu": 0.0, "sigma": 1.0}


# ----------------------------------------------------------------------
# Prior helpers
#
# Every prior argument accepts
#   * a number   -> held fixed at that value
#   * a dict     -> parameters for the default distribution family
#   * a callable -> called as spec(name), must return a PyMC variable
# ----------------------------------------------------------------------
def _normal(name, spec, default):
    if isinstance(spec, (int, float)):
        return float(spec)
    if callable(spec):
        return spec(name)
    spec = {**default, **(spec or {})}
    return pm.Normal(name, mu=spec["mu"], sigma=spec["sigma"])


def _halfnormal(name, spec, default):
    if isinstance(spec, (int, float)):
        return float(spec)
    if callable(spec):
        return spec(name)
    spec = {**default, **(spec or {})}
    return pm.HalfNormal(name, sigma=spec["sigma"])


def _beta(name, spec, default):
    if isinstance(spec, (int, float)):
        return float(spec)
    if callable(spec):
        return spec(name)
    spec = {**default, **(spec or {})}
    return pm.Beta(name, alpha=spec["alpha"], beta=spec["beta"])


def _stack(name, values, dims):
    return pm.Deterministic(
        name, pt.stack([pt.as_tensor_variable(v) for v in values]), dims=dims
    )


def _lookup(lookup_table, processes, models):
    return (
        lookup_table.sel(process=processes, model=models)
        .transpose("process", "model")
        .values.astype(float)
    )  # (N_proc, M)


def _pinned_entries(pinned, mult, add, models, var_name):
    """Validate `pinned` and turn it into index arrays (see
    build_vectorized_process_model). Returns None if nothing is pinned."""
    if pinned is None:
        return None
    procs = [str(p) for p in pinned["process"]]
    names = [str(m) for m in pinned["model"]]
    value = np.asarray(pinned["value"], dtype=float)
    n = len(procs)
    if len(names) != n or value.shape != (n,):
        raise ValueError(f"{var_name} pinned: process, model and value must have the same length")
    if n == 0:
        return None
    cov = pinned.get("covariate")
    if cov is not None:
        cov = np.asarray(cov, dtype=float)
        if cov.shape != (n,):
            raise ValueError(f"{var_name} pinned: covariate must have one value per entry")
    if not np.all(np.isfinite(value)) or (cov is not None and not np.all(np.isfinite(cov))):
        raise ValueError(f"{var_name} pinned: values and covariate must be finite")
    if all(p in mult for p in procs):
        kind, plist = "multiplicative", mult
    elif all(p in add for p in procs):
        kind, plist = "additive", add
    else:
        raise ValueError(f"{var_name} pinned: processes {sorted(set(procs))} must all be "
                         f"multiplicative {mult} or all additive {add}")
    pairs = list(zip(procs, names))
    dup = sorted({f"{m}/{p}" for p, m in pairs if pairs.count((p, m)) > 1})
    if dup:
        raise ValueError(f"{var_name} pinned: more than one exact value for {dup}")
    models = [str(m) for m in models]
    matched = np.array([m in models for m in names])
    return {
        "kind": kind,
        "p_idx": np.array([plist.index(p) for p in procs]),
        "m_idx": np.array([models.index(m) if m in models else 0 for m in names]),
        "matched": matched,
        "value": value,
        "covariate": cov,
        "kappa": pinned.get("kappa"),
        "name": pinned.get("name") or f"{var_name}_pinned",
    }


def _apply_pinned(pin, dev_matrix, theta, common, sd_proc, kappa):
    """Set the pinned (process, model) deviations and add their density.

    dev_matrix : (N_proc, M) sampled deviations (d_m or e_m)
    theta, common : (N_proc,) log eta_p / delta_p and the shared bias
    sd_proc : (N_proc,) sqrt(1 - rho) * omega_p
    """
    p, m, hit = pin["p_idx"], pin["m_idx"], pin["matched"]
    target = pt.as_tensor_variable(pin["value"])
    if kappa is not None:
        target = target - kappa * pin["covariate"]
    dev = target - theta[p] - common[p]  # the model's own deviation, implied exactly
    pm.Potential(
        f"{pin['name']}_lik",
        pt.sum(pm.logp(pm.Normal.dist(0.0, sd_proc[p]), dev)),
    )
    if hit.any():
        dev_matrix = pt.set_subtensor(dev_matrix[p[hit], m[hit]], dev[hit])
    return dev_matrix


def build_vectorized_process_model(
    X_m,
    lookup_table=None,
    multiplicative_processes=None,
    additive_processes=None,
    baseline_scale="log",
    B_prior=None,
    tau=None,
    rho=None,
    log_eta_priors=None,
    delta_priors=None,
    omega=None,
    likelihood_noise=0.0,
    var_name="X",
    prior_on="baseline",
    X_prior=None,
    pinned=None,
):
    """
    Build the LandBayes hierarchical model for one quantity.

    Parameters
    ----------
    X_m : xr.DataArray, dims ("model",)
        Per-ESM estimates X_hat_m. Must be > 0 if baseline_scale="log" and
        there are no additive processes (likelihood is then in log space).
    lookup_table : xr.DataArray, dims ("model", "process") in either order
        L_m in {0, 1}: whether ESM m includes each process.
    multiplicative_processes : list of str
        Processes that scale the baseline: factor eta_p.
    additive_processes : list of str
        Processes that add to X: offset delta_q, in units of X.
    baseline_scale : {"log", "linear"}
        "log": prior is on log B, and tau is a log-space error (B > 0).
        "linear": prior is on B itself, and tau is in units of X (use this
        for quantities that can be negative, e.g. gamma_land).
    B_prior : number | dict(mu, sigma) | callable
        Prior on log B (log baseline) or B (linear baseline). Used only
        when prior_on="baseline".
    prior_on : {"baseline", "total"}
        Where the prior goes: on the baseline B (B_prior), or on the
        real-world value X (X_prior), with B derived. "total" with a log
        baseline requires no additive processes.
    X_prior : number | dict(mu, sigma) | callable
        Prior on log X (log baseline) or X (linear baseline). Used only
        when prior_on="total". Defaults as for B_prior.
    tau : number | dict(sigma) | callable
        Total ESM error scale in the baseline. Default HalfNormal(0.5).
    rho : number | dict(alpha, beta) | callable
        Fraction of ESM error shared across the archive. Default Beta(2, 2).
    log_eta_priors : dict {process: number | dict(mu, sigma) | callable}
        Prior on log eta_p for each multiplicative process.
    delta_priors : dict {process: number | dict(mu, sigma) | callable}
        Prior on delta_q for each additive process.
    omega : dict {process: number | dict(sigma) | callable}
        Typical ESM error in each process, keyed by process name: in
        log eta for multiplicative processes, in units of X for additive.
    likelihood_noise : float
        s_m, the Level-1 noise sd (in log space if the likelihood is in log
        space, else in units of X). The paper sets V = 0 (default). Then
        u_m is integrated out analytically and recovered as a residual.
        The one case where that is not possible is a log baseline with
        additive processes; there likelihood_noise must be > 0 and u_m is
        sampled explicitly.
    var_name : str
        Prefix for every variable, so several quantities can share a model.
    pinned : dict, optional
        Exact per-model process strengths, e.g. from on/off experiments that
        are taken to measure a model's own process effect without error.
        Keys:
            "process"   : sequence of process names (multiplicative or additive)
            "model"     : sequence of model names, same length
            "value"     : array, the model's log eta^p_m (multiplicative) or
                          delta^q_m (additive)
            "covariate" : optional array; then value - kappa * covariate is
                          pinned, with kappa ~ "kappa" (Normal spec, number,
                          or callable; default N(0, 1))
            "name"      : prefix for the added variables (default
                          "<var_name>_pinned")
        For entries whose model is in X_m, that model's deviation is SET,
            d^p_m = value - log eta_p - d^p_common        (multiplicative)
            e^q_m = value - delta_q   - e^q_common        (additive)
        instead of sampled, and its hierarchical density
        N(0, (1 - rho) omega_p^2) is added as a Potential "<name>_lik".
        Together that is the likelihood value ~ N(theta_p + common_p,
        (1 - rho) omega_p^2), with that model's term tied to it exactly.
        Entries for models not in X_m get the same likelihood but tie
        nothing (their deviation is integrated out). The process must have a
        free omega_p > 0. At most one entry per (process, model).

    Returns
    -------
    pm.Model
        The open model if one is on the context stack, otherwise a new one.

    Key variables (all prefixed `var_name`_):
        B (and log_B for a log baseline), tau, rho, u_common, u_m, CMIP (model),
        log_eta / eta / omega_mult / d_common / d_m / log_eta_m   [multiplicative_process]
        delta / omega_add / e_common / e_m / delta_m             [additive_process]
        `var_name` -- real-world X = B * prod_p eta_p + sum_q delta_q
        log_`var_name` -- log X (prior_on="total" with a log baseline)
    """
    if baseline_scale not in ("log", "linear"):
        raise ValueError("baseline_scale must be 'log' or 'linear'.")
    if prior_on not in ("baseline", "total"):
        raise ValueError("prior_on must be 'baseline' or 'total'.")
    log_base = baseline_scale == "log"
    on_total = prior_on == "total"

    mult = list(multiplicative_processes) if multiplicative_processes is not None else []
    add = list(additive_processes) if additive_processes is not None else []
    log_eta_priors = log_eta_priors or {}
    delta_priors = delta_priors or {}
    omega = omega or {}
    N_mult, N_add = len(mult), len(add)

    x = np.asarray(X_m, dtype=float)
    if np.any(~np.isfinite(x)):
        raise ValueError(f"{var_name}: X_m contains non-finite values.")
    models = X_m.model.values
    M = len(models)

    # Likelihood in log space only for the paper's pure-multiplicative model
    log_lik = log_base and N_add == 0
    if log_lik and np.any(x <= 0):
        raise ValueError(f"{var_name}: X_m must be > 0 for a log baseline.")
    noise = 0.0 if likelihood_noise is None else float(likelihood_noise)
    marginalize = noise == 0.0
    if marginalize and log_base and N_add > 0:
        raise ValueError(
            f"{var_name}: a log baseline with additive processes needs "
            "likelihood_noise > 0 (u_m cannot be integrated out)."
        )

    if on_total and log_base and N_add > 0:
        raise ValueError(
            f"{var_name}: prior_on='total' with a log baseline needs no additive "
            "processes (B = (X - sum delta) / prod eta could be negative)."
        )

    if (N_mult or N_add) and lookup_table is None:
        raise ValueError("lookup_table is required when processes are given.")
    L_mult = _lookup(lookup_table, mult, models) if N_mult else None
    L_add = _lookup(lookup_table, add, models) if N_add else None

    pin = _pinned_entries(pinned, mult, add, models, var_name)

    try:
        model = pm.modelcontext(None)
    except TypeError:
        model = pm.Model()

    with model:
        coords = {"model": models}
        if N_mult:
            coords["multiplicative_process"] = mult
        if N_add:
            coords["additive_process"] = add
        for name, values in coords.items():
            if name not in model.coords:
                model.add_coords({name: values})

        # -------------------------------------------------
        # Level 3a: ESM error in the baseline (B itself is set below, once
        # the process terms exist, so it can be derived from X)
        # -------------------------------------------------
        tau_v = _halfnormal(f"{var_name}_tau", tau, DEFAULT_TAU)
        rho_v = _beta(f"{var_name}_rho", rho, DEFAULT_RHO)

        # Named so add_process_information can reuse the same rho even
        # when rho is held fixed (and so is not itself a model variable)
        sd_common = pm.Deterministic(f"{var_name}_sqrt_rho", pt.sqrt(rho_v))
        sd_model = pm.Deterministic(f"{var_name}_sqrt_1m_rho", pt.sqrt(1.0 - rho_v))

        kappa = None
        if pin is not None and pin["covariate"] is not None:
            kappa = _normal(f"{pin['name']}_kappa", pin["kappa"], DEFAULT_KAPPA)

        u_common_raw = pm.Normal(f"{var_name}_u_common_raw", 0.0, 1.0)
        u_common = pm.Deterministic(
            f"{var_name}_u_common", u_common_raw * sd_common * tau_v
        )

        # -------------------------------------------------
        # Level 3b: multiplicative processes (log space)
        # -------------------------------------------------
        if N_mult:
            log_eta = _stack(
                f"{var_name}_log_eta",
                [_normal(f"{var_name}_log_eta_{p}", log_eta_priors.get(p), DEFAULT_LOG_ETA) for p in mult],
                "multiplicative_process",
            )
            omega_mult = _stack(
                f"{var_name}_omega_mult",
                [_halfnormal(f"{var_name}_omega_{p}", omega.get(p), DEFAULT_OMEGA_MULT) for p in mult],
                "multiplicative_process",
            )
            d_common_raw = pm.Normal(
                f"{var_name}_d_common_raw", 0.0, 1.0, dims="multiplicative_process"
            )
            d_common = pm.Deterministic(
                f"{var_name}_d_common",
                d_common_raw * sd_common * omega_mult,
                dims="multiplicative_process",
            )
            # d^p_m only matters where L^p_m = 1; elsewhere it is prior-only
            d_m_raw = pm.Normal(
                f"{var_name}_d_m_raw", 0.0, 1.0, dims=("multiplicative_process", "model")
            )
            d_m_expr = d_m_raw * sd_model * omega_mult[:, None]
            if pin is not None and pin["kind"] == "multiplicative":
                d_m_expr = _apply_pinned(pin, d_m_expr, log_eta, d_common,
                                         sd_model * omega_mult, kappa)
            d_m = pm.Deterministic(
                f"{var_name}_d_m", d_m_expr,
                dims=("multiplicative_process", "model"),
            )
            log_eta_m = pm.Deterministic(
                f"{var_name}_log_eta_m",
                log_eta[:, None] + d_common[:, None] + d_m,
                dims=("multiplicative_process", "model"),
            )
            eta = pm.Deterministic(
                f"{var_name}_eta", pt.exp(log_eta), dims="multiplicative_process"
            )
            log_mult_m = pt.sum(L_mult * log_eta_m, axis=0)  # (M,)
            log_mult_true = pt.sum(log_eta)
        else:
            log_mult_m = pt.zeros(M)
            log_mult_true = 0.0

        # -------------------------------------------------
        # Level 3b: additive processes (units of X)
        # -------------------------------------------------
        if N_add:
            delta = _stack(
                f"{var_name}_delta",
                [_normal(f"{var_name}_delta_{q}", delta_priors.get(q), DEFAULT_DELTA) for q in add],
                "additive_process",
            )
            omega_add = _stack(
                f"{var_name}_omega_add",
                [_halfnormal(f"{var_name}_omega_{q}", omega.get(q), DEFAULT_OMEGA_ADD) for q in add],
                "additive_process",
            )
            e_common_raw = pm.Normal(
                f"{var_name}_e_common_raw", 0.0, 1.0, dims="additive_process"
            )
            e_common = pm.Deterministic(
                f"{var_name}_e_common",
                e_common_raw * sd_common * omega_add,
                dims="additive_process",
            )
            e_m_raw = pm.Normal(
                f"{var_name}_e_m_raw", 0.0, 1.0, dims=("additive_process", "model")
            )
            e_m_expr = e_m_raw * sd_model * omega_add[:, None]
            if pin is not None and pin["kind"] == "additive":
                e_m_expr = _apply_pinned(pin, e_m_expr, delta, e_common,
                                         sd_model * omega_add, kappa)
            e_m = pm.Deterministic(
                f"{var_name}_e_m", e_m_expr,
                dims=("additive_process", "model"),
            )
            delta_m = pm.Deterministic(
                f"{var_name}_delta_m",
                delta[:, None] + e_common[:, None] + e_m,
                dims=("additive_process", "model"),
            )
            add_m = pt.sum(L_add * delta_m, axis=0)  # (M,)
            add_true = pt.sum(delta)
        else:
            add_m = pt.zeros(M)
            add_true = 0.0

        # -------------------------------------------------
        # Level 3a: baseline, with the prior on B or on X
        # -------------------------------------------------
        if not on_total:
            if log_base:
                log_B = _normal(f"{var_name}_log_B", B_prior, DEFAULT_LOG_B)
                B = pm.Deterministic(f"{var_name}_B", pt.exp(log_B))
            else:
                B = _normal(f"{var_name}_B", B_prior, DEFAULT_LINEAR_B)
            X_true = B * pt.exp(log_mult_true) + add_true
        elif log_base:
            log_X = _normal(f"log_{var_name}", X_prior, DEFAULT_LOG_X)
            log_B = pm.Deterministic(f"{var_name}_log_B", log_X - log_mult_true)
            B = pm.Deterministic(f"{var_name}_B", pt.exp(log_B))
            X_true = pt.exp(log_X)
        else:
            X_true = _normal(var_name, X_prior, DEFAULT_LINEAR_X)
            B = pm.Deterministic(
                f"{var_name}_B", (X_true - add_true) * pt.exp(-log_mult_true)
            )

        # -------------------------------------------------
        # Levels 1-2: likelihood
        # -------------------------------------------------
        if marginalize:
            # V = 0: X_hat_m is X_m exactly, and u_m enters linearly in the
            # likelihood space, so u_m ~ N(0, (1 - rho) tau^2) integrates out.
            if log_lik:
                # log X_m = log B + u_common + u_m + sum L log eta_m
                mean_no_u = log_B + u_common + log_mult_m
                obs, scale = np.log(x), 1.0
            else:
                # X_m = (B + u_common + u_m) * mult_m + add_m   (linear baseline)
                mult_m = pt.exp(log_mult_m)
                mean_no_u = (B + u_common) * mult_m + add_m
                obs, scale = x, mult_m
            pm.Normal(
                f"{var_name}_lik",
                mu=mean_no_u,
                sigma=sd_model * tau_v * scale,
                observed=obs,
                dims="model",
            )
            pm.Deterministic(f"{var_name}_u_m", (obs - mean_no_u) / scale, dims="model")
            pm.Deterministic(f"{var_name}_CMIP", pt.as_tensor_variable(x), dims="model")
        else:
            u_m_raw = pm.Normal(f"{var_name}_u_m_raw", 0.0, 1.0, dims="model")
            u_m = pm.Deterministic(
                f"{var_name}_u_m", u_m_raw * sd_model * tau_v, dims="model"
            )
            if log_base:
                X_model = pt.exp(log_B + u_common + u_m + log_mult_m) + add_m
            else:
                X_model = (B + u_common + u_m) * pt.exp(log_mult_m) + add_m
            X_model = pm.Deterministic(f"{var_name}_CMIP", X_model, dims="model")
            if log_lik:
                pm.Normal(f"{var_name}_lik", mu=pt.log(X_model), sigma=noise,
                          observed=np.log(x), dims="model")
            else:
                pm.Normal(f"{var_name}_lik", mu=X_model, sigma=noise,
                          observed=x, dims="model")

        # -------------------------------------------------
        # Real-world quantity: X = B * prod_p eta_p + sum_q delta_q
        # -------------------------------------------------
        # (for prior_on="total" with a linear baseline X is already the
        # named variable, unless it was held fixed)
        if var_name not in model.named_vars:
            pm.Deterministic(var_name, pt.as_tensor_variable(X_true))

    return model


def add_process_information(
    model,
    process_name,
    process_data,
    process_sigma=0.1,
    process_iteration=None,
    var_name="X",
    log_space=True,
    source="offline",
    esm_match=None,
    include_common=True,
    name=None,
):
    """
    Add information about a process as pseudo-observations, using the same
    rho (and omega_p) as the ESM hierarchy.

    By default (source="offline") each value in `process_data` is treated
    as the process strength estimated from a model j outside the ESM
    ensemble (e.g. an offline land model), which has the same kind of
    error as an ESM (Table 1, d_{p,j}):

        obs_j ~ N(theta_p + d^p_common + d^p_j, s_j^2)
        d^p_j ~ N(0, (1 - rho) omega_p^2)

    where theta_p is log eta_p (multiplicative) or delta_p (additive),
    d^p_common is the bias shared with the ESMs, and s_j is
    `process_sigma`. If model j is the land component of ESM m (given via
    `esm_match`), d^p_j is replaced by that ESM's d^p_m. Otherwise d^p_j
    is integrated out:

        obs_j ~ N(theta_p + d^p_common, (1 - rho) omega_p^2 + s_j^2)

    Because the shared bias d^p_common appears in every estimate, no amount
    of offline data pins down theta_p more tightly than sqrt(rho) omega_p.

    Parameters
    ----------
    model : pm.Model
        Model built by `build_vectorized_process_model`.
    process_name : str
        A multiplicative or additive process in the model.
    process_data : float, array-like, or xr.DataArray (1-D)
        One or more estimates. A DataArray's coordinate gives the labels
        used in `esm_match`; otherwise labels are positions 0, 1, ...
    process_sigma : float or array-like
        Per-estimate measurement sd s_j (same units as process_data after
        the log transform, if any).
    process_iteration : optional
        Suffix for the variable name, to add several batches of data.
    var_name : str
        Must match the `var_name` used to build the model.
    log_space : bool
        Multiplicative processes only: if True (default), the data are
        log eta; if False, they are eta and are log-transformed here (then
        process_sigma is taken as the sd of log eta).
    source : {"offline", "observation"}
        "offline" (default): the rho-hierarchy above.
        "observation": a direct constraint on the real-world process,
        obs ~ N(theta_p, s^2), as in CMIP_process.add_process_information.
    esm_match : dict {data label: ESM model name}, optional
        Estimates that come from an ESM's own land model; these reuse that
        ESM's d^p_m. Needs process_sigma > 0 for those estimates.
    include_common : bool
        If False, offline models are assumed not to share the ESMs' common
        bias (drop d^p_common).
    name : str, optional
        Name of the likelihood variable(s); overrides the default
        "{var_name}_{eta|delta}_{process}_obs[_{process_iteration}]".
    """
    if process_name in model.coords.get("multiplicative_process", []):
        dim = "multiplicative_process"
        theta_name, common_name, dm_name, omega_name = "log_eta", "d_common", "d_m", "omega_mult"
        prefix = "eta"
    elif process_name in model.coords.get("additive_process", []):
        dim = "additive_process"
        theta_name, common_name, dm_name, omega_name = "delta", "e_common", "e_m", "omega_add"
        prefix = "delta"
        log_space = True  # nothing to transform for additive processes
    else:
        raise ValueError(f"Process '{process_name}' not found in model coordinates.")
    if source not in ("offline", "observation"):
        raise ValueError("source must be 'offline' or 'observation'.")

    idx = list(model.coords[dim]).index(process_name)

    # ---- data, labels, per-estimate sigma
    if hasattr(process_data, "dims") and len(process_data.dims) == 1:
        labels = list(process_data[process_data.dims[0]].values)
    else:
        labels = None
    data = np.atleast_1d(np.asarray(process_data, dtype=float))
    if labels is None:
        labels = list(range(len(data)))
    if not log_space:
        if np.any(data <= 0):
            raise ValueError("eta estimates must be > 0 to take logs.")
        data = np.log(data)
    sigma = np.broadcast_to(np.asarray(process_sigma, dtype=float), data.shape)

    label = f"{var_name}_{prefix}_{process_name}_obs"
    if process_iteration is not None:
        label += f"_{process_iteration}"
    if name is not None:
        label = name

    v = lambda n: model[f"{var_name}_{n}"]

    with model:
        theta = v(theta_name)[idx]

        if source == "observation":
            pm.Normal(label, mu=theta, sigma=sigma, observed=data)
            return model

        mu = theta + (v(common_name)[idx] if include_common else 0.0)
        sd_ind = v("sqrt_1m_rho") * v(omega_name)[idx]  # sqrt(1 - rho) * omega_p

        esm_match = esm_match or {}
        models = list(model.coords["model"])
        matched = np.array([lab in esm_match for lab in labels])

        # Estimates from an ESM's own land model: reuse that ESM's d^p_m
        if matched.any():
            if np.any(sigma[matched] <= 0):
                raise ValueError("process_sigma must be > 0 for estimates in esm_match.")
            m_idx = []
            for lab in np.array(labels, dtype=object)[matched]:
                if esm_match[lab] not in models:
                    raise ValueError(f"esm_match: '{esm_match[lab]}' is not an ESM in the model.")
                m_idx.append(models.index(esm_match[lab]))
            d_j = v(dm_name)[idx, np.array(m_idx)]
            pm.Normal(f"{label}_esm", mu=mu + d_j, sigma=sigma[matched],
                      observed=data[matched])

        # Independent offline models: d^p_j ~ N(0, (1 - rho) omega_p^2) integrated out
        if (~matched).any():
            pm.Normal(
                label,
                mu=mu,
                sigma=pt.sqrt(sd_ind**2 + sigma[~matched] ** 2),
                observed=data[~matched],
            )

    return model

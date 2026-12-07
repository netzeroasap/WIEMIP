"""
Factory functions for the land beta and gamma models, using the
(B, tau, rho, eta_p / delta_p, omega_p) hierarchy of PAPERS/LandBayes.pdf
as implemented in wiemip.builders.

(Copied from TCRE_ASSESSMENT/bayes/new_models.py; the ocean models have
been removed. The emergent constraint is optional in build_gamma_land_model.)

Each function takes:
  - the relevant ensemble data (e.g. WIEMIP) as an xr.DataArray
  - a prior dict from config.priors

and returns a PyMC model ready for pm.sample().

Prior dict keys
---------------
New-style keys are used if present; otherwise the old config.priors keys
are translated:

    new key           old key (fallback)       meaning in builders
    -------           ------------------       ----------------------
    log_beta          --                       beta_land: Normal prior on log of the
                                               real-world beta_land; B is then derived
    beta              --                       beta_land: prior on the real-world
                                               beta_land in linear space, e.g.
                                               {"dist": "HalfNormal", "sigma": 3}
                                               (see _positive_prior); B derived
    gamma             --                       gamma_land regions: prior on the real-world
                                               regional gamma; B is then derived
    B                 baseline                 prior on log B (beta_land) or B (linear),
                                               used if log_beta / gamma is absent
    tau               sigma_struct             total ESM baseline error, HalfNormal(sigma)
    rho               --                       shared-bias fraction, default Beta(2, 2)
    eta               eta                      log eta_p ~ N(mu, sigma)
    delta             delta                    delta_q prior (Normal/LogNormal/NegLogNormal)
    omega             sigma_mult_struct /      ESM error in each process (fixed number,
                      sigma_process_struct     or {"sigma": s} for HalfNormal(s))
    V                 --                       Level-1 noise sd; default 0 as in the paper

The old "likelihood_noise" key is NOT used: it was in linear units and the
paper sets V = 0. Set "V" explicitly to add Level-1 noise (log-space sd for
beta_land, PgC/K for gamma_land).

For the beta_land nitrogen pseudo-observations, an optional
priors["nitrogen_obs"]["esm_match"] = {label: ESM name} plus
priors["nitrogen_obs"]["labels"] ties each estimate to that ESM's own
d_nitrogen,m, e.g.
    "labels": ["ACCESS", "UKESM"],
    "esm_match": {"ACCESS": "ACCESS-ESM1-5", "UKESM": "UKESM1-0-LL"}
"""
import re
import warnings
from copy import deepcopy

import numpy as np
import pymc as pm
import pytensor.tensor as pt
import xarray as xr

from . import builders


# ── Prior translators ────────────────────────────────────────────────────

def _log_baseline_prior(spec):
    """LogNormal(mu, sigma) on B  ==  Normal(mu, sigma) on log B."""
    if spec.get("dist", "Normal") in ("LogNormal", "Normal"):
        return {"mu": spec["mu"], "sigma": spec["sigma"]}
    raise ValueError(f"Unsupported log-baseline distribution: {spec['dist']}")


def _linear_prior(spec):
    """Dist-spec dict -> builders prior (dict for Normal, else callable)."""
    if isinstance(spec, (int, float)) or callable(spec):
        return spec
    dist, mu, sigma = spec.get("dist", "Normal"), spec["mu"], spec["sigma"]
    if dist == "Normal":
        return {"mu": mu, "sigma": sigma}
    if dist == "LogNormal":
        return lambda name, _mu=mu, _s=sigma: pm.LogNormal(name, _mu, _s)
    if dist == "NegLogNormal":
        # Always negative (e.g. permafrost): negate a LogNormal
        return lambda name, _mu=mu, _s=sigma: pm.Deterministic(
            name, -1 * pm.LogNormal(f"negative_{name}", _mu, _s)
        )
    raise ValueError(f"Unsupported distribution: {dist}")


def _delta_priors(delta_spec):
    return {p: _linear_prior(spec) for p, spec in delta_spec.items()}


def _tau(priors):
    if "tau" in priors:
        return priors["tau"]
    s = priors.get("sigma_struct")
    if isinstance(s, dict):
        return {"sigma": s.get("sigma", next(iter(s.values())))}
    return s  # number (fixed) or None (builders default)


def _omega(priors, old_key):
    return priors.get("omega", priors.get(old_key))


def _positive_prior(spec):
    """Prior on a positive real-world total in LINEAR space -> log-space prior.

    For prior_on="total" with a log baseline, builders wants a prior on
    log X. This builds X itself (named after the quantity, e.g. beta_land)
    from a linear-space distribution and returns log X:
        {"dist": "HalfNormal",      "sigma"}
        {"dist": "HalfStudentT",    "nu", "sigma"}
        {"dist": "TruncatedNormal", "mu", "sigma", "lower"=0, "upper"=None}
        {"dist": "Uniform",         "lower"=0, "upper"}
        {"dist": "LogNormal",       "mu", "sigma"}   (== log_beta {"mu", "sigma"})
    A number holds X fixed.
    """
    if isinstance(spec, (int, float)):
        if spec <= 0:
            raise ValueError("a fixed beta must be > 0")
        return float(np.log(spec))
    dist = spec.get("dist")
    if dist == "LogNormal":
        return {"mu": spec["mu"], "sigma": spec["sigma"]}

    def make(name):  # name is "log_<quantity>"
        x_name = name[len("log_"):]
        if dist == "HalfNormal":
            x = pm.HalfNormal(x_name, sigma=spec["sigma"])
        elif dist == "HalfStudentT":
            x = pm.HalfStudentT(x_name, nu=spec["nu"], sigma=spec["sigma"])
        elif dist == "TruncatedNormal":
            lower = spec.get("lower", 0.0)
            if lower < 0:
                raise ValueError("beta must be positive: lower must be >= 0")
            x = pm.TruncatedNormal(x_name, mu=spec["mu"], sigma=spec["sigma"],
                                   lower=lower, upper=spec.get("upper"))
        elif dist == "Uniform":
            lower = spec.get("lower", 0.0)
            if lower < 0:
                raise ValueError("beta must be positive: lower must be >= 0")
            x = pm.Uniform(x_name, lower=lower, upper=spec["upper"])
        else:
            raise ValueError(f"Unsupported prior on beta: {dist}")
        return pm.Deterministic(name, pt.log(x))
    if dist not in ("HalfNormal", "HalfStudentT", "TruncatedNormal", "Uniform"):
        raise ValueError(f"Unsupported prior on beta: {dist}")
    return make


def _prior_location(priors, total_keys, translate):
    """Prior on the real-world total or on the baseline B.

    total_keys : {key: translator} for the keys that put the prior on the
    total (e.g. "log_beta" / "beta"). At most one of these or "B" may be
    given. Returns builders kwargs: prior_on plus X_prior or B_prior.
    """
    if not isinstance(total_keys, dict):
        total_keys = {total_keys: translate}
    given = [k for k in total_keys if k in priors] + (["B"] if "B" in priors else [])
    if len(given) > 1:
        raise ValueError(
            f"priors give {given}: put the prior on only one of them"
        )
    has_B = "B" in priors or "baseline" in priors
    for key, tr in total_keys.items():
        if key in priors:
            return {"prior_on": "total", "X_prior": tr(priors[key])}
    if not has_B:
        raise ValueError(f"priors need one of {list(total_keys)} (or 'B' / 'baseline')")
    spec = priors["B"] if "B" in priors else priors["baseline"]
    return {"prior_on": "baseline", "B_prior": spec}


def _region_kwargs(priors, processes, region):
    """builders keyword arguments for one gamma_land branch."""
    if region is not None:
        for key in ("delta", "omega"):
            missing = [p for p in processes if p not in priors.get(key, {})]
            if missing:
                raise ValueError(
                    f"gamma_land {region} priors: no '{key}' entry for {missing}"
                )
    where = _prior_location(priors, "gamma", _linear_prior)
    if where["prior_on"] == "baseline":
        where["B_prior"] = _linear_prior(where["B_prior"])
    return dict(
        **where,
        tau=_tau(priors),
        rho=priors.get("rho"),
        delta_priors=_delta_priors(priors["delta"]),
        omega=deepcopy(_omega(priors, "sigma_process_struct")) or {},
        likelihood_noise=priors.get("V", 0.0),
    )


# ── Model selection ──────────────────────────────────────────────────────

class DroppedModelsWarning(UserWarning):
    """Some ESMs were left out of a model because of missing data."""


# Always show these, even when a model is rebuilt with the same data
warnings.simplefilter("always", DroppedModelsWarning)


def _complete_models(data, lookup_table, processes, quantity, positive=()):
    """
    Keep only ESMs that have finite values for every array in `data` and a
    complete (finite) lookup-table entry for every process in `processes`.

    Parameters
    ----------
    data : dict {name: xr.DataArray with a "model" dim}
    lookup_table : xr.DataArray with dims ("process", "model"); may contain
        NaN columns (e.g. read_betagamma_sheet()["lookup_table"]).
    processes : list of str
    quantity : str, used in the warning
    positive : names in `data` that must also be > 0 (log-space quantities)

    Returns
    -------
    data_kept : dict {name: xr.DataArray}, all on the same model list
    lookup_kept : xr.DataArray (process, model) on that model list
    dropped : dict {model: [reasons]}

    Issues a DroppedModelsWarning listing every model left out and why.
    """
    missing_proc = [p for p in processes if p not in lookup_table.process.values]
    if missing_proc:
        raise ValueError(f"{quantity}: lookup table has no column for {missing_proc}")
    lt = lookup_table.sel(process=processes)
    lt_models = set(lt.model.values.tolist())

    # Union of all models, in order of first appearance
    all_models = []
    for da in list(data.values()) + [lt]:
        for m in da.model.values.tolist():
            if m not in all_models:
                all_models.append(m)

    keep, dropped = [], {}
    for m in all_models:
        reasons = []
        for name, da in data.items():
            if m not in da.model.values:
                reasons.append(f"no {name}")
                continue
            v = float(da.sel(model=m))
            if not np.isfinite(v):
                reasons.append(f"{name} is NaN")
            elif name in positive and v <= 0:
                reasons.append(f"{name} = {v:.3g} <= 0 (cannot take log)")
        if m not in lt_models:
            reasons.append("not in lookup table")
        else:
            finite = np.isfinite(lt.sel(model=m).values)
            if not finite.any():
                reasons.append("no lookup-table (process_inclusion) entry")
            elif not finite.all():
                gaps = [p for p, ok in zip(processes, finite) if not ok]
                reasons.append(f"lookup-table entry missing {gaps}")
        if reasons:
            dropped[m] = reasons
        else:
            keep.append(m)

    if not keep:
        raise ValueError(f"{quantity}: no models with complete data and lookup entries")

    if dropped:
        lines = "\n".join(f"  - {m}: {'; '.join(r)}" for m, r in dropped.items())
        warnings.warn(
            f"{quantity}: using {len(keep)} models, left out {len(dropped)}:\n{lines}",
            DroppedModelsWarning,
            stacklevel=3,
        )

    data_kept = {name: da.sel(model=keep) for name, da in data.items()}
    return data_kept, lt.sel(model=keep), dropped


# ── Model builders ───────────────────────────────────────────────────────

ETA_FACTORIAL_VARS = ("eta_factorial", "eta_factorial_se", "eta_factorial_process")  # + optional eta_factorial_esm


def _add_eta_factorial(model, process_factorial, esms, mult_processes, var_name="beta_land"):
    """Add out-of-CMIP estimates of eta_p (data in `process_factorial`) to a
    beta_land model, one add_process_information call per process.

    Each estimate inherits the host model's rho, omega_p and d_common,p:
        log eta_factorial_j ~ N(log eta_p + d_common,p + d_j, s_j^2)
    with d_j ~ N(0, (1 - rho) omega_p^2) integrated out, or d_j = d_p,m of
    ESM m when eta_factorial_esm names one (the estimate came from that ESM's
    own land model).
    """
    missing = [v for v in ETA_FACTORIAL_VARS if v not in process_factorial]
    if missing:
        raise ValueError(f"process_factorial is missing variables: {missing}")
    eta = process_factorial["eta_factorial"]
    if eta.ndim != 1:
        raise ValueError("process_factorial['eta_factorial'] must be 1-D (one entry per estimate).")
    dim = eta.dims[0]
    labels = [str(l) for l in (eta[dim].values if dim in eta.coords else range(eta.size))]
    if len(set(labels)) != len(labels):
        raise ValueError(f"process_factorial: estimate labels along '{dim}' must be unique.")

    values = eta.values.astype(float)
    se = process_factorial["eta_factorial_se"].values.astype(float)
    procs = np.array([str(p).strip().lower() for p in process_factorial["eta_factorial_process"].values])
    if "eta_factorial_esm" in process_factorial:
        esm_of = np.array(["" if (e is None or (isinstance(e, float) and np.isnan(e)))
                           else str(e).strip() for e in process_factorial["eta_factorial_esm"].values])
    else:
        esm_of = np.full(len(values), "")

    ok = np.isfinite(values) & np.isfinite(se)
    unknown = sorted(set(procs[ok]) - set(mult_processes))
    if unknown:
        raise ValueError(
            f"process_factorial: eta estimates for {unknown}, which are not "
            f"multiplicative processes of {var_name} ({mult_processes})."
        )
    if np.any(values[ok] <= 0) or np.any(se[ok] <= 0):
        raise ValueError("process_factorial: eta_factorial and eta_factorial_se must be > 0.")

    orphans = sorted({e for e in esm_of[ok] if e and e not in esms})
    if orphans:
        warnings.warn(
            f"{var_name} process_factorial: ESMs {', '.join(orphans)} are not in the "
            "model; their estimates are treated as independent.",
            DroppedModelsWarning,
            stacklevel=3,
        )

    for p in mult_processes:
        sel = ok & (procs == p)
        if not sel.any():
            continue
        lab = [labels[i] for i in np.flatnonzero(sel)]
        data = xr.DataArray(values[sel], dims="estimate", coords={"estimate": lab})
        esm_match = {l: e for l, e in zip(lab, esm_of[sel]) if e and e in esms}
        builders.add_process_information(
            model,
            p,
            data,
            # se is given for eta; sd of log eta by the delta method
            process_sigma=se[sel] / values[sel],
            var_name=var_name,
            name=f"{var_name}_eta_{p}_factorial",
            log_space=False,
            esm_match=esm_match,
        )


def build_beta_land_model(cmip_beta_land, lookup_table, priors, process_factorial=None,
                          factorials=None, factorial_exact=False,
                          factorial_covariate=None, factorial_priors=None,
                          factorial_covariate_processes=None):
    """
    Multiplicative process model for land carbon-concentration feedback (beta_L).

        log beta_m = log B + u_m + u_common + sum_p L_pm (log eta_p + d_pm + d_p,common)

    with shared-bias fraction rho for both the baseline (tau) and the
    processes (omega_p). The real-world value is beta_land = B * prod_p eta_p.
    With priors["log_beta"] (Normal on log beta_land) or priors["beta"]
    (HalfNormal / HalfStudentT / TruncatedNormal / Uniform / LogNormal on
    beta_land itself) the prior is on the real-world value and
    log B = log beta_land - sum_p log eta_p is derived; otherwise the prior
    is on log B (priors["B"] or the old priors["baseline"]).

    Out-of-CMIP estimates of eta_p (e.g. ratios from factorial/process-
    ensemble runs) are DATA, passed in `process_factorial`, and are added with
    builders.add_process_information: each is treated as one more model
    estimate sharing the ESMs' rho, omega_p and common bias d_common,p.

    Parameters
    ----------
    cmip_beta_land : xr.DataArray  shape (model,)     CMIP6 beta_L values
    lookup_table   : xr.DataArray  shape (process, model)  process presence flags,
                     e.g. read_betagamma_sheet()["lookup_table"]
    priors         : dict          config.newpriors.beta_land
    process_factorial    : xr.Dataset, optional
        Out-of-CMIP process estimates (the whole sheet Dataset can be
        passed). Variables, all 1-D along one estimate dimension whose
        coordinate gives unique labels:
            eta_factorial          estimated eta_p (> 0, e.g. ratio on/off)
            eta_factorial_se       its standard error, in eta units (> 0)
            eta_factorial_process  process name (one of priors["eta"]'s keys)
            eta_factorial_esm      optional: ESM (ds.model name) whose land model
                             produced the estimate, or "" if independent
        NaN estimates are skipped. None -> no out-of-CMIP process data.
        If given, the deprecated priors["nitrogen_obs"] is ignored.
    factorials : xr.Dataset, optional
        WIEMIP on/off experiments, as returned by
        wiemip.read_wiemip_sheet.read_wiemip_factorials() (the whole
        read_wiemip_sheet() Dataset can be passed). Not the same as
        process_factorial (the older CMIP-style estimates).
    factorial_exact : bool, default False
        False: the experiments are added with add_factorial_information,
            on/off result = model's own process effect + N(0, sigma_bl^2).
        True: on/off result = model's own process effect EXACTLY. Each
            model's d^p_m / e^p_m is set from its experiment instead of
            sampled (builders `pinned`), which avoids the funnel that a
            small sigma_bl causes; sigma_bl is not used.
    factorial_covariate : optional
        Covariate for the kappa term, as in add_factorial_information.
    factorial_covariate_processes : list of str, optional
        Processes the covariate applies to (e.g. ["nitrogen", "fire"]);
        default all. As add_factorial_information's covariate_processes.
    factorial_priors : dict, optional
        As add_factorial_information's `priors` ("sigma_bl", "kappa").
        With factorial_exact=True only "kappa" is used.

    Only models with a finite, positive beta_land and a complete
    lookup-table entry are used; the rest are listed in a
    DroppedModelsWarning. NaNs in the inputs are fine.
    """
    mult_processes = list(priors["eta"].keys())  # ["nitrogen", "fire", "veg"]

    kept, lookup, _ = _complete_models(
        {"beta_land": cmip_beta_land}, lookup_table, mult_processes,
        "beta_land", positive=("beta_land",),
    )
    esms = kept["beta_land"].model.values.tolist()

    where = _prior_location(
        priors, {"log_beta": lambda spec: spec, "beta": _positive_prior}, None
    )
    if where["prior_on"] == "baseline" and "B" not in priors:
        where["B_prior"] = _log_baseline_prior(where["B_prior"])

    pinned = None
    if factorials is not None and factorial_exact:
        pinned = _exact_pinned(factorials, "beta_land", mult_processes,
                               _omega(priors, "sigma_mult_struct") or {},
                               factorial_covariate, factorial_priors,
                               factorial_covariate_processes)

    model = builders.build_vectorized_process_model(
        kept["beta_land"],
        lookup,
        multiplicative_processes=mult_processes,
        baseline_scale="log",
        **where,
        tau=_tau(priors),
        rho=priors.get("rho"),
        log_eta_priors=priors["eta"],
        omega=_omega(priors, "sigma_mult_struct"),
        likelihood_noise=priors.get("V", 0.0),
        var_name="beta_land",
        pinned=pinned,
    )

    if factorials is not None and not factorial_exact:
        add_factorial_information(model, factorials, "beta_land",
                                  covariate=factorial_covariate, priors=factorial_priors,
                                  covariate_processes=factorial_covariate_processes)

    if process_factorial is not None:
        if "nitrogen_obs" in priors:
            warnings.warn(
                "beta_land: process_factorial given, so priors['nitrogen_obs'] is ignored "
                "(put those estimates in process_factorial instead).",
                UserWarning,
                stacklevel=2,
            )
        _add_eta_factorial(model, process_factorial, esms, mult_processes)
    elif "nitrogen_obs" in priors:
        # Deprecated: process estimates as a prior-dict entry
        warnings.warn(
            "beta_land: priors['nitrogen_obs'] is deprecated; pass the estimates "
            "as data with process_factorial= (eta_factorial, eta_factorial_se, eta_factorial_process).",
            FutureWarning,
            stacklevel=2,
        )
        obs = priors["nitrogen_obs"]
        values = np.asarray(obs["values"], dtype=float)
        # sigma is given for eta; convert to an sd of log eta (delta method)
        sigma_log = np.asarray(obs["sigma"], dtype=float) / values
        data = values
        if "labels" in obs:
            data = xr.DataArray(values, dims="estimate", coords={"estimate": obs["labels"]})
        # An estimate tied to an ESM that was left out is treated as an
        # independent offline estimate instead
        esm_match = dict(obs.get("esm_match") or {})
        orphans = {k: v for k, v in esm_match.items() if v not in esms}
        if orphans:
            warnings.warn(
                "beta_land nitrogen_obs: ESMs " + ", ".join(sorted(set(orphans.values())))
                + " are not in the model; their estimates are treated as independent.",
                DroppedModelsWarning,
                stacklevel=2,
            )
            for k in orphans:
                esm_match.pop(k)
        builders.add_process_information(
            model,
            "nitrogen",
            data,
            process_sigma=sigma_log,
            process_iteration=1,
            var_name="beta_land",
            log_space=False,
            esm_match=esm_match,
        )
    return model


DELTA_FACTORIAL_VARS = ("delta_factorial", "delta_factorial_se", "delta_factorial_process")  # + optional region, esm
GAMMA_REGIONS = {"tropics": ("gamma_land_tropics",),
                 "extratropics": ("gamma_land_extratropics",),
                 "global": ("gamma_land_tropics", "gamma_land_extratropics")}


def _str_column(process_factorial, name, n, default):
    """1-D string variable from process_factorial, or `default` if absent; NaN -> default."""
    if name not in process_factorial:
        return np.full(n, default, dtype=object)
    return np.array([default if (v is None or (isinstance(v, float) and np.isnan(v)))
                     else str(v).strip() for v in process_factorial[name].values], dtype=object)


def _add_delta_factorial(model, process_factorial, esms, add_processes):
    """Add out-of-CMIP estimates of delta_p to a gamma_land model.

    Each estimate is of the tropical, extratropical, or global
    (tropics + extratropics) delta_p, and is treated as one more model
    estimate that inherits each region's rho, Omega_p and common bias:

        delta_factorial_j ~ N( sum_r [delta_{p,r} + e_{p,r,common} + e_{p,r,j}], s_j^2 )

    summed over the regions r the estimate covers. Regional errors are
    independent, so for an independent estimate the e_{p,r,j} integrate out
    to variance sum_r (1 - rho_r) Omega_{p,r}^2; for an estimate from ESM m's
    own land model, e_{p,r,j} = e_{p,r,m}.
    """
    missing = [v for v in DELTA_FACTORIAL_VARS if v not in process_factorial]
    if missing:
        raise ValueError(f"process_factorial is missing variables: {missing}")
    est = process_factorial["delta_factorial"]
    if est.ndim != 1:
        raise ValueError("process_factorial['delta_factorial'] must be 1-D (one entry per estimate).")
    dim, n = est.dims[0], est.size
    labels = [str(l) for l in (est[dim].values if dim in est.coords else range(n))]
    if len(set(labels)) != len(labels):
        raise ValueError(f"process_factorial: estimate labels along '{dim}' must be unique.")

    values = est.values.astype(float)
    se = process_factorial["delta_factorial_se"].values.astype(float)
    procs = np.array([str(p).strip().lower() for p in process_factorial["delta_factorial_process"].values])
    regions = np.array([r.lower() for r in _str_column(process_factorial, "delta_factorial_region", n, "global")])
    esm_of = _str_column(process_factorial, "delta_factorial_esm", n, "")

    ok = np.isfinite(values) & np.isfinite(se)
    unknown = sorted(set(procs[ok]) - set(add_processes))
    if unknown:
        raise ValueError(f"process_factorial: delta estimates for unknown processes {unknown} "
                         f"(gamma_land has {add_processes}).")
    bad_region = sorted(set(regions[ok]) - set(GAMMA_REGIONS))
    if bad_region:
        raise ValueError(f"process_factorial: delta_factorial_region must be one of "
                         f"{list(GAMMA_REGIONS)}, got {bad_region}.")
    if np.any(se[ok] < 0):
        raise ValueError("process_factorial: delta_factorial_se must be >= 0.")

    orphans = sorted({e for e in esm_of[ok] if e and e not in esms})
    if orphans:
        warnings.warn(
            f"gamma_land process_factorial: ESMs {', '.join(orphans)} are not in the "
            "model; their estimates are treated as independent.",
            DroppedModelsWarning,
            stacklevel=3,
        )
    tied = np.array([bool(e) and e in esms for e in esm_of])
    if np.any(ok & tied & (se <= 0)):
        raise ValueError("process_factorial: delta_factorial_se must be > 0 for ESM-tied estimates.")

    v = lambda name: model[name]
    with model:
        for i in np.flatnonzero(ok):
            p, idx = procs[i], add_processes.index(procs[i])
            mu, var_ind = 0.0, 0.0
            for vn in GAMMA_REGIONS[regions[i]]:
                mu = mu + v(f"{vn}_delta")[idx] + v(f"{vn}_e_common")[idx]
                if tied[i]:
                    mu = mu + v(f"{vn}_e_m")[idx, esms.index(esm_of[i])]
                else:
                    var_ind = var_ind + (v(f"{vn}_sqrt_1m_rho") * v(f"{vn}_omega_add")[idx]) ** 2
            safe = re.sub(r"[^0-9A-Za-z]+", "_", labels[i]).strip("_")
            name = f"gamma_land_delta_{p}_{regions[i]}_factorial_{safe}"
            pm.Normal(name, mu=mu, sigma=pt.sqrt(var_ind + se[i] ** 2), observed=values[i])


def build_gamma_land_model(
    cmip_gamma_land_tropics,
    cmip_gamma_land_extratropics,
    lookup_table,
    priors,
    process_factorial=None,
    factorials=None,
    factorial_exact=False,
    factorial_covariate=None,
    factorial_priors=None,
    factorial_covariate_processes=None,
    iav=None,
    iav_priors=None,
    iav_rho="shared",
):
    """
    Additive process model for land carbon-climate feedback (gamma_L),
    split into tropical and extratropical components:

        gamma_land = gamma_land_tropics + gamma_land_extratropics

    Each branch is a linear-baseline builders model:

        gamma_{i,m} = G_i + u_m + u_common + sum_p L_pm (delta_p + e_pm + e_p,common)

    with its own:
    * G: baseline effect
    * tau:  error measure (baseline effect)
    * rho: partition of bias (individual or CMIP-wide)
    * delta_p: additive term from process p
    * omega_p: error measure (CMIP simulation of process)

    `priors` can be either
      * region-specific: {"tropics": {...}, "extratropics": {...}}, each a
        new-style dict with keys gamma (or B), tau, rho, delta, omega, V.
        "gamma" puts the prior on the real-world regional gamma, and
        G = gamma - sum_p delta_p is derived
        (config.priors.gamma_land_regional). Every process in the lookup
        table must have a delta and omega entry in each region; switch
        permafrost off in the tropics with delta = omega = 0.0.
      * one shared dict (old-style config.priors.gamma_land, or new-style
        keys): used for both regions, with permafrost forced to 0 in the
        tropics.
    Processes switched off by fixing delta = omega = 0 stay in the process
    list so both branches share the same "additive_process" coordinate.

    Parameters
    ----------
    cmip_gamma_land_tropics : xr.DataArray  shape (model,)
    cmip_gamma_land_extratropics : xr.DataArray  shape (model,)
    lookup_table : xr.DataArray  shape (process, model)
        Process presence flags, shared by tropics and extratropics, e.g.
        read_betagamma_sheet()["lookup_table"]. All its processes are used.

    Only models with finite tropics AND extratropics values and a complete
    lookup-table entry are used; the rest are listed in a
    DroppedModelsWarning. NaNs in the inputs are fine.
    priors : dict
        config.priors.gamma_land_regional or config.priors.gamma_land
        (not modified).
    process_factorial : xr.Dataset, optional
        Out-of-CMIP estimates of delta_p, as DATA (the whole sheet Dataset
        can be passed). Variables, all 1-D along one estimate dimension
        whose coordinate gives unique labels:
            delta_factorial         estimated delta_p (PgC/K of global warming)
            delta_factorial_se      its standard error (PgC/K)
            delta_factorial_process process name (a lookup-table process)
            delta_factorial_region  optional: "tropics", "extratropics" or
                              "global" (= tropics + extratropics; default)
            delta_factorial_esm     optional: ESM (ds.model name) whose land model
                              produced the estimate, or "" if independent
        Each estimate inherits the rho, Omega_p and common bias of the
        region(s) it covers; regional errors are independent (see
        _add_delta_factorial). NaN estimates are skipped. Permafrost is fixed to
        0 in the tropics, so a global permafrost estimate constrains the
        extratropics only.

    factorials : xr.Dataset, optional
        WIEMIP on/off experiments, as returned by
        wiemip.read_wiemip_sheet.read_wiemip_factorials() (the whole
        read_wiemip_sheet() Dataset can be passed). Not the same as
        process_factorial (the older CMIP-style estimates).
    factorial_exact : bool, default False
        False: the experiments are added with add_factorial_information,
            on/off result = model's own process effect + N(0, sigma_bl^2).
        True: on/off result = model's own process effect EXACTLY. Each
            model's d^p_m / e^p_m is set from its experiment instead of
            sampled (builders `pinned`), which avoids the funnel that a
            small sigma_bl causes; sigma_bl is not used.
    factorial_covariate : optional
        Covariate for the kappa term, as in add_factorial_information.
    factorial_covariate_processes : list of str, optional
        Processes the covariate applies to (e.g. ["nitrogen", "fire"]);
        default all. As add_factorial_information's covariate_processes.
    factorial_priors : dict, optional
        As add_factorial_information's `priors` ("sigma_bl", "kappa").
        With factorial_exact=True only "kappa" is used.

    iav : xr.Dataset, optional (default None: no emergent constraint)
        If given, the tropics branch is additionally constrained by the
        emergent relationship between gamma_land_tropics and the
        interannual variability (IAV) of the CO2 growth rate (Cox et al.
        2013); see add_emergent_constraint. E.g.
        wiemip.read_wiemip_sheet.read_gamma_iav(). Must contain
            gamma_land_iav        (model)  simulated IAV sensitivity
            gamma_land_iav_se     (model)  its standard error
            gamma_land_iav_obs    ()       observed value
            gamma_land_iav_obs_se ()       its standard error
        Models are matched to the gamma models BY NAME; models without IAV
        are still fitted, they just don't inform the regression. Raises if
        no model has an IAV value.
    iav_priors : dict, optional
        Passed to add_emergent_constraint as `priors` (callables for "m",
        "b", "regression_sigma").
    iav_rho : "shared" (default), float, or {"alpha", "beta"}
        Passed to add_emergent_constraint as `rho`: the fraction of the
        IAV-regression residual shared by all models. "shared" reuses
        gamma_land_tropics_rho; 0 puts the real world on the model line.

    Returns
    -------
    model : pm.Model
        Single combined model exposing gamma_land_tropics,
        gamma_land_extratropics, and gamma_land.
    """
    additive_processes = lookup_table.process.values.tolist()

    kept, lookup_table, _ = _complete_models(
        {"gamma_tropics": cmip_gamma_land_tropics,
         "gamma_extratropics": cmip_gamma_land_extratropics},
        lookup_table, additive_processes, "gamma_land",
    )
    cmip_gamma_land_tropics = kept["gamma_tropics"]
    cmip_gamma_land_extratropics = kept["gamma_extratropics"]

    if "tropics" in priors and "extratropics" in priors:
        # Separate priors per region (e.g. config.priors.gamma_land_regional)
        kw_trop = _region_kwargs(priors["tropics"], additive_processes, "tropics")
        kw_extra = _region_kwargs(priors["extratropics"], additive_processes, "extratropics")
    else:
        # One shared prior dict (old-style config.priors.gamma_land):
        # same priors in both regions, permafrost switched off in the tropics
        kw_extra = _region_kwargs(priors, additive_processes, None)
        kw_trop = deepcopy(kw_extra)
        if "permafrost" in additive_processes:
            kw_trop["omega"]["permafrost"] = 0.0
            kw_trop["delta_priors"]["permafrost"] = 0.0

    common = dict(
        lookup_table=lookup_table,
        additive_processes=additive_processes,
        baseline_scale="linear",
    )

    pin = {"gamma_land_tropics": None, "gamma_land_extratropics": None}
    if factorials is not None and factorial_exact:
        for branch, kw in (("gamma_land_tropics", kw_trop),
                           ("gamma_land_extratropics", kw_extra)):
            pin[branch] = _exact_pinned(factorials, branch, additive_processes,
                                        kw["omega"], factorial_covariate, factorial_priors,
                                        factorial_covariate_processes)

    with pm.Model() as model:
        builders.build_vectorized_process_model(
            cmip_gamma_land_tropics,
            var_name="gamma_land_tropics",
            pinned=pin["gamma_land_tropics"],
            **common,
            **kw_trop,
        )
        builders.build_vectorized_process_model(
            cmip_gamma_land_extratropics,
            var_name="gamma_land_extratropics",
            pinned=pin["gamma_land_extratropics"],
            **common,
            **kw_extra,
        )

        # Optional emergent constraint on the tropics
        if iav is not None:
            missing = [v for v in IAV_VARS if v not in iav]
            if missing:
                raise ValueError(f"iav is missing variables: {missing}")
            add_emergent_constraint(
                model,
                latent_var_name="gamma_land_tropics",
                observable_var_name="IAV",
                observable_CMIP=iav["gamma_land_iav"],
                observable_CMIP_sigma=iav["gamma_land_iav_se"],
                observable_obs=float(iav["gamma_land_iav_obs"]),
                observable_obs_sigma=float(iav["gamma_land_iav_obs_se"]),
                priors=iav_priors or {},
                rho=iav_rho,
            )

        # Out-of-CMIP process estimates (data)
        if process_factorial is not None:
            _add_delta_factorial(model, process_factorial,
                           cmip_gamma_land_tropics.model.values.tolist(),
                           additive_processes)

        # gamma_land = tropics + extratropics
        pm.Deterministic(
            "gamma_land",
            model["gamma_land_tropics"] + model["gamma_land_extratropics"],
        )

    if factorials is not None and not factorial_exact:
        add_factorial_information(model, factorials, "gamma_land",
                                  covariate=factorial_covariate, priors=factorial_priors,
                                  covariate_processes=factorial_covariate_processes)
    return model


# ── WIEMIP on/off factorial experiments ──────────────────────────────────

# quantity -> list of (host branch, data variable in the factorials Dataset), process kind.
# beta_land is global; gamma_land is regional, one likelihood per region.
FACTORIAL_QUANTITIES = {
    "beta_land": ([("beta_land", "log_beta_ratio")], "multiplicative"),
    "gamma_land": ([("gamma_land_tropics", "gamma_diff_tropics"),
                    ("gamma_land_extratropics", "gamma_diff_extratropics")], "additive"),
}
REGION_OF_BRANCH = {"gamma_land_tropics": "tropics", "gamma_land_extratropics": "extratropics"}
DEFAULT_FACTORIAL_SIGMA_BL = {"beta_land": {"sigma": 0.1}, "gamma_land": {"sigma": 5.0}}
DEFAULT_FACTORIAL_KAPPA = {"mu": 0.0, "sigma": 1.0}


def _for_region(value, region):
    """value, or value[region] if value is a {"tropics", "extratropics"} dict."""
    if isinstance(value, dict) and region in value:
        return value[region]
    return value


def _process_is_fixed(model, branch, process):
    """True if `process` has neither a free delta/log_eta nor a free omega in
    `branch` (e.g. permafrost in the tropics: delta = omega = 0)."""
    names = list(model.named_vars)
    free_theta = any(n.endswith(f"{branch}_delta_{process}") or
                     n.endswith(f"{branch}_log_eta_{process}") for n in names)
    free_omega = f"{branch}_omega_{process}" in names
    return not (free_theta or free_omega)


def _check_factorials(factorials, data_vars):
    for need in list(data_vars) + ["factorial_model", "factorial_process"]:
        if need not in factorials.variables:
            raise ValueError(f"factorials is missing '{need}'")


def _factorial_covariate(factorials, cov, processes=None):
    """Covariate -> float array with one value per experiment (or None).

    If `processes` is given, the covariate is set to 0 for experiments whose
    process is not in it, so their kappa * covariate term vanishes (and a
    missing covariate there does not cause the experiment to be skipped)."""
    if cov is None:
        if processes is not None:
            warnings.warn("covariate_processes is given but there is no covariate; ignored",
                          UserWarning, stacklevel=4)
        return None
    n = factorials.sizes["factorial"]
    if isinstance(cov, str):
        cov = factorials[cov]
    if isinstance(cov, xr.DataArray):
        if "factorial" not in cov.dims:
            raise ValueError("covariate DataArray must have a 'factorial' dimension")
        out = cov.reindex(factorial=factorials["factorial"]).values.astype(float)
    else:
        out = np.asarray(cov, dtype=float)
    if out.shape != (n,):
        raise ValueError(f"covariate must have one value per experiment ({n}), got shape {out.shape}")
    if processes is not None:
        if isinstance(processes, str):
            processes = [processes]
        wanted = {str(p).strip().lower() for p in processes}
        procs = np.array([str(p).strip().lower() for p in factorials["factorial_process"].values])
        unknown = wanted - set(procs)
        if unknown:
            warnings.warn(f"covariate_processes {sorted(unknown)} match no factorial experiment "
                          f"(processes present: {sorted(set(procs))})", UserWarning, stacklevel=4)
        out = np.where(np.isin(procs, list(wanted)), out, 0.0)
    return out


def _select_factorials(factorials, branch, data_var, quantity, kind, process_ok, covariate,
                       covariate_processes=None):
    """Experiments usable in one branch.

    process_ok(p) returns None if process p can be used in `branch`, else the
    reason it cannot. Skipped experiments are listed in a DroppedModelsWarning.
    Returns a dict with labels, process, model, value, covariate (all for the
    kept experiments), or None if none are usable.
    """
    labels = [str(l) for l in factorials["factorial"].values]
    w_names = [str(m) for m in factorials["factorial_model"].values]
    procs = [str(p).strip().lower() for p in factorials["factorial_process"].values]
    y = factorials[data_var].values.astype(float)
    cov = _factorial_covariate(factorials, covariate, covariate_processes)

    skipped, keep = {}, []
    for i in range(len(labels)):
        reasons = []
        why = process_ok(procs[i])
        if why:
            reasons.append(why)
        if not np.isfinite(y[i]):
            reasons.append(f"{data_var} is NaN")
        if cov is not None and not np.isfinite(cov[i]):
            reasons.append("covariate is NaN")
        if reasons:
            skipped[labels[i]] = reasons
        else:
            keep.append(i)
    if skipped:
        lines = "\n".join(f"  - {l}: {'; '.join(r)}" for l, r in skipped.items())
        warnings.warn(
            f"{branch} factorials: using {len(keep)} experiments, skipped {len(skipped)}:\n{lines}",
            DroppedModelsWarning,
            stacklevel=3,
        )
    if not keep:
        warnings.warn(f"{branch} factorials: no usable experiments", DroppedModelsWarning,
                      stacklevel=3)
        return None
    return {
        "labels": [labels[i] for i in keep],
        "process": [procs[i] for i in keep],
        "model": [w_names[i] for i in keep],
        "value": y[keep],
        "covariate": None if cov is None else cov[keep],
    }


def _pinned_from_factorials(factorials, branch, data_var, quantity, kind, processes,
                            omega, covariate, kappa, covariate_processes=None):
    """`pinned` argument for builders.build_vectorized_process_model
    (factorial_exact=True). A process can be pinned only if its omega is not
    fixed at 0 in this branch."""
    def ok(p):
        if p not in processes:
            return f"'{p}' is not a {kind} process of {quantity}"
        if isinstance(omega.get(p), (int, float)) and float(omega[p]) == 0.0:
            return f"'{p}' is switched off (omega fixed at 0) in {branch}"
        return None
    sel = _select_factorials(factorials, branch, data_var, quantity, kind, ok, covariate,
                             covariate_processes)
    if sel is None:
        return None
    return {"process": sel["process"], "model": sel["model"], "value": sel["value"],
            "covariate": sel["covariate"], "kappa": kappa, "name": f"{branch}_factorial"}


def _exact_pinned(factorials, branch, processes, omega, covariate, priors,
                  covariate_processes=None):
    """builders `pinned` for one branch, for factorial_exact=True."""
    quantity = "beta_land" if branch == "beta_land" else "gamma_land"
    branches, kind = FACTORIAL_QUANTITIES[quantity]
    data_var = dict(branches)[branch]
    _check_factorials(factorials, [data_var])
    region = REGION_OF_BRANCH.get(branch)
    priors = priors or {}
    if "sigma_bl" in priors:
        warnings.warn("factorial_exact=True: factorial_priors['sigma_bl'] is ignored "
                      "(exact means sigma_bl = 0).", UserWarning, stacklevel=3)
    return _pinned_from_factorials(
        factorials, branch, data_var, quantity, kind, list(processes), omega,
        _for_region(covariate, region), _for_region(priors.get("kappa"), region),
        covariate_processes,
    )


def add_factorial_information(model, factorials, quantity="beta_land",
                              covariate=None, priors=None, covariate_processes=None):
    """
    Add WIEMIP on/off factorial experiments to a beta_land or gamma_land
    model as data on each land model's own process strength.

    For experiment (w, p), switching process p on/off in land model w:

      beta_land (multiplicative, GLOBAL):
        r_w^p = log(beta_on / beta_off)
              = log eta_w^p [+ kappa * covariate_w^p] + e_w^p
        log eta_w^p = log eta_p + d_common^p + d_w^p

      gamma_land (additive, REGIONAL; separately for r = tropics, extratropics):
        Delta_{w,r}^p = gamma_on - gamma_off in region r
                      = delta_{w,r}^p [+ kappa_r * covariate_w^p] + e_{w,r}^p
        delta_{w,r}^p = delta_{p,r} + e_common^{p,r} + e_w^{p,r}

      e ~ N(0, sigma_bl^2), with one sigma_bl (and kappa) per region for gamma.

    The kappa term is included only if `covariate` is given (default: no
    covariate). If w is one of the host model's ESMs, its own d_w^p (or
    e_w^{p,r}) is used, so the experiment informs that model's process
    strength directly; otherwise (w was dropped from the ensemble fit, or is
    not in it) it is integrated out, as for an independent model:
    variance (1 - rho) omega_p^2 is added.

    Experiments are skipped (with a warning) if their process is not a
    process of the host branch (e.g. permafrost for beta_land), if the
    process is switched off in that branch (delta and omega both fixed, as
    for permafrost in the tropics), or if their data or covariate is NaN.

    Parameters
    ----------
    model : pm.Model
        Built by build_beta_land_model (quantity="beta_land") or
        build_gamma_land_model (quantity="gamma_land").
    factorials : xr.Dataset
        On a `factorial` dimension, as returned by
        wiemip.read_wiemip_sheet.read_wiemip_factorials() (the whole
        read_wiemip_sheet() Dataset can be passed). Uses log_beta_ratio, or
        gamma_diff_tropics and gamma_diff_extratropics, and the coords
        factorial_model / factorial_process.
    quantity : {"beta_land", "gamma_land"}
    covariate : None (default), str, array-like, or xr.DataArray
        Per-experiment covariate. A str names a variable in `factorials`; a
        DataArray on `factorial` is aligned by label; an array must have one
        value per experiment. For gamma_land, a dict {"tropics": ...,
        "extratropics": ...} gives each region its own covariate; otherwise
        the same covariate is used in both regions (each with its own kappa).
    covariate_processes : None (default) or list of process names
        Processes whose experiments get the kappa * covariate term, e.g.
        ["nitrogen", "fire"]. Experiments of other processes have the
        covariate set to 0 (no kappa term, and a NaN covariate does not drop
        them). None: all processes. kappa is shared by the listed processes.
    priors : dict, optional
        "sigma_bl": number (fixed) | {"sigma": s} for HalfNormal(s) | callable.
            Default HalfNormal(0.1) for beta_land (log units), HalfNormal(5)
            for each gamma_land region (PgC/K).
        "kappa": number (fixed) | {"mu", "sigma"} for Normal | callable.
            Default Normal(0, 1), in units of the data per unit covariate,
            so set it to match the covariate's scale. Only used with a
            covariate.
        For gamma_land, either entry can instead be a {"tropics": ...,
        "extratropics": ...} dict.

    Variables added (prefixed with the branch, beta_land or
    gamma_land_tropics / gamma_land_extratropics):
        _factorial_sigma_bl, _factorial_kappa (with a covariate),
        _factorial_lik (observed, dims `<branch>_factorial`).
    """
    if quantity not in FACTORIAL_QUANTITIES:
        raise ValueError(f"quantity must be one of {list(FACTORIAL_QUANTITIES)}")
    branches, kind = FACTORIAL_QUANTITIES[quantity]
    priors = priors or {}
    for b, _ in branches:
        if f"{b}_sqrt_1m_rho" not in model.named_vars:
            raise ValueError(f"{quantity}: model has no '{b}' branch "
                             f"(build it with build_{quantity}_model)")
    _check_factorials(factorials, [d for _, d in branches])
    esms = [str(m) for m in model.coords["model"]]
    proc_dim = "multiplicative_process" if kind == "multiplicative" else "additive_process"
    model_procs = list(model.coords.get(proc_dim, []))

    for branch, data_var in branches:
        region = REGION_OF_BRANCH.get(branch)

        def ok(p, branch=branch):
            if p not in model_procs:
                return f"'{p}' is not a {kind} process of {quantity}"
            if _process_is_fixed(model, branch, p):
                return f"'{p}' is switched off (fixed) in {branch}"
            return None
        sel = _select_factorials(factorials, branch, data_var, quantity, kind, ok,
                                 _for_region(covariate, region), covariate_processes)
        if sel is None:
            continue
        cov = sel["covariate"]
        p_idx = np.array([model_procs.index(p) for p in sel["process"]])
        matched = np.array([w in esms for w in sel["model"]])
        m_idx = np.array([esms.index(w) if w in esms else 0 for w in sel["model"]])

        coord = f"{branch}_factorial"
        with model:
            model.add_coords({coord: sel["labels"]})

            # ---- model-specific process strength, and integrated-out variance
            if kind == "multiplicative":
                theta, common, own, omega = (model[f"{branch}_log_eta"], model[f"{branch}_d_common"],
                                             model[f"{branch}_d_m"], model[f"{branch}_omega_mult"])
            else:
                theta, common, own, omega = (model[f"{branch}_delta"], model[f"{branch}_e_common"],
                                             model[f"{branch}_e_m"], model[f"{branch}_omega_add"])
            mu = theta[p_idx] + common[p_idx] + pt.where(matched, own[p_idx, m_idx], 0.0)
            sd_ind = model[f"{branch}_sqrt_1m_rho"] * omega[p_idx]
            var_ind = pt.where(matched, 0.0, sd_ind ** 2)

            # ---- covariate and residual
            if cov is not None:
                kappa = builders._normal(f"{branch}_factorial_kappa",
                                         _for_region(priors.get("kappa"), region),
                                         DEFAULT_FACTORIAL_KAPPA)
                mu = mu + kappa * cov
            sigma_bl = builders._halfnormal(f"{branch}_factorial_sigma_bl",
                                            _for_region(priors.get("sigma_bl"), region),
                                            DEFAULT_FACTORIAL_SIGMA_BL[quantity])

            pm.Normal(
                f"{branch}_factorial_lik",
                mu=mu,
                sigma=pt.sqrt(sigma_bl ** 2 + var_ind),
                observed=sel["value"],
                dims=coord,
            )
    return model


# ── Emergent constraint ──────────────────────────────────────────────────

IAV_VARS = ("gamma_land_iav", "gamma_land_iav_se",
            "gamma_land_iav_obs", "gamma_land_iav_obs_se")


def add_emergent_constraint(
    model,
    latent_var_name,
    observable_var_name,
    observable_CMIP,
    observable_CMIP_sigma,
    observable_obs,
    observable_obs_sigma,
    priors={},
    rho="shared",
):
    """
    Add an emergent constraint submodel to an existing model.

    The regression residual of each ESM, relative to the real world's
    relationship, is split into a part shared by all ESMs and a part
    specific to each one, as for the baseline and processes in builders:

        Y_m   = m X_m + b + c_common + e_m + eps_m
        Y_obs = m X   + b            + eps_obs
        c_common ~ N(0, rho sigma_Y^2),   e_m ~ N(0, (1 - rho) sigma_Y^2)

    eps_m / eps_obs are the per-model / observational errors. c_common cannot
    be identified, so it is absorbed into the intercept and integrated out
    of the real-world term:

        observable_CMIP ~ Normal(m * latent_var_CMIP + b,
                                 sqrt((1 - rho) sigma_Y^2 + observable_CMIP_sigma^2))
        observable_obs  ~ Normal(m * X_true + b,
                                 sqrt(rho sigma_Y^2 + observable_obs_sigma^2))

    sigma_Y (`regression_sigma_<name>`) is the TOTAL residual scale; the
    scatter of the ESMs about their line is sqrt(1 - rho) sigma_Y
    (`sigma_<name>_CMIP_scatter`). Special cases:
        rho = 0    real world lies on the CMIP line (Cox et al. 2013 style)
        rho = 0.5  real world exchangeable with the ESMs
        rho -> 1   CMIP scatter says little about the real-world offset

   Adapted from CMIP_BAYES/bayes

    Parameters
    ----------
    model : pm.Model
        Existing PyMC model exposing the latent variable `latent_var_name`
        and its per-model counterpart `{latent_var_name}_CMIP` (dims
        "model"), e.g. as built by a correlated random-effects model. 
    latent_var_name : str
        Name of the latent variable already present in `model`.
    observable_var_name : str
        Name used to build the new variables in this submodel
        (e.g. "AMOC").
    observable_CMIP : xr.DataArray, dims ("model",)
        CMIP-simulated values of the observable. May cover only a subset
        of `model`'s models -- it is reindexed against `model.coords["model"]`
        and missing models are masked out.
    observable_CMIP_sigma : float or xr.DataArray, dims ("model",)
        Per-model uncertainty on the simulated observable. Pass a scalar
        to share one value across all models, or an xr.DataArray aligned
        with `observable_CMIP` (same "model" coordinate) for per-model
        values.
    observable_obs : float
        Observed (real-world) value of the observable.
    observable_obs_sigma : float
        Observational uncertainty on `observable_obs`.
    priors : dict, optional
        Optional callable prior constructors keyed by "m", "b", and
        "regression_sigma". If a key is absent, default weakly
        informative priors are used.
    rho : "shared" (default), float, or {"alpha", "beta"}
        Fraction of the regression residual shared by all ESMs.
        "shared" reuses the host model's rho for `latent_var_name` (needs
        `{latent_var_name}_sqrt_rho`, as built by
        builders.build_vectorized_process_model). A number holds it
        fixed (rho=0 reproduces the old behaviour). A dict gives it its own
        Beta(alpha, beta) prior, `rho_<observable_var_name>`.
    """

    with model:
        # Inherit X_true and X_m from the host model
        X_true = model[f"{latent_var_name}"]
        X_m = model[f"{latent_var_name}_CMIP"]

        # Emergent constraint may be calculated on a subset of models
        # Reindex to align
        observable_CMIP = observable_CMIP.reindex(
            model=model.coords["model"],
            fill_value=np.nan,
        )

        # Only grab the models that have simulated observables
        mask = ~np.isnan(observable_CMIP.values)
        if not mask.any():
            raise ValueError(
                f"emergent constraint '{observable_var_name}': none of the models in "
                f"'{latent_var_name}' ({', '.join(map(str, model.coords['model']))}) have "
                "a value of the observable, so the regression cannot be fitted. "
                "Models are matched by name."
            )

        # observable_CMIP_sigma can be shared across models (scalar) or
        # given per model (xr.DataArray aligned like observable_CMIP)
        if np.isscalar(observable_CMIP_sigma):
            cmip_sigma_masked = float(observable_CMIP_sigma)
        else:
            observable_CMIP_sigma = observable_CMIP_sigma.reindex(
                model=model.coords["model"],
                fill_value=np.nan,
            )
            # also drop models whose uncertainty is missing
            mask = mask & np.isfinite(observable_CMIP_sigma.values)
            cmip_sigma_masked = observable_CMIP_sigma[mask].values
        if mask.sum() < 3:
            warnings.warn(
                f"emergent constraint '{observable_var_name}': only {int(mask.sum())} "
                "model(s) have the observable; the regression is barely constrained.",
                UserWarning, stacklevel=3,
            )

        # ===== Regression parameters =====
        if "m" in priors:
            m = priors["m"](f"m_{observable_var_name}")
        else:
            m = pm.Normal(f"m_{observable_var_name}", 0, 5)

        if "b" in priors:
            b = priors["b"](f"b_{observable_var_name}")
        else:
            b = pm.Normal(f"b_{observable_var_name}", 0, 5)

        if "regression_sigma" in priors:
            sigma_Y = priors["regression_sigma"](f"regression_sigma_{observable_var_name}")
        else:
            # Total residual scale (shared + model-specific)
            sigma_Y = pm.HalfNormal(f"regression_sigma_{observable_var_name}", 3.0)

        # ===== Shared fraction of the regression residual =====
        if isinstance(rho, str):
            if rho != "shared":
                raise ValueError("rho must be 'shared', a number, or {'alpha', 'beta'}.")
            sqrt_rho_name = f"{latent_var_name}_sqrt_rho"
            if sqrt_rho_name not in model.named_vars:
                raise ValueError(
                    f"rho='shared' needs '{sqrt_rho_name}' in the host model "
                    "(built by builders.build_vectorized_process_model); "
                    "pass a number or {'alpha', 'beta'} instead."
                )
            rho_v = model[sqrt_rho_name] ** 2
        elif isinstance(rho, dict):
            rho_v = pm.Beta(f"rho_{observable_var_name}",
                            alpha=rho["alpha"], beta=rho["beta"])
        else:
            rho_v = float(rho)
            if not 0.0 <= rho_v <= 1.0:
                raise ValueError("rho must be in [0, 1].")

        # Scatter of the ESMs about their line (model-specific part only)
        sigma_scatter = pm.Deterministic(
            f"sigma_{observable_var_name}_CMIP_scatter",
            pm.math.sqrt(1.0 - rho_v) * sigma_Y,
        )

        # Assume regression scatter and per-model simulated-observable uncertainty are independent sources of error
        sigma_total = pm.Deterministic(
            f"sigma_{observable_var_name}_CMIP_total",
            pm.math.sqrt(sigma_scatter ** 2 + cmip_sigma_masked ** 2),
        )

        # ===== Emergent relationship in the ensemble =====
        pm.Normal(
            f"{observable_var_name}_CMIP_lik",
            mu=m * X_m[mask] + b,
            sigma=sigma_total,
            observed=observable_CMIP[mask].values,
        )

        # ===== Real-world emergent constraint =====
        # Shared residual c_common ~ N(0, rho sigma_Y^2), integrated out
        pm.Normal(
            f"{observable_var_name}_obs_lik",
            mu=m * X_true + b,
            sigma=pm.math.sqrt(rho_v * sigma_Y ** 2 + observable_obs_sigma ** 2),
            observed=observable_obs,
        )

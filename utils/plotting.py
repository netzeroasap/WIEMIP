"""Plotting helpers for the gamma/beta posteriors."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def delta_forest(post, prior, lookup, ax=None, xlim=(-80, 35),
                 processes=("nitrogen", "fire", "veg", "permafrost")):
    """Tropics, extratropics and their global sum for every additive process:
    posterior (coloured) over the prior (gray band)."""
    cb = sns.color_palette("colorblind")
    reg = {"Tropics": cb[1], "Extratropics": cb[0], "Global (sum)": "0.15"}
    ax = ax or plt.gca()
    pt_, px_ = post.gamma_land_tropics_delta, post.gamma_land_extratropics_delta
    qt_, qx_ = prior.gamma_land_tropics_delta, prior.gamma_land_extratropics_delta
    flat = lambda da, p: da.sel(additive_process=p).values.ravel()
    ticks, labels, y = [], [], 0.0
    for p in processes:
        rows = {"Tropics": (flat(pt_, p), flat(qt_, p)),
                "Extratropics": (flat(px_, p), flat(qx_, p)),
                "Global (sum)": (flat(pt_, p) + flat(px_, p), flat(qt_, p) + flat(qx_, p))}
        n_in = int(np.nansum(lookup.sel(process=p).values))
        ax.text(xlim[0], y - 0.25, f"{p}  (in {n_in}/{lookup.sizes['model']} ESMs)",
                fontsize=9, fontweight="bold", va="center", ha="left", color="0.15")
        for name, (s, s0) in rows.items():
            y -= 1
            ticks.append(y); labels.append(name)
            if np.ptp(s) == 0:                          # fixed, e.g. tropical permafrost
                ax.text(0, y, "  fixed at 0", fontsize=7.5, color="0.45", va="center")
                ax.plot(0, y, "o", ms=4, color="0.45"); continue
            p05, p17, p83, p95 = np.percentile(s0, [5, 17, 83, 95])          # prior
            ax.hlines(y, p05, p95, color="0.86", lw=7, zorder=1)
            ax.hlines(y, p17, p83, color="0.75", lw=7, zorder=1)
            q05, q17, q50, q83, q95 = np.percentile(s, [5, 17, 50, 83, 95])  # posterior
            c = reg[name]
            ax.hlines(y, q05, q95, color=c, lw=1.4, zorder=2)
            ax.hlines(y, q17, q83, color=c, lw=4, zorder=2)
            ax.plot(q50, y, "o", ms=6, mfc="white", mec=c, mew=1.8, zorder=3)
            if p05 < xlim[0]:                           # prior runs off the axis
                ax.annotate("", (xlim[0], y), (xlim[0] + 6, y),
                            arrowprops=dict(arrowstyle="->", color="0.6", lw=1))
        y -= 0.9
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8)
    for t, name in zip(ax.get_yticklabels(), labels):
        t.set_color(reg[name])
    ax.axvline(0, color="0.5", lw=0.8, ls=":", zorder=0)
    ax.set_xlim(*xlim); ax.set_ylim(y + 0.4, 0.3)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
    ax.set_xlabel(r"$\delta$ (PgC/K)")
    ax.text(0, 1.0, "posterior: median, 66% (thick), 90% (thin);  gray: prior 66% / 90%",
            transform=ax.transAxes, fontsize=7, color="0.4", va="bottom")
    return ax


def _eta_prior_draws(prior, processes, n=8000, seed=0):
    """Prior draws of eta per process, from prior samples (anything with a
    beta_land_eta variable, e.g. pm.sample_prior_predictive(...).prior) or
    from the priors dict (newpriors.beta_land: log eta_p ~ N(mu, sigma))."""
    if hasattr(prior, "beta_land_eta") or (hasattr(prior, "__contains__") and "beta_land_eta" in prior
                                            and not isinstance(prior, dict)):
        eta = prior["beta_land_eta"]
        return {p: eta.sel(multiplicative_process=p).values.ravel() for p in processes}
    if isinstance(prior, dict) and "eta" in prior:
        rng = np.random.default_rng(seed); out = {}
        for p in processes:
            spec = prior["eta"][p]
            out[p] = (np.full(n, np.exp(float(spec))) if isinstance(spec, (int, float))
                      else np.exp(rng.normal(spec["mu"], spec["sigma"], n)))
        return out
    raise ValueError("prior must contain beta_land_eta samples, or be the beta_land priors dict")


def eta_forest(post, prior, lookup, ax=None, xlim=(0.15, 7.0), processes=None, color=None):
    """Multiplicative process factors eta_p for global beta_land, one row per
    process plus their product (the total factor by which the processes scale
    beta): posterior (coloured) over the prior (gray band), on a log axis
    centred on eta = 1 (no effect)."""
    color = color or sns.color_palette("colorblind")[0]
    ax = ax or plt.gca()
    eta = post.beta_land_eta
    processes = list(processes or eta.multiplicative_process.values)
    pri = _eta_prior_draws(prior, processes)
    rows = [(f"{p}  ({int(np.nansum(lookup.sel(process=p).values))}/{lookup.sizes['model']} ESMs)",
             eta.sel(multiplicative_process=p).values.ravel(), pri[p], color)
            for p in processes]
    m = min(len(v) for v in pri.values())
    rows.append(("all processes (product)",
                 np.prod([eta.sel(multiplicative_process=p).values.ravel() for p in processes], axis=0),
                 np.prod([pri[p][:m] for p in processes], axis=0), "0.15"))

    ticks, labels = [], []
    for k, (name, s, s0, c) in enumerate(rows):
        y = -k - (0.6 if k == len(rows) - 1 else 0)      # small gap before the product row
        ticks.append(y); labels.append(name)
        p05, p17, p83, p95 = np.percentile(s0, [5, 17, 83, 95])          # prior
        ax.hlines(y, p05, p95, color="0.86", lw=9, zorder=1)
        ax.hlines(y, p17, p83, color="0.75", lw=9, zorder=1)
        q05, q17, q50, q83, q95 = np.percentile(s, [5, 17, 50, 83, 95])  # posterior
        ax.hlines(y, q05, q95, color=c, lw=1.4, zorder=2)
        ax.hlines(y, q17, q83, color=c, lw=4.5, zorder=2)
        ax.plot(q50, y, "o", ms=6.5, mfc="white", mec=c, mew=1.8, zorder=3)
        for end, edge, d in ((p05, xlim[0], 1.25), (p95, xlim[1], 1 / 1.25)):   # prior off-axis
            if (end < edge) if d > 1 else (end > edge):
                ax.annotate("", (edge, y), (edge * d, y),
                            arrowprops=dict(arrowstyle="->", color="0.6", lw=1))
    ax.set_xscale("log"); ax.set_xlim(*xlim)
    tk = [t for t in (0.25, 0.5, 1, 2, 4) if xlim[0] <= t <= xlim[1]]
    ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.minorticks_off()
    ax.axvline(1, color="0.5", lw=0.8, ls=":", zorder=0)
    ax.text(1.03, ticks[-1] - 0.5, "no effect", fontsize=7, color="0.45", ha="left", va="center")
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_ylim(ticks[-1] - 0.6, 0.9); ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
    ax.set_xlabel(r"$\eta$ (multiplicative factor on $\beta$)")
    ax.text(0, 1.0, "posterior: median, 66% (thick), 90% (thin);  gray: prior 66% / 90%",
            transform=ax.transAxes, fontsize=7, color="0.4", va="bottom")
    return ax


# ── Prior / posterior densities with the ensemble underneath ────────────

def _swarm_y(v, dot_width, y0=0.0, dy=0.17):
    """1-D beeswarm centred on y0: a dot that would touch one already placed
    moves to the next free level, alternating above and below."""
    levels = [0] + [s * k for k in range(1, 20) for s in (1, -1)]
    ys = np.empty(len(v)); placed = []
    for i in np.argsort(v):
        for lvl in levels:
            y = y0 + lvl * dy
            if not any(abs(v[i] - v[j]) < dot_width and ys[j] == y for j in placed):
                break
        ys[i] = y; placed.append(i)
    return ys


def _auto_xlim(post, data, pad=0.12):
    lo = min(np.percentile(post, 0.5), np.nanmin(data))
    hi = max(np.percentile(post, 99.5), np.nanmax(data))
    w = hi - lo
    return lo - pad * w, hi + pad * w


def prior_posterior_figure(post, prior, data, used=None, prior_pdf=None, xlabel="",
                           xlim=None, clip=None, title=None, label="CMIP",
                           fig=None, subplot_spec=None, legend=True, color=None,
                           label_extremes=True):
    """KDE of the prior (dashed gray) and posterior (filled), and underneath,
    on the same x-axis: posterior and prior intervals (median, 66%, 90%) and
    every ensemble member as a dot (open = not used in the fit).

    post, prior : 1-D arrays of draws (prior draws also give the prior interval)
    data        : xr.DataArray of ensemble values on a `model` dimension
    used        : models used in the fit (default: all)
    prior_pdf   : optional callable pdf(x) to draw the prior curve exactly
                  instead of a KDE of `prior`
    clip        : (lo, hi) passed to the KDEs, e.g. (0, None) for beta > 0
    fig, subplot_spec : draw into an existing figure / GridSpec cell
    label_extremes : name the lowest and highest ensemble members
    Returns (fig, (ax_density, ax_strip)).
    """
    color = color or sns.color_palette("colorblind")[0]
    post, prior = np.asarray(post).ravel(), np.asarray(prior).ravel()
    ok = np.isfinite(data.values); v = data.values[ok]; names = data.model.values[ok]
    in_fit = np.isin(names, used) if used is not None else np.ones(len(v), bool)
    xlim = xlim or _auto_xlim(post, v)
    kde_kw = dict(cut=0, clip=clip) if clip is not None else dict(cut=0)

    if fig is None:
        fig = plt.figure(figsize=(5.2, 3.8), layout="constrained")
    spec = subplot_spec if subplot_spec is not None else fig.add_gridspec(1, 1)[0]
    gs = spec.subgridspec(2, 1, height_ratios=[2, 1.6], hspace=0.04)
    ax, axs = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    axs.sharex(ax)

    # densities
    if prior_pdf is not None:
        x = np.linspace(*xlim, 600)
        ax.plot(x, prior_pdf(x), color="0.55", lw=1.5, ls="--", label="Prior")
    else:
        sns.kdeplot(prior, ax=ax, color="0.55", lw=1.5, ls="--", label="Prior", **kde_kw)
    sns.kdeplot(post, ax=ax, color=color, lw=2, fill=True, alpha=0.25, label="Posterior", **kde_kw)
    ax.set(yticks=[], ylabel="")
    if title: ax.set_title(title, loc="left", fontsize=10)
    ax.tick_params(axis="x", labelbottom=False, length=0)
    if legend: ax.legend(frameon=False, fontsize=8, loc="upper left")

    # intervals
    for y, s, c in [(2.6, post, color), (1.9, prior, "0.55")]:
        q05, q17, q50, q83, q95 = np.percentile(s, [5, 17, 50, 83, 95])
        axs.hlines(y, q05, q95, color=c, lw=1.2); axs.hlines(y, q17, q83, color=c, lw=4.5)
        axs.plot(q50, y, "o", ms=6, mfc="white", mec=c, mew=1.8, zorder=3)

    # ensemble members
    ys = _swarm_y(v, 0.022 * (xlim[1] - xlim[0]), y0=0.75)
    axs.scatter(v[in_fit], ys[in_fit], s=36, color="0.15", edgecolor="white", lw=1.1, zorder=3)
    axs.scatter(v[~in_fit], ys[~in_fit], s=36, facecolor="white", edgecolor="0.15", lw=1.1, zorder=3)
    lo, hi = np.argmin(v), np.argmax(v)
    w = xlim[1] - xlim[0]
    for k, outward in ((lo, "right"), (hi, "left")) if label_extremes else ():  # name the extremes
        near_edge = (v[k] - xlim[0] < 0.2 * w) if k == lo else (xlim[1] - v[k] < 0.2 * w)
        ha = ({"right": "left", "left": "right"}[outward]) if near_edge else outward
        axs.annotate(names[k], (v[k], ys[k]), xytext=(0, 7), textcoords="offset points",
                     ha=ha, va="bottom", fontsize=6.5, color="0.35", annotation_clip=False)
    if (~in_fit).any():
        axs.text(1, 0.12, "○ not in fit", transform=axs.transAxes, fontsize=6.5, color="0.35",
                 ha="right", va="bottom")
    axs.plot([v[in_fit].mean()] * 2, [-0.05, 0.12], color="0.15", lw=1.5)
    axs.text(v[in_fit].mean(), -0.2, "mean", fontsize=6.5, color="0.35", ha="center", va="center")

    axs.set_yticks([2.6, 1.9, 0.75])
    axs.set_yticklabels(["Posterior", "Prior", f"{label} ({int(in_fit.sum())})"], fontsize=8)
    axs.set_ylim(-0.32, 2.95); axs.tick_params(axis="y", length=0)
    axs.set_xlim(*xlim); axs.set_xlabel(xlabel)
    for a in (ax, axs):
        for side in ("top", "right", "left"): a.spines[side].set_visible(False)
    axs.text(1, -0.02, "intervals: median, 66% (thick), 90% (thin)", transform=ax.transAxes,
             fontsize=6.5, color="0.45", ha="right", va="top")
    return fig, (ax, axs)


def beta_prior_posterior(trace, prior, ds, xlim=(0, 3.5), **kw):
    """prior_posterior_figure for global beta_land.

    prior : the beta_land priors dict (newpriors.beta_land, with "log_beta"
            {mu, sigma}: the curve is then the exact lognormal pdf), or prior
            draws containing beta_land (e.g. pm.sample_prior_predictive(...).prior).
    """
    post = trace.posterior.beta_land.values.ravel()
    pdf = None
    if isinstance(prior, dict):
        if "log_beta" not in prior:
            raise ValueError("priors dict has no 'log_beta'; pass prior draws of beta_land instead")
        mu, sd = prior["log_beta"]["mu"], prior["log_beta"]["sigma"]
        draws = np.exp(np.random.default_rng(0).normal(mu, sd, 20000))
        def pdf(x):
            x = np.asarray(x, float); out = np.zeros_like(x); m = x > 0
            out[m] = np.exp(-(np.log(x[m]) - mu) ** 2 / (2 * sd ** 2)) / (x[m] * sd * np.sqrt(2 * np.pi))
            return out
    else:
        draws = prior["beta_land"].values.ravel()
    kw.setdefault("xlabel", r"$\beta$ (PgC/ppm)")
    return prior_posterior_figure(post, draws, ds.beta_land, used=trace.posterior.model.values,
                                  prior_pdf=pdf, xlim=xlim, clip=(0, None), **kw)


_GAMMA_DATA = {"gamma_land": ("gamma_land", r"$\gamma$ (PgC/K)"),
               "gamma_land_tropics": ("gamma_tropics", r"$\gamma_t$ (PgC/K)"),
               "gamma_land_extratropics": ("gamma_extratropics", r"$\gamma_x$ (PgC/K)")}


def gamma_prior_posterior(trace, prior, ds, var="gamma_land", **kw):
    """prior_posterior_figure for gamma_land (or gamma_land_tropics /
    gamma_land_extratropics via `var`). `prior` must hold prior draws of
    `var`, e.g. gamma_priors.prior from pm.sample_prior_predictive."""
    data_var, xlabel = _GAMMA_DATA[var]
    kw.setdefault("xlabel", xlabel)
    return prior_posterior_figure(trace.posterior[var].values.ravel(), prior[var].values.ravel(),
                                  ds[data_var], used=trace.posterior.model.values, **kw)


# ── Process-inclusion table ──────────────────────────────────────────────

def lookup_matrix(lookup, ax=None, used=None, sort=True, color=None,
                  processes=None, figsize=None):
    """Which ESMs include which processes, as a dot matrix.

    One row per model, one column per process: filled dot = included,
    open circle = not included, dash = unknown (NaN, e.g. "?" in the sheet).
    Column headers give the number of models including each process.

    lookup : ds.lookup_table (dims model, process)
    used   : optional list of models used in a fit; others are grayed out
             and marked "not in fit"
    sort   : order models by number of processes included (most first),
             then by name
    """
    color = color or sns.color_palette("colorblind")[0]
    lt = lookup if processes is None else lookup.sel(process=list(processes))
    procs = list(lt.process.values); models = list(lt.model.values)
    vals = lt.transpose("model", "process").values.astype(float)
    if sort:
        order = sorted(range(len(models)), key=lambda i: (-np.nansum(vals[i]), str(models[i]).lower()))
        models = [models[i] for i in order]; vals = vals[order]
    in_fit = np.array([used is None or m in set(used) for m in models])
    nm, npr = vals.shape
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (1.0 + 0.75 * npr + 1.6, 0.6 + 0.26 * nm),
                               layout="constrained")

    for i in range(nm):
        if i % 2 == 0:                                     # light row banding for reading across
            ax.axhspan(i - 0.5, i + 0.5, color="0.96", zorder=0, lw=0)
        c = color if in_fit[i] else "0.7"
        for j in range(npr):
            v = vals[i, j]
            if np.isnan(v):
                ax.plot(j, i, marker="_", ms=9, mew=1.5, color="0.6", zorder=2)
            elif v > 0:
                ax.plot(j, i, "o", ms=9, color=c, mec="white", mew=1, zorder=2)
            else:
                ax.plot(j, i, "o", ms=8, mfc="white", mec="0.75", mew=1.2, zorder=2)

    n_used = int(in_fit.sum())
    heads = [f"{p}\n{int(np.nansum(vals[in_fit, j] > 0))}/{n_used}" for j, p in enumerate(procs)]
    ax.set_xticks(range(npr)); ax.set_xticklabels(heads, fontsize=8.5)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0, pad=4)
    ax.set_yticks(range(nm)); ax.set_yticklabels(models, fontsize=8)
    ax.tick_params(axis="y", length=0)
    for t, ok in zip(ax.get_yticklabels(), in_fit):
        if not ok:
            t.set_color("0.6"); t.set_text(t.get_text())
    ax.set_xlim(-0.6, npr - 0.4); ax.set_ylim(nm - 0.5, -0.5)
    for side in ax.spines.values(): side.set_visible(False)

    notes = "●  included   ○  not included"
    if np.isnan(vals).any(): notes += "   –  unknown"
    if (~in_fit).any(): notes += "   gray: not in fit"
    ax.text(0, -0.5 / (nm + 1), notes, transform=ax.transAxes, fontsize=7, color="0.4",
            ha="left", va="top")
    return ax

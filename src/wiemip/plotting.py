"""Plotting helpers for the gamma/beta posteriors."""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def delta_forest(post, prior=None, lookup=None, ax=None, xlim=(-80, 35),
                 processes=("nitrogen", "fire", "veg", "permafrost"),
                 labels=None, colors=None, process_labels=True):
    """Tropics, extratropics and their global sum for every additive process:
    posterior (coloured) over the prior (gray band).

    post   : one posterior (InferenceData or its .posterior), or a list of
             them to compare fits: each region row then shows one interval
             per fit, stacked and coloured by fit, with a legend.
    prior  : prior draws (e.g. pm.sample_prior_predictive(...).prior), or
             None for no gray band.
    lookup : process lookup table, for the "(in n/M ESMs)" counts; None to
             leave them out.
    labels : one legend label per fit (default "fit 1", "fit 2", ...).
    colors : one colour per fit (default seaborn "colorblind"). With a single
             fit the colours are by region, as before.
    process_labels : True (default) to head each block with the process name
             (and its "(in n/M ESMs)" count if lookup is given); False to
             leave the headings out.
    """
    posts = list(post) if isinstance(post, (list, tuple)) else [post]
    posts = [getattr(p, "posterior", p) for p in posts]
    multi = len(posts) > 1
    labels = list(labels) if labels is not None else [f"fit {i + 1}" for i in range(len(posts))]
    if len(labels) != len(posts):
        raise ValueError(f"got {len(labels)} labels for {len(posts)} fits")
    colors = list(colors) if colors is not None else sns.color_palette("colorblind", len(posts))
    prior = getattr(prior, "prior", prior)

    cb = sns.color_palette("colorblind")
    reg = {"Tropics": cb[1], "Extratropics": cb[0], "Global (sum)": "0.15"}
    ax = ax or plt.gca()
    flat = lambda ds, region, p: ds[f"gamma_land_{region}_delta"].sel(additive_process=p).values.ravel()

    def region_draws(ds, p):
        t, x = flat(ds, "tropics", p), flat(ds, "extratropics", p)
        return {"Tropics": t, "Extratropics": x, "Global (sum)": t + x}

    # spacing of the per-fit intervals within one region row
    dy = 0.0 if not multi else min(0.22, 0.7 / (len(posts) - 1))
    offsets = [(i - (len(posts) - 1) / 2) * dy for i in range(len(posts))]
    lw_thin, lw_thick, ms = (1.4, 4, 6) if not multi else (1.1, 3, 4.5)

    ticks, ylabels, y = [], [], 0.0
    for p in processes:
        fits = [region_draws(ds, p) for ds in posts]
        pri = region_draws(prior, p) if prior is not None else None
        head = p
        if lookup is not None:
            n_in = int(np.nansum(lookup.sel(process=p).values))
            head += f"  (in {n_in}/{lookup.sizes['model']} ESMs)"
        if process_labels:
            ax.text(xlim[0], y - 0.25 - (0.15 if multi else 0), head,
                    fontsize=9, fontweight="bold", va="center", ha="left", color="0.15")
        for name in reg:
            y -= 1 + (0.3 if multi else 0)
            ticks.append(y); ylabels.append(name)
            if pri is not None and np.ptp(pri[name]) > 0:                    # prior
                p05, p17, p83, p95 = np.percentile(pri[name], [5, 17, 83, 95])
                band = 7 if not multi else 7 + 9 * dy * (len(posts) - 1)
                ax.hlines(y, p05, p95, color="0.86", lw=band, zorder=1)
                ax.hlines(y, p17, p83, color="0.75", lw=band, zorder=1)
                if p05 < xlim[0]:                       # prior runs off the axis
                    ax.annotate("", (xlim[0], y), (xlim[0] + 6, y),
                                arrowprops=dict(arrowstyle="->", color="0.6", lw=1))
            for i, f in enumerate(fits):                                      # posteriors
                s, yy = f[name], y + offsets[i]
                c = colors[i] if multi else reg[name]
                if np.ptp(s) == 0:                      # fixed, e.g. tropical permafrost
                    ax.plot(s[0], yy, "o", ms=4, color="0.45" if not multi else c)
                    if i == 0:
                        ax.text(s[0], y, f"  fixed at {s[0]:g}", fontsize=7.5,
                                color="0.45", va="center")
                    continue
                q05, q17, q50, q83, q95 = np.percentile(s, [5, 17, 50, 83, 95])
                ax.hlines(yy, q05, q95, color=c, lw=lw_thin, zorder=2)
                ax.hlines(yy, q17, q83, color=c, lw=lw_thick, zorder=2)
                ax.plot(q50, yy, "o", ms=ms, mfc="white", mec=c, mew=1.6, zorder=3)
        y -= 0.9
    ax.set_yticks(ticks); ax.set_yticklabels(ylabels, fontsize=8)
    for t, name in zip(ax.get_yticklabels(), ylabels):
        t.set_color(reg[name] if not multi else "0.15")
    ax.axvline(0, color="0.5", lw=0.8, ls=":", zorder=0)
    ax.set_xlim(*xlim); ax.set_ylim(y + 0.4, 0.3)
    ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
    ax.set_xlabel(r"$\delta$ (PgC/°C)")
    note = "posterior: median, 66% (thick), 90% (thin)"
    if prior is not None:
        note += ";  gray: prior 66% / 90%"
    ax.text(0, 1.0, note, transform=ax.transAxes, fontsize=7, color="0.4", va="bottom")
    if multi:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=c, lw=3, marker="o", mfc="white", mec=c, ms=5)
                   for c in colors]
        ax.legend(handles, labels, fontsize=7, frameon=False, ncol=len(labels),
                  loc="lower right", bbox_to_anchor=(1.0, 1.02), borderaxespad=0)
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


def eta_forest(post, prior, lookup=None, ax=None, xlim=(0.15, 7.0), processes=None, color=None,
               labels=None, colors=None):
    """Multiplicative process factors eta_p for global beta_land, one row per
    process plus their product (the total factor by which the processes scale
    beta): posterior (coloured) over the prior (gray band), on a log axis
    centred on eta = 1 (no effect).

    post   : one posterior (InferenceData or its .posterior), or a list of
             them to compare fits: each row then shows one interval per fit,
             stacked and coloured by fit, with a legend.
    prior  : prior draws with beta_land_eta (e.g. pm.sample_prior_predictive(
             ...) or its .prior), or the beta_land priors dict.
    lookup : process lookup table, for the "(n/M ESMs)" counts; None to leave
             them out.
    color  : colour for a single fit (default first "colorblind" colour).
    labels : one legend label per fit (default "fit 1", "fit 2", ...).
    colors : one colour per fit (default seaborn "colorblind").
    """
    posts = list(post) if isinstance(post, (list, tuple)) else [post]
    posts = [getattr(p, "posterior", p) for p in posts]
    multi = len(posts) > 1
    labels = list(labels) if labels is not None else [f"fit {i + 1}" for i in range(len(posts))]
    if len(labels) != len(posts):
        raise ValueError(f"got {len(labels)} labels for {len(posts)} fits")
    if colors is None:
        colors = (sns.color_palette("colorblind", len(posts)) if multi
                  else [color or sns.color_palette("colorblind")[0]])
    colors = list(colors)
    if len(colors) < len(posts):
        raise ValueError(f"got {len(colors)} colors for {len(posts)} fits")
    prior = getattr(prior, "prior", prior)
    ax = ax or plt.gca()

    etas = [ps.beta_land_eta for ps in posts]
    processes = list(processes or etas[0].multiplicative_process.values)
    pri = _eta_prior_draws(prior, processes)
    flat = lambda eta, p: eta.sel(multiplicative_process=p).values.ravel()

    def head(p):
        if lookup is None:
            return p
        return f"{p}  ({int(np.nansum(lookup.sel(process=p).values))}/{lookup.sizes['model']} ESMs)"

    # (row label, [posterior draws per fit], prior draws, single-fit colour)
    rows = [(head(p), [flat(e, p) for e in etas], pri[p], colors[0]) for p in processes]
    m = min(len(v) for v in pri.values())
    rows.append(("all processes (product)",
                 [np.prod([flat(e, p) for p in processes], axis=0) for e in etas],
                 np.prod([pri[p][:m] for p in processes], axis=0), "0.15"))

    # spacing of the per-fit intervals within one row
    dy = 0.0 if not multi else min(0.2, 0.6 / (len(posts) - 1))
    offsets = [(i - (len(posts) - 1) / 2) * dy for i in range(len(posts))]
    lw_thin, lw_thick, ms = (1.4, 4.5, 6.5) if not multi else (1.1, 3, 4.5)
    band = 9 if not multi else 9 + 9 * dy * (len(posts) - 1)

    ticks, ylabels = [], []
    for k, (name, fits, s0, c1) in enumerate(rows):
        y = -k - (0.6 if k == len(rows) - 1 else 0)      # small gap before the product row
        ticks.append(y); ylabels.append(name)
        p05, p17, p83, p95 = np.percentile(s0, [5, 17, 83, 95])          # prior
        ax.hlines(y, p05, p95, color="0.86", lw=band, zorder=1)
        ax.hlines(y, p17, p83, color="0.75", lw=band, zorder=1)
        for i, s in enumerate(fits):                                       # posteriors
            c, yy = (colors[i] if multi else c1), y + offsets[i]
            q05, q17, q50, q83, q95 = np.percentile(s, [5, 17, 50, 83, 95])
            ax.hlines(yy, q05, q95, color=c, lw=lw_thin, zorder=2)
            ax.hlines(yy, q17, q83, color=c, lw=lw_thick, zorder=2)
            ax.plot(q50, yy, "o", ms=ms, mfc="white", mec=c, mew=1.8 if not multi else 1.6, zorder=3)
        for end, edge, d in ((p05, xlim[0], 1.25), (p95, xlim[1], 1 / 1.25)):   # prior off-axis
            if (end < edge) if d > 1 else (end > edge):
                ax.annotate("", (edge, y), (edge * d, y),
                            arrowprops=dict(arrowstyle="->", color="0.6", lw=1))
    ax.set_xscale("log"); ax.set_xlim(*xlim)
    tk = [t for t in (0.25, 0.5, 1, 2, 4) if xlim[0] <= t <= xlim[1]]
    ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.minorticks_off()
    ax.axvline(1, color="0.5", lw=0.8, ls=":", zorder=0)
    ax.text(1.03, ticks[-1] - 0.5, "no effect", fontsize=7, color="0.45", ha="left", va="center")
    ax.set_yticks(ticks); ax.set_yticklabels(ylabels, fontsize=8.5)
    ax.set_ylim(ticks[-1] - 0.6, 0.9); ax.tick_params(axis="y", length=0)
    for side in ("top", "right", "left"): ax.spines[side].set_visible(False)
    ax.set_xlabel(r"$\eta$ (multiplicative factor on $\beta$)")
    ax.text(0, 1.0, "posterior: median, 66% (thick), 90% (thin);  gray: prior 66% / 90%",
            transform=ax.transAxes, fontsize=7, color="0.4", va="bottom")
    if multi:
        from matplotlib.lines import Line2D
        handles = [Line2D([], [], color=c, lw=3, marker="o", mfc="white", mec=c, ms=5)
                   for c in colors[:len(posts)]]
        ax.legend(handles, labels, fontsize=7, frameon=False, ncol=len(labels),
                  loc="lower right", bbox_to_anchor=(1.0, 1.02), borderaxespad=0)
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
    every ensemble member used in the fit as a dot (members not in `used`,
    e.g. with no value or no process-inclusion entry, are not shown).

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
    if used is not None:                      # show only models used in the fit
        keep = np.isin(names, used); v, names = v[keep], names[keep]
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
    axs.scatter(v, ys, s=36, color="0.15", edgecolor="white", lw=1.1, zorder=3)
    lo, hi = np.argmin(v), np.argmax(v)
    w = xlim[1] - xlim[0]
    for k, outward in ((lo, "right"), (hi, "left")) if label_extremes else ():  # name the extremes
        near_edge = (v[k] - xlim[0] < 0.2 * w) if k == lo else (xlim[1] - v[k] < 0.2 * w)
        ha = ({"right": "left", "left": "right"}[outward]) if near_edge else outward
        axs.annotate(names[k], (v[k], ys[k]), xytext=(0, 7), textcoords="offset points",
                     ha=ha, va="bottom", fontsize=6.5, color="0.35", annotation_clip=False)
    axs.plot([v.mean()] * 2, [-0.05, 0.12], color="0.15", lw=1.5)
    axs.text(v.mean(), -0.2, "mean", fontsize=6.5, color="0.35", ha="center", va="center")

    axs.set_yticks([2.6, 1.9, 0.75])
    axs.set_yticklabels(["Posterior", "Prior", f"{label} ({len(v)})"], fontsize=8)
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


_GAMMA_DATA = {"gamma_land": ("gamma_land", r"$\gamma$ (PgC/°C)"),
               "gamma_land_tropics": ("gamma_tropics", r"$\gamma_t$ (PgC/°C))"),
               "gamma_land_extratropics": ("gamma_extratropics", r"$\gamma_x$ (PgC/°C))")}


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
    used   : optional list of models used in a fit; other models are not
             shown
    sort   : order models by number of processes included (most first),
             then by name
    """
    color = color or sns.color_palette("colorblind")[0]
    lt = lookup if processes is None else lookup.sel(process=list(processes))
    if used is not None:                      # show only models used in the fit
        lt = lt.sel(model=[m for m in lt.model.values if m in set(used)])
    procs = list(lt.process.values); models = list(lt.model.values)
    vals = lt.transpose("model", "process").values.astype(float)
    if sort:
        order = sorted(range(len(models)), key=lambda i: (-np.nansum(vals[i]), str(models[i]).lower()))
        models = [models[i] for i in order]; vals = vals[order]
    nm, npr = vals.shape
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize or (1.0 + 0.75 * npr + 1.6, 0.6 + 0.26 * nm),
                               layout="constrained")

    for i in range(nm):
        if i % 2 == 0:                                     # light row banding for reading across
            ax.axhspan(i - 0.5, i + 0.5, color="0.96", zorder=0, lw=0)
        for j in range(npr):
            v = vals[i, j]
            if np.isnan(v):
                ax.plot(j, i, marker="_", ms=9, mew=1.5, color="0.6", zorder=2)
            elif v > 0:
                ax.plot(j, i, "o", ms=9, color=color, mec="white", mew=1, zorder=2)
            else:
                ax.plot(j, i, "o", ms=8, mfc="white", mec="0.75", mew=1.2, zorder=2)

    heads = [f"{p}\n{int(np.nansum(vals[:, j] > 0))}/{nm}" for j, p in enumerate(procs)]
    ax.set_xticks(range(npr)); ax.set_xticklabels(heads, fontsize=8.5)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0, pad=4)
    ax.set_yticks(range(nm)); ax.set_yticklabels(models, fontsize=8)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-0.6, npr - 0.4); ax.set_ylim(nm - 0.5, -0.5)
    for side in ax.spines.values(): side.set_visible(False)

    notes = "●  included   ○  not included"
    if np.isnan(vals).any(): notes += "   –  unknown"
    ax.text(0, -0.5 / (nm + 1), notes, transform=ax.transAxes, fontsize=7, color="0.4",
            ha="left", va="top")
    return ax


# ── Comparing posteriors across fits ─────────────────────────────────────

_XLABELS = {"beta_land": r"$\beta$ (PgC/ppm)", **{k: v[1] for k, v in _GAMMA_DATA.items()}}


def compare_posteriors(traces, var, labels=None, sel=None, prior=None, colors=None,
                       xlabel=None, xlim=None, clip=None, title=None,
                       fig=None, subplot_spec=None, legend=True, reference=0):
    """Posteriors of one variable from several fits, in the same style as
    prior_posterior_figure: KDEs on top, and underneath, on the same x-axis,
    one interval row per fit (median, 66% thick, 90% thin).

    traces  : list of InferenceData (or anything with .posterior)
    var     : variable name, e.g. "gamma_land" or "beta_land_eta"
    labels  : legend / row labels, one per trace (default "fit 1", "fit 2", ...)
    sel     : dict for .sel() on variables with extra dims,
              e.g. {"multiplicative_process": "nitrogen"}
    prior   : optional prior draws (anything with `var`, e.g. priors.prior,
              or a 1-D array); drawn dashed gray with its own interval row
    colors  : one colour per trace (default: seaborn "colorblind", in order)
    clip    : (lo, hi) for the KDEs, e.g. (0, None) for beta
    reference : index of the trace whose 66% range is shaded behind the
                interval rows (None for no band)
    fig, subplot_spec : draw into an existing figure / GridSpec cell
    Returns (fig, (ax_density, ax_intervals)).
    """
    traces = list(traces)
    labels = list(labels) if labels is not None else [f"fit {i + 1}" for i in range(len(traces))]
    if len(labels) != len(traces):
        raise ValueError(f"got {len(labels)} labels for {len(traces)} traces")
    colors = list(colors) if colors is not None else sns.color_palette("colorblind", len(traces))

    def draws(obj):
        if isinstance(obj, np.ndarray):
            return obj.ravel()
        post = getattr(obj, "posterior", obj)
        if var not in post:
            raise KeyError(f"'{var}' not found (has: {', '.join(list(post.data_vars)[:8])}, ...)")
        da = post[var]
        if sel:
            da = da.sel(sel)
        extra = [d for d in da.dims if d not in ("chain", "draw")]
        if extra:
            raise ValueError(f"'{var}' has dims {extra}; pick one with sel={{...}}")
        return da.values.ravel()

    samples = [draws(t) for t in traces]
    prior_s = None
    if prior is not None:
        prior_s = draws(getattr(prior, "prior", prior)) if not isinstance(prior, np.ndarray) else prior.ravel()

    if xlim is None:
        allv = np.concatenate(samples)
        lo, hi = np.percentile(allv, [0.5, 99.5]); w = hi - lo
        xlim = (lo - 0.1 * w, hi + 0.1 * w)
    kde_kw = dict(cut=0, clip=clip) if clip is not None else dict(cut=0)

    n_rows = len(traces) + (prior_s is not None)
    if fig is None:
        fig = plt.figure(figsize=(5.2, 2.6 + 0.32 * n_rows), layout="constrained")
    spec = subplot_spec if subplot_spec is not None else fig.add_gridspec(1, 1)[0]
    gs = spec.subgridspec(2, 1, height_ratios=[2, 0.35 + 0.3 * n_rows], hspace=0.04)
    ax, axs = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    axs.sharex(ax)

    # densities: first trace filled, the rest as lines, so overlaps stay readable
    if prior_s is not None:
        sns.kdeplot(prior_s, ax=ax, color="0.55", lw=1.5, ls="--", label="Prior", **kde_kw)
    for k, (s, c, lab) in enumerate(zip(samples, colors, labels)):
        sns.kdeplot(s, ax=ax, color=c, lw=2, fill=(k == 0), alpha=0.2 if k == 0 else 1,
                    label=lab, **kde_kw)
    ax.set(yticks=[], ylabel="")
    ax.tick_params(axis="x", labelbottom=False, length=0)
    if title:
        ax.set_title(title, loc="left", fontsize=10)
    if legend:
        n_leg = len(traces) + (prior_s is not None)
        ax.set_ylim(0, ax.get_ylim()[1] * (1 + 0.13 * n_leg))   # headroom so the legend clears the curves
        ax.legend(frameon=False, fontsize=8, loc="upper left")

    # interval rows, top to bottom in the order given; prior last
    rows = list(zip(samples, colors, labels))
    if prior_s is not None:
        rows.append((prior_s, "0.55", "Prior"))
    ys = -np.arange(len(rows), dtype=float)
    if reference is not None:
        r17, r83 = np.percentile(samples[reference], [17, 83])
        axs.axvspan(r17, r83, color=colors[reference], alpha=0.08, lw=0, zorder=0)
    for y, (s, c, _) in zip(ys, rows):
        q05, q17, q50, q83, q95 = np.percentile(s, [5, 17, 50, 83, 95])
        axs.hlines(y, q05, q95, color=c, lw=1.2, zorder=2)
        axs.hlines(y, q17, q83, color=c, lw=4.5, zorder=2)
        axs.plot(q50, y, "o", ms=6, mfc="white", mec=c, mew=1.8, zorder=3)
    axs.set_yticks(ys); axs.set_yticklabels([r[2] for r in rows], fontsize=8)
    for t, (_, c, _) in zip(axs.get_yticklabels(), rows):
        t.set_color("0.15")
    axs.set_ylim(ys[-1] - 0.6, 0.6); axs.tick_params(axis="y", length=0)
    axs.set_xlim(*xlim)
    axs.set_xlabel(xlabel if xlabel is not None else _XLABELS.get(var, var))
    for a in (ax, axs):
        for side in ("top", "right", "left"):
            a.spines[side].set_visible(False)
    axs.text(1, -0.02, "intervals: median, 66% (thick), 90% (thin)", transform=ax.transAxes,
             fontsize=6.5, color="0.45", ha="right", va="top")
    return fig, (ax, axs)
def lognormal_pdf(x, mu=0.0, sigma=1.0):
    """Returns the log-normal PDF evaluated at x (defaults to mu=0, sigma=1)."""
    x = np.asarray(x, dtype=float)
    pdf = np.zeros_like(x)

    # Compute PDF only for strictly positive values
    mask = x > 0
    x_pos = x[mask]
    pdf[mask] = np.exp(-((np.log(x_pos) - mu) ** 2) / (2 * sigma**2)) / (
        x_pos * sigma * np.sqrt(2 * np.pi)
    )

    return pdf
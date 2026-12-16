"""
Read the WIEMIP land beta/gamma data and the priors from the shared Google Sheet.

Sheet: https://docs.google.com/spreadsheets/d/1LZzbDUE23DCf-s3WLQidOnRoz1OkKCxO

Two tabs are parsed onto a common ``model`` dimension by ``read_wiemip_sheet()``:
  - WIEMIP baseline           : land beta & gamma, global and 30S-30N, and
                                global vegetation carbon (``cveg``, PgC)
  - WIEMIP process inclusion  : 0/1 flags for which processes each land model
                                includes, returned as ``lookup_table`` (dims
                                process, model); "?" (unknown) -> NaN

Beta is read for the globe only (``beta_land``); gamma is read globally and
for 30S-30N, and ``gamma_extratropics`` is computed as the global value minus
the 30S-30N value. "-" entries (no data) are NaN.

The on/off experiments in the WIEMIP factorials tab are put on their own
``factorial`` dimension (one entry per model x process), by
``read_wiemip_factorials()`` and also merged into ``read_wiemip_sheet()``.
Beta is GLOBAL, gamma is REGIONAL:
  - factorial_model, factorial_process   which model / process was switched
  - eta            = beta_on / beta_off (global)
  - log_beta_ratio = log(eta)           (r_w^p, estimates log eta_p,w)
  - gamma_diff_tropics      = gamma_on - gamma_off, 30S-30N   (delta_p,w, tropics)
  - gamma_diff_extratropics = gamma_on - gamma_off, outside 30S-30N
  - gamma_diff              = tropics + extratropics (global, derived)
  - cveg_on, cveg_off       vegetation carbon with the process on / off (PgC,
                            global); only in blocks that have these columns
                            (currently nitrogen and fire), NaN elsewhere
  - log_cveg_ratio          = log(cveg_on / cveg_off), computed here
  - cveg_diff               = cveg_on - cveg_off (PgC), computed here
  - log_cveg_ratio_sheet    the sheet's own "log cVeg ratio" column; a warning
                            lists experiments where it disagrees with the
                            computed value
Factorial model names are mapped onto the baseline-tab names (see
``_match_model``); ``factorial_in_baseline`` flags the ones that matched.

The gamma_land_iav tab (emergent-constraint data, CMIP ESMs) is read
separately by ``read_gamma_iav()``.

The PRIORS tab is read separately by ``read_priors_sheet()`` (unchanged from
TCRE_ASSESSMENT/utils/read_betagamma_sheet.py).

Usage:
    python utils/read_wiemip_sheet.py [out.nc]
or
    from wiemip.read_wiemip_sheet import read_wiemip_sheet, read_priors_sheet
    ds = read_wiemip_sheet()
"""
import sys
import warnings

import numpy as np
import pandas as pd
import xarray as xr

SHEET_ID = "1LZzbDUE23DCf-s3WLQidOnRoz1OkKCxO"
EXPORT_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=xlsx"

BASELINE_TAB = "WIEMIP baseline"
PROCESS_TAB = "WIEMIP process inclusion"
FACTORIAL_TAB = "WIEMIP factorials"

# Block titles in the factorials tab -> lookup-table process. A title with a
# parenthesised suffix, e.g. "Permafrost (pinc-panther)", is a variant of that
# process: it keeps the process and the suffix goes into the label.
FACTORIAL_PROCESSES = {
    "permafrost": "permafrost",
    "fire": "fire",
    "nitrogen": "nitrogen",
    "dynamic veg": "veg",
}
# Variant of the permafrost block used when use_pinc_panther=True; otherwise
# the plain "Permafrost" block is used. Only one is read, named "permafrost".
PINC_PANTHER_VARIANT = "pinc-panther"
# Column headers within each block (required in every block)
FACTORIAL_COLUMNS = {
    "global eta": "eta",
    "tropical delta": "gamma_diff_tropics",
    "extratropical delta": "gamma_diff_extratropics",
}
# Optional columns: NaN for blocks that do not have them
FACTORIAL_OPTIONAL_COLUMNS = {
    "cveg on (pgc)": "cveg_on",
    "cveg off (pgc)": "cveg_off",
    "log cveg ratio": "log_cveg_ratio_sheet",
}
# Tolerance for the sheet's log cVeg ratio vs log(cveg_on / cveg_off)
CVEG_RATIO_TOL = 1e-3
# Known spelling differences between tabs, after _norm_name()
NAME_ALIASES = {"lpxbem": "lpxbern"}


def _header_row(df, label="MODEL NAME"):
    """Index of the row whose first column matches `label`."""
    hits = df.index[df.iloc[:, 0].astype(str).str.strip().str.upper() == label]
    if len(hits) == 0:
        raise ValueError(f"could not find header row '{label}'")
    return hits[0]


def _to_float(s):
    """Numeric coercion that tolerates '±0.66'-style strings."""
    return pd.to_numeric(
        s.astype(str).str.replace("±", "", regex=False).str.strip(), errors="coerce"
    )


def _parse_wiemip_baseline(df):
    h = _header_row(df, label="MODEL")
    hdr = df.iloc[h].astype(str).str.strip().str.upper()
    body = df.iloc[h + 1:].dropna(subset=[0])
    models = body.iloc[:, 0].astype(str).str.strip().values

    # sheet header -> (variable name, units, long_name)
    cols = {
        "BETA (GLOBAL)":   ("beta_land",     "PgC/ppm", "land beta, global"),
        "GAMMA (GLOBAL)":  ("gamma_land",    "PgC/K",   "land gamma, global"),
        "GAMMA (30S-30N)": ("gamma_tropics", "PgC/K",   "land gamma, 30S-30N (global T)"),
        "GLOBAL CVEG (PGC)": ("cveg",        "PgC",     "vegetation carbon, global"),
    }
    missing = [k for k in cols if k not in hdr.values]
    if missing:
        raise ValueError(f"{BASELINE_TAB}: missing columns {missing}")

    data_vars = {}
    for key, (name, units, long_name) in cols.items():
        c = int(np.flatnonzero(hdr.values == key)[0])
        data_vars[name] = ("model", _to_float(body.iloc[:, c]).values,
                           {"units": units, "long_name": long_name,
                            "sheet_tab": BASELINE_TAB})

    # Gamma extratropics (poleward of 30 degrees) = global - tropics.
    # Beta is global only.
    data_vars["gamma_extratropics"] = (
        "model", data_vars["gamma_land"][1] - data_vars["gamma_tropics"][1],
        {"units": "PgC/K",
         "long_name": "land gamma, outside 30S-30N (global T)",
         "derived": "gamma_land - gamma_tropics"},
    )
    return xr.Dataset(data_vars, coords={"model": models})


def _parse_wiemip_process_inclusion(df):
    """0/1 process flags -> DataArray `lookup_table` with dims (process, model).
    Non-numeric entries such as "?" become NaN (models with any NaN flag are
    dropped by the model builders)."""
    h = _header_row(df, label="MODEL")
    header = df.iloc[h]
    body = df.iloc[h + 1:].dropna(subset=[0])
    models = body.iloc[:, 0].astype(str).str.strip().values

    cols = [c for c in range(1, df.shape[1]) if pd.notna(header.iloc[c])]
    processes = [str(header.iloc[c]).strip().lower() for c in cols]
    flags = np.column_stack([_to_float(body.iloc[:, c]).values for c in cols])

    bad = ~np.isin(flags, [0.0, 1.0]) & ~np.isnan(flags)
    if bad.any():
        r, c = np.argwhere(bad)[0]
        raise ValueError(
            f"{PROCESS_TAB}: {models[r]}/{processes[c]} = {flags[r, c]}, expected 0 or 1"
        )

    lookup = xr.DataArray(
        flags.T,
        dims=("process", "model"),
        coords={"process": processes, "model": models},
        attrs={"long_name": "process included in land model (1) or not (0)",
               "sheet_tab": PROCESS_TAB},
    )
    return xr.Dataset({"lookup_table": lookup})


def _norm_name(name):
    """Comparison key for model names: lower case, letters and digits only
    (so LPJ_EOSIM == LPJ-EOSIM), with NAME_ALIASES applied."""
    key = "".join(ch for ch in str(name).lower() if ch.isalnum())
    return NAME_ALIASES.get(key, key)


def _match_model(name, baseline_models):
    """Baseline-tab name for a factorial-tab model name, or None."""
    lookup = {_norm_name(m): m for m in baseline_models}
    return lookup.get(_norm_name(name))


def _factorial_block_process(title):
    """'Dynamic Veg' -> ('veg', ''); 'Permafrost (pinc-panther)' -> ('permafrost', 'pinc-panther')."""
    t = str(title).strip()
    variant = ""
    if "(" in t and t.endswith(")"):
        t, variant = t[: t.index("(")].strip(), t[t.index("(") + 1:-1].strip()
    key = t.lower()
    if key not in FACTORIAL_PROCESSES:
        raise ValueError(f"{FACTORIAL_TAB}: unknown process block '{title}'")
    return FACTORIAL_PROCESSES[key], variant


def _parse_wiemip_factorials(df, baseline_models=(), use_pinc_panther=False):
    """On/off experiments -> Dataset on a `factorial` dimension.

    Only one permafrost block is read: the plain "Permafrost" block if
    `use_pinc_panther` is False, or "Permafrost (pinc-panther)" if True. Either
    way its process is "permafrost" with no variant in the label. From the
    pinc-panther block only "Extratropical delta" is read; eta and the tropical
    delta are set to NaN.

    The tab has one block of columns per process, side by side:
        <Process> | Global eta | Tropical delta | Extratropical delta
    with the model names under <Process> and a blank column between blocks.
    eta = beta_on / beta_off (global); delta = gamma_on - gamma_off (PgC/K)
    for 30S-30N and outside it. Rows with no numbers are skipped.
    """
    cells = df.fillna("").astype(str).apply(lambda c: c.str.strip())
    hits = np.argwhere(cells.map(str.lower).values == "global eta")
    if len(hits) == 0:
        raise ValueError(f"{FACTORIAL_TAB}: no 'Global eta' header found")
    h = int(hits[0][0])
    header = cells.iloc[h].str.lower()

    rows = []
    for _, c_eta in hits[hits[:, 0] == h]:
        c0 = int(c_eta) - 1  # block title / model-name column
        proc, variant = _factorial_block_process(cells.iat[h, c0])
        if proc == "permafrost":
            is_pinc = variant.lower() == PINC_PANTHER_VARIANT
            if is_pinc != use_pinc_panther or (variant and not is_pinc):
                continue
            variant = ""
        pinc_only_extratropics = proc == "permafrost" and use_pinc_panther
        # this block's columns: up to the next blank header cell
        col = {}
        c = c0 + 1
        while c < df.shape[1] and header.iloc[c] != "":
            if header.iloc[c] in FACTORIAL_COLUMNS:
                col[FACTORIAL_COLUMNS[header.iloc[c]]] = c
            elif header.iloc[c] in FACTORIAL_OPTIONAL_COLUMNS:
                col[FACTORIAL_OPTIONAL_COLUMNS[header.iloc[c]]] = c
            c += 1
        missing = [k for k, v in FACTORIAL_COLUMNS.items() if v not in col]
        if missing:
            raise ValueError(f"{FACTORIAL_TAB}: block '{cells.iat[h, c0]}' missing columns {missing}")
        for r in range(h + 1, df.shape[0]):
            name = cells.iat[r, c0]
            if name == "":  # blank rows can occur inside a block
                continue
            vals = {v: _to_float(pd.Series([df.iat[r, cc]])).iloc[0] for v, cc in col.items()}
            for v in FACTORIAL_OPTIONAL_COLUMNS.values():
                vals.setdefault(v, np.nan)
            if pinc_only_extratropics:
                # pinc-panther is an extratropical permafrost correction: only its
                # "Extratropical delta" column is data (the eta and tropical columns
                # are placeholder zeros), so the others are left missing.
                vals["eta"] = vals["gamma_diff_tropics"] = np.nan
            if any(np.isfinite(vals[v]) for v in FACTORIAL_COLUMNS.values()):
                rows.append({"name": name, "process": proc, "variant": variant, **vals})

    if not rows:
        raise ValueError(f"{FACTORIAL_TAB}: no factorial experiments found")
    if not any(r["process"] == "permafrost" for r in rows):
        which = f"Permafrost ({PINC_PANTHER_VARIANT})" if use_pinc_panther else "Permafrost"
        raise ValueError(f"{FACTORIAL_TAB}: no '{which}' block found")
    tab = pd.DataFrame(rows)
    matched = [_match_model(n, baseline_models) for n in tab["name"]]
    models = [m if m is not None else n.replace("_", "-") for m, n in zip(matched, tab["name"])]
    labels = [f"{m}/{p}" + (f" ({v})" if v else "")
              for m, p, v in zip(models, tab["process"], tab["variant"])]
    if len(set(labels)) != len(labels):
        dup = sorted({l for l in labels if labels.count(l) > 1})
        raise ValueError(f"{FACTORIAL_TAB}: duplicate model/process entries {dup}")

    cv_on = tab["cveg_on"].values.astype(float)
    cv_off = tab["cveg_off"].values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        cv_ratio = np.where((cv_on > 0) & (cv_off > 0), np.log(cv_on / cv_off), np.nan)
    cv_sheet = tab["log_cveg_ratio_sheet"].values.astype(float)
    off = np.isfinite(cv_ratio) & np.isfinite(cv_sheet) & (np.abs(cv_ratio - cv_sheet) > CVEG_RATIO_TOL)
    if off.any():
        lines = "\n".join(f"  - {labels[i]}: sheet {cv_sheet[i]:+.4f}, "
                          f"log({cv_on[i]:g}/{cv_off[i]:g}) = {cv_ratio[i]:+.4f}"
                          for i in np.flatnonzero(off))
        warnings.warn(f"{FACTORIAL_TAB}: 'log cVeg ratio' disagrees with log(cVeg on / cVeg off); "
                      f"using the computed value (log_cveg_ratio):\n{lines}",
                      UserWarning, stacklevel=3)

    eta = tab["eta"].values.astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(eta > 0, np.log(eta), np.nan)
    trop = tab["gamma_diff_tropics"].values.astype(float)
    extra = tab["gamma_diff_extratropics"].values.astype(float)

    def attrs(units, long_name, region):
        return {"units": units, "long_name": long_name, "region": region,
                "sheet_tab": FACTORIAL_TAB}

    ds = xr.Dataset(
        {
            "eta": ("factorial", eta,
                    attrs("1", "beta_on / beta_off", "global")),
            "log_beta_ratio": ("factorial", ratio,
                               attrs("1", "log(beta_on / beta_off): estimate of log eta_p,w", "global")),
            "gamma_diff_tropics": ("factorial", trop,
                                   attrs("PgC/K", "gamma_on - gamma_off: estimate of delta_p,w", "30S-30N")),
            "gamma_diff_extratropics": ("factorial", extra,
                                        attrs("PgC/K", "gamma_on - gamma_off: estimate of delta_p,w",
                                              "outside 30S-30N")),
            "gamma_diff": ("factorial", trop + extra,
                           {**attrs("PgC/K", "gamma_on - gamma_off: estimate of delta_p,w", "global"),
                            "derived": "gamma_diff_tropics + gamma_diff_extratropics"}),
            "cveg_on": ("factorial", cv_on,
                        attrs("PgC", "vegetation carbon, process on", "global")),
            "cveg_off": ("factorial", cv_off,
                         attrs("PgC", "vegetation carbon, process off", "global")),
            "cveg_diff": ("factorial", cv_on - cv_off,
                          {**attrs("PgC", "cveg_on - cveg_off", "global"),
                           "derived": "cveg_on - cveg_off"}),
            "log_cveg_ratio": ("factorial", cv_ratio,
                               {**attrs("1", "log(cveg_on / cveg_off)", "global"),
                                "derived": "log(cveg_on / cveg_off)"}),
            "log_cveg_ratio_sheet": ("factorial", cv_sheet,
                                     attrs("1", "log cVeg ratio as given in the sheet", "global")),
        },
        coords={
            "factorial": labels,
            "factorial_model": ("factorial", np.array(models, dtype=object)),
            "factorial_process": ("factorial", tab["process"].values.astype(object)),
            "factorial_variant": ("factorial", tab["variant"].values.astype(object)),
            "factorial_sheet_name": ("factorial", tab["name"].values.astype(object)),
            "factorial_in_baseline": ("factorial", np.array([m is not None for m in matched])),
        },
    )
    ds.attrs["permafrost_block"] = (f"Permafrost ({PINC_PANTHER_VARIANT})"
                                    if use_pinc_panther else "Permafrost")
    return ds


def read_wiemip_factorials(source=EXPORT_URL, baseline_models=None, use_pinc_panther=False):
    """Return the WIEMIP factorials tab as a Dataset on `factorial`.

    `use_pinc_panther` picks the permafrost block (see read_wiemip_sheet).

    Model names are mapped onto `baseline_models` (default: the models in
    the WIEMIP baseline tab). `source` can be the export URL or a local .xlsx.
    """
    sheets = pd.read_excel(source, sheet_name=[BASELINE_TAB, FACTORIAL_TAB], header=None)
    if baseline_models is None:
        baseline_models = _parse_wiemip_baseline(sheets[BASELINE_TAB]).model.values
    return _parse_wiemip_factorials(sheets[FACTORIAL_TAB], baseline_models, use_pinc_panther)


def read_wiemip_sheet(source=EXPORT_URL, use_pinc_panther=False):
    """Return an xarray.Dataset with the WIEMIP baseline and process-inclusion
    tabs merged on `model`, plus the factorials tab on `factorial`.

    Variables: beta_land (global), gamma_land, gamma_tropics,
    gamma_extratropics, cveg (global, PgC) (model), lookup_table (process, model),
    eta, log_beta_ratio (global), gamma_diff_tropics, gamma_diff_extratropics,
    gamma_diff (global) (factorial).

    `use_pinc_panther` picks which permafrost factorials are read, both
    stored as process "permafrost": False (default) reads the "Permafrost"
    block (col V); True reads "Permafrost (pinc-panther)" (col AA) instead.

    `source` can be the export URL (default) or a local .xlsx path.
    """
    sheets = pd.read_excel(source, sheet_name=[BASELINE_TAB, PROCESS_TAB, FACTORIAL_TAB],
                           header=None)
    baseline = _parse_wiemip_baseline(sheets[BASELINE_TAB])
    ds = xr.merge(
        [baseline,
         _parse_wiemip_process_inclusion(sheets[PROCESS_TAB]),
         _parse_wiemip_factorials(sheets[FACTORIAL_TAB], baseline.model.values,
                                  use_pinc_panther)],
        join="outer", combine_attrs="drop_conflicts",
    )
    ds.attrs["source"] = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}"
    return ds


IAV_TAB = "gamma_land_iav"


def _parse_gamma_iav(df):
    h = _header_row(df)
    body = df.iloc[h + 1:].dropna(subset=[0])
    names = body.iloc[:, 0].astype(str).str.strip()
    is_obs = names.str.upper() == "OBS"
    mod, obs = body[~is_obs], body[is_obs]

    units = "GtC/yr/K"
    ds = xr.Dataset(
        {
            "gamma_land_iav": ("model", _to_float(mod.iloc[:, 1]).values,
                               {"units": units, "long_name": "land gamma from IAV"}),
            "gamma_land_iav_se": ("model", _to_float(mod.iloc[:, 2]).values,
                                  {"units": units,
                                   "long_name": "std. error of dCO2 vs dT regression"}),
            "gamma_land_iav_comment": ("model", mod.iloc[:, 3].fillna("").astype(str).values),
        },
        coords={"model": names[~is_obs].values},
    )
    if len(obs):
        ds["gamma_land_iav_obs"] = ((), float(_to_float(obs.iloc[:, 1]).iloc[0]), {"units": units})
        ds["gamma_land_iav_obs_se"] = ((), float(_to_float(obs.iloc[:, 2]).iloc[0]), {"units": units})
    return ds


def read_gamma_iav(source=EXPORT_URL):
    """Read the gamma_land_iav tab (emergent-constraint data for the tropical
    land carbon-climate feedback, Cox et al. 2013 style).

    Returns a Dataset on its own `model` dimension (NOT merged into
    read_wiemip_sheet(), because the models are CMIP ESMs, not WIEMIP land
    models):
        gamma_land_iav        (model)  sensitivity of the CO2 growth rate to
                                       tropical temperature IAV (GtC/yr/K)
        gamma_land_iav_se     (model)  its standard error
        gamma_land_iav_obs    ()       observed value
        gamma_land_iav_obs_se ()       its standard error
    Pass it as build_gamma_land_model(..., iav=read_gamma_iav()).
    `source` can be the export URL (default) or a local .xlsx path.
    """
    df = pd.read_excel(source, sheet_name=IAV_TAB, header=None)
    ds = _parse_gamma_iav(df)
    ds.attrs["source"] = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}"
    ds.attrs["sheet_tab"] = IAV_TAB
    return ds


# ── PRIORS tab -> config.newpriors-style namespace ──────────────────────
# Parameters whose spec always carries an explicit "dist" key in newpriors
# (the builders dispatch on it); elsewhere Normal / HalfNormal / Beta are
# implied by which of mu / sigma / alpha / beta are given.
_EXPLICIT_DIST = ("delta", "baseline", "beta")
_IMPLIED_DIST = ("Normal", "HalfNormal", "Beta")
# Optional columns passed through when present (e.g. HalfStudentT nu,
# TruncatedNormal / Uniform bounds)
_SPEC_COLS = ("mu", "sigma", "alpha", "beta", "nu", "lower", "upper")


def _num(v):
    return None if pd.isna(v) else float(v)


def _prior_spec(row):
    """One PRIORS row -> the value newpriors stores for that parameter."""
    dist = str(row["distribution"]).strip()
    if dist == "Fixed":
        return float(row["fixed_value"])
    vals = {c: _num(row[c]) for c in _SPEC_COLS if c in row.index and _num(row[c]) is not None}
    if dist == "Beta":
        return {"alpha": vals["alpha"], "beta": vals["beta"]}
    if dist == "HalfNormal" and row["parameter"] not in _EXPLICIT_DIST:
        return {"sigma": vals["sigma"]}
    if dist == "Normal" and row["parameter"] not in _EXPLICIT_DIST:
        return {"mu": vals["mu"], "sigma": vals["sigma"]}
    return {"dist": dist, **vals}


def _parse_priors(df):
    """Rebuild the config.newpriors blocks from the PRIORS tab.

    Row conventions (columns component, region, parameter, process,
    distribution, mu, sigma, alpha, beta, fixed_value):
      alpha / TCR            -> alpha["TCR_mu"], alpha["TCR_sigma"]
      alpha / pco2_ref       -> alpha["pco2_ref"] (Fixed; default 280 ppm)
      constant / K           -> K
      gamma_land rows        -> gamma_land[region][...]
      process given          -> block[parameter][process]
      beta_land/nitrogen_obs -> {"values": [mu, ...], "sigma": sigma}
      ocean lkj / lkj_sd     -> block["lkj"]["eta"] / ["sd_sigma"]
      anything else          -> block[parameter]
    """
    h = _header_row(df, "COMPONENT")
    tab = df.iloc[h + 1:].copy()
    tab.columns = [str(c).strip() for c in df.iloc[h]]
    tab = tab[tab["component"].notna()]
    tab = tab[tab["component"].astype(str).str.strip() != ""]
    for c in ("component", "region", "parameter", "process", "distribution"):
        # object dtype so None survives (a float column would turn it to NaN)
        tab[c] = tab[c].astype(object).map(lambda v: None if pd.isna(v) else str(v).strip())
        tab[c] = tab[c].astype(object).where(tab[c].notna(), None)

    out = {"alpha": {}, "beta_land": {}, "gamma_land": {}}
    K = None
    nobs_vals, nobs_sig = [], []
    for _, r in tab.iterrows():
        comp, par, proc = r["component"], r["parameter"], r["process"]
        proc = None if proc is None or pd.isna(proc) else proc
        if comp == "constant" and par == "K":
            K = float(r["fixed_value"])
            continue
        if comp == "alpha":
            if par == "TCR":
                out["alpha"]["TCR_mu"] = float(r["mu"])
                out["alpha"]["TCR_sigma"] = float(r["sigma"])
            else:
                out["alpha"][par] = _prior_spec(r)
            continue
        if comp == "beta_land" and par == "nitrogen_obs":
            nobs_vals.append(float(r["mu"]))
            nobs_sig.append(float(r["sigma"]))
            continue
        if comp == "gamma_land":
            block = out["gamma_land"].setdefault(r["region"], {})
        else:
            block = out.setdefault(comp, {})
        spec = _prior_spec(r)
        if par == "lkj":
            block.setdefault("lkj", {})["eta"] = spec
        elif par == "lkj_sd":
            block.setdefault("lkj", {})["sd_sigma"] = spec["sigma"]
        elif proc is not None:
            block.setdefault(par, {})[proc] = spec
        else:
            block[par] = spec

    if K is None:
        raise ValueError("PRIORS tab has no 'constant / K' row")
    out["alpha"].setdefault("pco2_ref", 280.0)
    if nobs_vals:
        sig = nobs_sig[0] if len(set(nobs_sig)) == 1 else nobs_sig
        out["beta_land"]["nitrogen_obs"] = {"values": nobs_vals, "sigma": sig}
    return K, out


def read_priors_sheet(source=EXPORT_URL):
    """Read the PRIORS tab and return it in the form config.newpriors has.

    Returns a SimpleNamespace with the same attributes as the module
    (K, RHO, LOG_ETA_DEFAULT, BETA_PROCESSES, alpha, beta_land, gamma_land,
    beta_ocean, gamma_ocean, joint_ocean), so it is a drop-in::

        newpriors = read_priors_sheet()
        build_beta_land_model(..., priors=newpriors.beta_land)

    `source` can be the export URL (default) or a local .xlsx path.
    RHO and LOG_ETA_DEFAULT are taken from beta_land (rho, first eta).
    """
    from types import SimpleNamespace

    df = pd.read_excel(source, sheet_name="PRIORS", header=None)
    K, blocks = _parse_priors(df)
    bl = blocks.get("beta_land", {})
    eta = bl.get("eta", {})
    return SimpleNamespace(
        K=K,
        RHO=dict(bl["rho"]) if "rho" in bl else None,
        LOG_ETA_DEFAULT=dict(next(iter(eta.values()))) if eta else None,
        BETA_PROCESSES=tuple(eta),
        **blocks,
    )


if __name__ == "__main__":
    ds = read_wiemip_sheet()
    print(ds)
    if len(sys.argv) > 1:
        ds.to_netcdf(sys.argv[1])
        print(f"wrote {sys.argv[1]}")

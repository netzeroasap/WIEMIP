"""
Read the CMIP data in the shared beta/gamma Google Sheet into a single
xarray Dataset, exactly as TCRE_ASSESSMENT/utils/read_betagamma_sheet.py
does (this is a copy of its data-reading part).

Use this for the CMIP ESM ensemble, including the emergent-constraint (IAV)
data; use read_wiemip_sheet for the WIEMIP land models.

Sheet: https://docs.google.com/spreadsheets/d/1LZzbDUE23DCf-s3WLQidOnRoz1OkKCxO

Four tabs are parsed onto a common ``model`` dimension:
  - beta_gamma        : land/ocean beta & gamma at 2xCO2 (+ Arora et al. 2020 values)
  - process_inclusion : 0/1 flags for which processes each ESM includes,
                        returned as ``lookup_table`` (dims process, model);
                        NaN for models not listed in the tab
  - gamma_land_iav    : interannual-variability gamma_land (GtC/yr/K), with OBS
  - ocean predictors  : emergent-constraint predictors for ocean uptake, with obs
                        (optional: skipped if the tab is absent)

plus, from one more tab, only selected process factorials:
  - Non-WIEMIP factorial : eta and tropical/extratropical delta of the
                           UKESM1-1 _nodgvm (veg), _no_Nlim (nitrogen) and
                           _fire (fire) runs, and the global eta of the
                           ACCESS-ESM_CN (nitrogen) run (its deltas are NaN),
                           as pseudo-WIEMIP factorials on a ``factorial``
                           dimension (same variables as
                           read_wiemip_factorials), for ``factorials=ds``

Land beta/gamma for 30S-30N are read as ``beta_tropics``/``gamma_tropics``;
``beta_extratropics``/``gamma_extratropics`` are computed as the global
land value (``beta_land``/``gamma_land``) minus the tropics.

Observational values are stored as scalar variables (``*_obs``, ``*_obs_unc``).
Multi-model mean/std rows are dropped (recompute them from the data).

The PRIORS tab is read by ``read_priors_sheet()``, re-exported here from
wiemip.read_wiemip_sheet (one copy of the priors parser).

Usage:
    from wiemip.read_cmip_sheet import read_cmip_sheet, read_priors_sheet
    ds = read_cmip_sheet()
    gamma_model = models.build_gamma_land_model(
        ds.gamma_tropics, ds.gamma_extratropics, ds.lookup_table,
        read_priors_sheet().gamma_land, iav=ds)       # emergent constraint
"""
import sys

import numpy as np
import pandas as pd
import xarray as xr

SHEET_ID = "1LZzbDUE23DCf-s3WLQidOnRoz1OkKCxO"
EXPORT_URL = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}/export?format=xlsx"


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


def _parse_beta_gamma(df):
    h = _header_row(df)
    body = df.iloc[h + 1:]
    # Model rows are contiguous below the header; stop at the first blank name
    blank = body.iloc[:, 0].isna()
    body = body.loc[: blank.idxmax() - 1] if blank.any() else body
    models = body.iloc[:, 0].astype(str).str.strip().values

    # column index -> (variable name, units, long_name)
    cols = {
        5: ("beta_land", "PgC/ppm", "land beta, global"),
        6: ("gamma_land", "PgC/K", "land gamma, global"),
        7: ("beta_tropics", "PgC/ppm", "land beta, 30S-30N"),
        8: ("gamma_tropics", "PgC/K", "land gamma, 30S-30N (global T)"),
        9: ("beta_ocean", "PgC/ppm", "ocean beta"),
        10: ("gamma_ocean", "PgC/K", "ocean gamma"),
        12: ("alpha_arora", "K/ppm", "alpha, Arora et al. (2020) Table A1"),
        13: ("beta_land_arora", "PgC/ppm", "land beta, Arora et al. (2020)"),
        14: ("gamma_land_arora", "PgC/K", "land gamma, Arora et al. (2020)"),
        15: ("beta_ocean_arora", "PgC/ppm", "ocean beta, Arora et al. (2020)"),
        16: ("gamma_ocean_arora", "PgC/K", "ocean gamma, Arora et al. (2020)"),
    }
    # Sanity-check the layout hasn't shifted
    hdr = df.iloc[h].astype(str).str.upper()
    for c, (name, _, _) in cols.items():
        key = "ALPHA" if "alpha" in name else name.split("_")[0].upper()
        assert key in hdr.iloc[c], f"column {c} header '{hdr.iloc[c]}' != {name}"
    # The extratropics are derived as global - tropics, so make sure the
    # global and 30S-30N columns are where we expect them
    for c in (5, 6):
        assert "GLOBAL" in hdr.iloc[c], f"column {c} header '{hdr.iloc[c]}' is not global"
    for c in (7, 8):
        assert "30S-30N" in hdr.iloc[c], f"column {c} header '{hdr.iloc[c]}' is not 30S-30N"

    data_vars = {
        name: ("model", _to_float(body.iloc[:, c]).values,
               {"units": units, "long_name": long_name})
        for c, (name, units, long_name) in cols.items()
    }

    # Extratropics (poleward of 30 degrees) = global - tropics
    for var, units, extra in [
        ("beta", "PgC/ppm", ""),
        ("gamma", "PgC/K", " (global T)"),
    ]:
        glob = data_vars[f"{var}_land"][1]
        trop = data_vars[f"{var}_tropics"][1]
        data_vars[f"{var}_extratropics"] = (
            "model",
            glob - trop,
            {"units": units,
             "long_name": f"land {var}, outside 30S-30N{extra}",
             "derived": f"{var}_land - {var}_tropics"},
        )
    # "Currently using?" flags: 1 => True, blank or free text => False
    for c, name in [(1, "use_land"), (2, "use_ocean")]:
        data_vars[name] = ("model", (_to_float(body.iloc[:, c]) == 1).values,
                           {"long_name": f"currently used ({name.split('_')[1]})"})

    ds = xr.Dataset(data_vars, coords={"model": models})

    # Free-text procedure/notes below the table
    text = df.iloc[blank.idxmax():, 0].dropna().astype(str).str.strip() if blank.any() else []
    ds.attrs["beta_gamma_notes"] = "\n".join(text)
    return ds


def _parse_process_inclusion(df):
    """0/1 process flags -> DataArray `lookup_table` with dims (process, model)."""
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
            f"process_inclusion: {models[r]}/{processes[c]} = {flags[r, c]}, expected 0 or 1"
        )

    lookup = xr.DataArray(
        flags.T,
        dims=("process", "model"),
        coords={"process": processes, "model": models},
        attrs={"long_name": "process included in ESM (1) or not (0)",
               "sheet_tab": "process_inclusion"},
    )
    return xr.Dataset({"lookup_table": lookup})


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


def _parse_ocean_predictors(df):
    header = df.iloc[0]
    body = df.iloc[1:].dropna(subset=[0])
    names = body.iloc[:, 0].astype(str).str.strip()

    cols = {
        1: ("so_sss", "PSU", "Southern Ocean sea surface salinity, 2005-2014"),
        2: ("amoc", "Sv", "AMOC strength, 2004-2023"),
        3: ("cuc", "mmol m-3 ppm-1", "CUC, 1997-2007"),
        4: ("mld_vol_3000m", "1e12 m3", "MLD volume below 3000 m"),
    }
    is_obs = names.str.lower().str.startswith("obs")
    is_mmm = names.str.lower().str.startswith("multi-model")
    mod = body[~is_obs & ~is_mmm]
    obs_val = body[names.str.lower() == "obs-based estimate"]
    obs_unc = body[names.str.lower() == "obs uncertainty"]

    ds = xr.Dataset(coords={"model": names[~is_obs & ~is_mmm].values})
    for c, (name, units, long_name) in cols.items():
        attrs = {"units": units, "long_name": long_name,
                 "sheet_header": str(header.iloc[c])}
        ds[name] = ("model", _to_float(mod.iloc[:, c]).values, attrs)
        if len(obs_val):
            ds[f"{name}_obs"] = ((), float(_to_float(obs_val.iloc[:, c]).iloc[0]), attrs)
        if len(obs_unc):
            ds[f"{name}_obs_unc"] = ((), float(_to_float(obs_unc.iloc[:, c]).iloc[0]), attrs)
    return ds


# Runs read from the Non-WIEMIP factorial tab:
#   sheet run name -> (factorial_model, lookup-table process, deltas required?)
# The sheet's eta/delta columns are already "process on vs off" for each
# (the UKESM1-1 _nodgvm/_no_Nlim runs switch a process off, _fire switches it
# on; ACCESS-ESM_CN vs ACCESS-ESM_C switches nitrogen on). ACCESS-ESM_CN has
# only a global eta in the sheet, so its deltas are NaN and it is used only
# in the beta_land branch. The nitrogen runs are labelled with their CMIP
# names (UKESM1-1_no_Nlim -> UKESM1-0-LL, ACCESS-ESM_CN -> ACCESS-ESM1-5), so
# they inform that ESM's own nitrogen strength; the UKESM1-1 veg and fire runs
# stay "UKESM1-1" (an independent land model). Run names are matched
# case-insensitively.
NONWIEMIP_FACTORIALS = {
    "UKESM1-1_nodgvm": ("UKESM1-1", "veg", True),
    "UKESM1-1_no_Nlim": ("UKESM1-0-LL", "nitrogen", True),
    "UKESM1-1_fire": ("UKESM1-1", "fire", True),
    "ACCESS-ESM_CN": ("ACCESS-ESM1-5", "nitrogen", False),
}


def _parse_nonwiemip_factorial(df):
    """Selected process factorials from the Non-WIEMIP factorial tab, as
    pseudo-WIEMIP factorial experiments.

    Only the runs in NONWIEMIP_FACTORIALS are read (UKESM1-1 _nodgvm (veg),
    _no_Nlim (nitrogen), _fire (fire); ACCESS-ESM_CN (nitrogen)), and only
    their "Global eta", "Tropical delta" and "Extratropical delta" columns.
    ACCESS-ESM_CN has no deltas in the sheet, so they are NaN (the gamma_land
    branch skips it). The result has the same layout as
    wiemip.read_wiemip_sheet.read_wiemip_factorials(), on a `factorial`
    dimension, so it goes straight into the model builders' `factorials=`
    (add_factorial_information, which fits the scatter sigma_bl itself):

        eta                       beta_on / beta_off
        log_beta_ratio            log(eta)
        gamma_diff_tropics        gamma_on - gamma_off, 30S-30N (PgC/K)
        gamma_diff_extratropics   gamma_on - gamma_off, outside 30S-30N
        gamma_diff                tropics + extratropics
        factorial_model           "UKESM1-1" for veg/fire (not a CMIP `model`
                                  name, so those process strengths are
                                  integrated out as for an independent land
                                  model); "UKESM1-0-LL" / "ACCESS-ESM1-5" for
                                  the nitrogen runs (CMIP models, so they
                                  constrain that ESM's own nitrogen strength)
        factorial_process         veg / nitrogen / fire
        factorial_sheet_name      the run name in the sheet
    """
    h = _header_row(df, label="MODEL")
    header = df.iloc[h].astype(str).str.strip().str.lower()
    body = df.iloc[h + 1:].dropna(subset=[0])
    runs = body.iloc[:, 0].astype(str).str.strip()

    def _col(name):
        hits = np.flatnonzero(header.values == name)
        if len(hits) == 0:
            raise ValueError(f"Non-WIEMIP factorial: no column '{name}'")
        return int(hits[0])

    cols = {"eta": _col("global eta"),
            "gamma_diff_tropics": _col("tropical delta"),
            "gamma_diff_extratropics": _col("extratropical delta")}

    # Pick the rows by run name, case-insensitive
    runs_lc = runs.str.lower()
    names, wmodels, procs, vals = [], [], [], {k: [] for k in cols}
    for run, (wmodel, proc, need_delta) in NONWIEMIP_FACTORIALS.items():
        hit = runs_lc == run.lower()
        if hit.sum() != 1:
            raise ValueError(f"Non-WIEMIP factorial: expected one {run} row, "
                             f"found {int(hit.sum())}")
        row = {k: float(_to_float(body.loc[hit].iloc[:, c]).iloc[0]) for k, c in cols.items()}
        required = list(cols) if need_delta else ["eta"]
        missing = [k for k in required if np.isnan(row[k])]
        if missing:
            raise ValueError(f"Non-WIEMIP factorial: {run} is missing {', '.join(missing)}")
        if row["eta"] <= 0:
            raise ValueError(f"Non-WIEMIP factorial: {run} eta must be > 0")
        names.append(runs[hit].iloc[0])
        wmodels.append(wmodel)
        procs.append(proc)
        for k in cols:
            vals[k].append(row[k])
    vals = {k: np.array(v) for k, v in vals.items()}

    trop, extra = vals["gamma_diff_tropics"], vals["gamma_diff_extratropics"]

    def attrs(units, long_name, region):
        return {"units": units, "long_name": long_name, "region": region,
                "sheet_tab": "Non-WIEMIP factorial"}

    return xr.Dataset(
        {
            "eta": ("factorial", vals["eta"], attrs("1", "beta_on / beta_off", "global")),
            "log_beta_ratio": ("factorial", np.log(vals["eta"]),
                               attrs("1", "log(beta_on / beta_off): estimate of log eta_p,w", "global")),
            "gamma_diff_tropics": ("factorial", trop,
                                   attrs("PgC/K", "gamma_on - gamma_off (global T)", "30S-30N")),
            "gamma_diff_extratropics": ("factorial", extra,
                                        attrs("PgC/K", "gamma_on - gamma_off (global T)",
                                              "outside 30S-30N")),
            "gamma_diff": ("factorial", trop + extra,
                           {**attrs("PgC/K", "gamma_on - gamma_off (global T)", "global"),
                            "derived": "gamma_diff_tropics + gamma_diff_extratropics"}),
        },
        coords={
            "factorial": [f"{m}/{p}" for m, p in zip(wmodels, procs)],
            "factorial_model": ("factorial", np.array(wmodels, dtype=object)),
            "factorial_process": ("factorial", np.array(procs, dtype=object)),
            "factorial_sheet_name": ("factorial", np.array(names, dtype=object)),
        },
    )


def read_cmip_sheet(source=EXPORT_URL):
    """Return an xarray.Dataset with the tabs merged on `model`.

    From the Non-WIEMIP factorial tab only the UKESM1-1 etas and deltas
    and the ACCESS-ESM_CN (nitrogen) global eta are read, as pseudo-WIEMIP factorials on a `factorial` dimension (eta,
    log_beta_ratio, gamma_diff_tropics, gamma_diff_extratropics, gamma_diff;
    coords factorial_model, factorial_process): pass the Dataset as
    `factorials=` to build_beta_land_model / build_gamma_land_model.

    `source` can be the export URL (default) or a local .xlsx path.
    """
    sheets = pd.read_excel(source, sheet_name=None, header=None)
    parts = [
        _parse_beta_gamma(sheets["beta_gamma"]),
        _parse_process_inclusion(sheets["process_inclusion"]),
        _parse_gamma_iav(sheets["gamma_land_iav"]),
        _parse_nonwiemip_factorial(sheets["Non-WIEMIP factorial"]),
    ]
    # Ocean emergent-constraint predictors are optional (not in the trimmed
    # local copy data/CMIP_data.xlsx)
    if "ocean predictors" in sheets:
        parts.append(_parse_ocean_predictors(sheets["ocean predictors"]))
    # Outer join on model: models missing from a tab get NaN
    ds = xr.merge(parts, join="outer", combine_attrs="drop_conflicts")
    for flag in ("use_land", "use_ocean"):
        ds[flag] = ds[flag].fillna(False).astype(bool)
    ds["gamma_land_iav_comment"] = ds["gamma_land_iav_comment"].fillna("")
    ds.attrs["source"] = f"https://docs.google.com/spreadsheets/d/{SHEET_ID}"
    return ds


# Same name as in TCRE_ASSESSMENT, so code written there runs unchanged
read_betagamma_sheet = read_cmip_sheet

from .read_wiemip_sheet import read_priors_sheet  # noqa: E402  (shared priors parser)

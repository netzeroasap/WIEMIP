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

plus one tab on its own ``factorial_run`` dimension:
  - Non-WIEMIP factorial : land beta/gamma at 2x and 4xCO2 from process
                           ensembles (ACCESS-ESM C/CN/CNP, UKESM1-1 on/off
                           runs, ...); source in coord ``factorial_source``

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


def _parse_nonwiemip_factorial(df):
    """Process-ensemble (non-WIE-MIP) factorial runs, on their own
    `factorial_run` dimension (they are model configurations, not CMIP ESMs,
    so they are kept off the `model` dimension)."""
    h = _header_row(df, label="MODEL")
    header = df.iloc[h].astype(str).str.strip().str.lower()
    body = df.iloc[h + 1:].dropna(subset=[0])
    runs = body.iloc[:, 0].astype(str).str.strip().values

    # sheet header -> (variable name, units, long_name)
    cols = {
        "beta_l_4xco2":  ("beta_land_4xCO2",  "PgC/ppm", "land beta at 4xCO2"),
        "gamma_l_4xco2": ("gamma_land_4xCO2", "PgC/K",   "land gamma at 4xCO2"),
        "beta_l_2xco2":  ("beta_land_2xCO2",  "PgC/ppm", "land beta at 2xCO2"),
        "gamma_l_2xco2": ("gamma_land_2xCO2", "PgC/K",   "land gamma at 2xCO2"),
    }
    missing = [k for k in ("source", *cols) if k not in header.values]
    if missing:
        raise ValueError(f"Non-WIEMIP factorial: missing columns {missing}")
    col = {name: int(np.flatnonzero(header.values == name)[0]) for name in ("source", *cols)}

    ds = xr.Dataset(
        {
            var: ("factorial_run", _to_float(body.iloc[:, col[key]]).values,
                  {"units": units, "long_name": long_name,
                   "sheet_tab": "Non-WIEMIP factorial"})
            for key, (var, units, long_name) in cols.items()
        },
        coords={
            "factorial_run": runs,
            "factorial_source": ("factorial_run",
                                 body.iloc[:, col["source"]].fillna("").astype(str).str.strip().values),
        },
    )
    return ds


def read_cmip_sheet(source=EXPORT_URL):
    """Return an xarray.Dataset with the tabs merged on `model`.

    The Non-WIEMIP factorial runs are on a separate `factorial_run`
    dimension (variables beta_land_2xCO2, gamma_land_2xCO2, beta_land_4xCO2,
    gamma_land_4xCO2; coordinate factorial_source).

    `source` can be the export URL (default) or a local .xlsx path.
    """
    sheets = pd.read_excel(source, sheet_name=None, header=None)
    parts = [
        _parse_beta_gamma(sheets["beta_gamma"]),
        _parse_process_inclusion(sheets["process_inclusion"]),
        _parse_gamma_iav(sheets["gamma_land_iav"]),
        _parse_ocean_predictors(sheets["ocean predictors"]),
        _parse_nonwiemip_factorial(sheets["Non-WIEMIP factorial"]),
    ]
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

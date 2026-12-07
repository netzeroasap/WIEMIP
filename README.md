# wiemip

Bayesian hierarchical models that constrain the land carbon-cycle feedbacks
(the carbon-concentration feedback **β** and the carbon-climate feedback **γ**)
by accounting for *the processes each model includes* and/or using
factorial experiments.
.

Three kinds of evidence :

1. **The ensemble.** Each model's β or γ, together with its process flags.
2. **Factorial experiments (WIEMIP).** On/off runs that switch one process in
   one land model, giving that model's own process effect directly.
3. **An emergent constraint (CMIP).** The relationship between tropical γ and
   the interannual variability (IAV) of the CO₂ growth rate (Cox et al. 2013).

> **Status:** research code under active development, accompanying
> *[paper in preparation]*. Interfaces may change.

---

## Install

```bash
pip install git+https://github.com/netzeroasap/WIEMIP.git
```

For development, so that edits take effect without reinstalling:

```bash
git clone https://github.com/netzeroasap/WIEMIP.git
cd WIEMIP
pip install -e .
```

Requires Python ≥ 3.11 and PyMC ≥ 5.20. PyMC runs much faster with a C
compiler available, so a conda environment is recommended:

```bash
conda create -n wiemip -c conda-forge python=3.12 pymc
conda activate wiemip
pip install git+https://github.com/netzeroasap/WIEMIP.git
```

---

## Quick start

### CMIP6, with the emergent constraint

```python
import pymc as pm
from wiemip import models
from wiemip.read_cmip_sheet import read_cmip_sheet, read_priors_sheet

ds = read_cmip_sheet()            # downloads the shared Google Sheet
priors = read_priors_sheet()

gamma_model = models.build_gamma_land_model(
    ds.gamma_tropics, ds.gamma_extratropics, ds.lookup_table,
    priors.gamma_land,
    iav=ds,                       # emergent constraint on tropical gamma
)
with gamma_model:
    trace = pm.sample(target_accept=0.95)

trace.posterior.gamma_land        # real-world gamma (PgC/K)
```

### WIEMIP, with factorial experiments

```python
from wiemip.read_wiemip_sheet import read_wiemip_sheet, read_priors_sheet

ds = read_wiemip_sheet()
priors = read_priors_sheet()

beta_model = models.build_beta_land_model(
    ds.beta_land, ds.lookup_table, priors.beta_land,
    factorials=ds,                # on/off experiments
    factorial_exact=True,         # on - off = the model's own process effect
    factorial_covariate="log_cveg_ratio",
    factorial_covariate_processes=["nitrogen", "fire"],
)
with beta_model:
    trace = pm.sample(target_accept=0.95)
```

Every reader also accepts a local file, e.g. `read_wiemip_sheet("snapshot.xlsx")`.
For a published result, use a frozen snapshot rather than the live sheet.

---


## Data

All inputs are read from one Google Sheet
([link](https://docs.google.com/spreadsheets/d/1LZzbDUE23DCf-s3WLQidOnRoz1OkKCxO)),
exported as `.xlsx`:

| Tab | Reader | Contents |
|---|---|---|
| `beta_gamma` | `read_cmip_sheet` | CMIP6 β and γ (global and regional) |
| `process_inclusion` | `read_cmip_sheet` | which processes each ESM includes |
| `gamma_land_iav` | `read_cmip_sheet` | IAV sensitivity per ESM, and the observed value |
| `WIEMIP baseline` | `read_wiemip_sheet` | WIEMIP all-process β (global) and γ (tropics, extratropics) |
| `WIEMIP process inclusion` | `read_wiemip_sheet` | which processes each land model includes (`?` = unknown) |
| `WIEMIP factorials` | `read_wiemip_sheet` | on/off experiments: η, regional Δγ, vegetation carbon on/off |
| `PRIORS` | `read_priors_sheet` | prior for every parameter |

Models with missing values or unknown process flags are dropped from a fit,
and the model builders list them in a `DroppedModelsWarning`.

---

## Package contents

| Module | Contents |
|---|---|
| `wiemip.models` | `build_beta_land_model`, `build_gamma_land_model`, `add_factorial_information`, `add_emergent_constraint` |
| `wiemip.builders` | the general hierarchical process model they are built on |
| `wiemip.read_wiemip_sheet` | `read_wiemip_sheet`, `read_wiemip_factorials`, `read_gamma_iav`, `read_priors_sheet` |
| `wiemip.read_cmip_sheet` | `read_cmip_sheet` (also available as `read_betagamma_sheet`) |
| `wiemip.plotting` | figure helpers (below) |


### Notebooks

* `notebooks/CMIP.ipynb`: the CMIP6 analysis, including the emergent constraint.
* `notebooks/WIEMIP.ipynb`: the WIEMIP analysis, including the factorial experiments.

---

## Citation

*TODO: paper reference and data DOI.*

## License

*TODO

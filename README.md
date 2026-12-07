# wiemip

Bayesian hierarchical models that constrain the land carbon-cycle feedbacks
(the carbon-concentration feedback **β** and the carbon-climate feedback **γ**)
by accounting for *which processes each model includes*.

Ensembles of Earth system models (CMIP6) and land models (WIEMIP) differ in
whether they represent nitrogen limitation, fire, dynamic vegetation and
permafrost. Most models leave out at least one of these processes, so the
ensemble mean is not an estimate of the real world. `wiemip` treats each
model's feedback as a real-world baseline, modified by the processes the
model includes, plus a structural error that is partly shared across models.
It then infers the real-world feedback, which includes every process.

Three kinds of evidence can be combined:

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

## The model

### Ensemble

For model *m*, with process flags *L*<sub>*pm*</sub> ∈ {0, 1}:

**β (multiplicative, global):**

```
log β_m = log B + u_common + u_m + Σ_p L_pm (log η_p + d_common^p + d_m^p)
real-world β = B · Π_p η_p
```

**γ (additive, separately for the tropics and the extratropics):**

```
γ_m,r = G_r + u_common + u_m + Σ_p L_pm (δ_p,r + e_common^p + e_m^p)
real-world γ_r = G_r + Σ_p δ_p,r ,     γ = γ_tropics + γ_extratropics
```

* η<sub>*p*</sub> (β) and δ<sub>*p*</sub> (γ) are the real-world effects of
  process *p*.
* *u* is the error in the baseline. Its scale is τ.
* *d* and *e* are the errors in each process. Their scale is ω<sub>*p*</sub>.
* Every error is split into a part **shared by all models** (variance
  fraction ρ) and a part **specific to each model** (fraction 1 − ρ). The
  shared part can't be averaged away, so ρ sets a floor on how far the
  uncertainty can shrink.
* Processes can be switched off in one region. For example, permafrost is
  fixed at 0 in the tropics.

### Factorial experiments

Switching process *p* on and off in land model *w* gives:

```
β:  r_w^p  = log(β_on / β_off)  = log η_w^p  [+ κ · covariate_w^p] + ε
γ:  Δ_w,r^p = γ_on − γ_off       = δ_w,r^p   [+ κ_r · covariate_w^p] + ε
```

Here log η<sub>*w*</sub><sup>*p*</sup> = log η<sub>*p*</sub> + *d*<sub>common</sub><sup>*p*</sup> + *d*<sub>*w*</sub><sup>*p*</sup>
is the process strength *in model w*, and likewise for δ. The experiment
therefore constrains that model's own process effect, and through it the
real-world η or δ. Experiments from land models not in the ensemble fit
still count, as independent draws.

* `factorial_exact=True` sets ε = 0: the on − off difference *is* the model's
  process effect. This is recommended, and it samples cleanly.
* `factorial_exact=False` gives ε ~ N(0, σ_bl²). Keep σ_bl away from 0, by
  fixing it (e.g. `factorial_priors={"sigma_bl": 0.1}`) or giving it a prior
  bounded away from 0. With a HalfNormal prior that allows σ_bl → 0, the
  sampler gets stuck in a funnel and produces many divergences.
* The optional covariate (e.g. the log ratio of vegetation carbon on/off,
  `log_cveg_ratio`) allows for a shift in the baseline state between the on
  and off runs. `factorial_covariate_processes` restricts it to specific
  processes. The other processes get no κ term, and are kept even though
  their covariate is missing.

### Emergent constraint

With `iav=ds`, the models' tropical γ and their simulated IAV sensitivity are
modelled with a regression. The observed IAV then constrains real-world
tropical γ. How far the real world can sit off the model regression line is
controlled by `iav_rho`:

* `"shared"` (default) reuses the ρ of the tropical ensemble.
* `0` puts the real world exactly on the line, as in Cox et al. (2013).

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

### Figures

```python
from wiemip.plotting import (beta_prior_posterior, gamma_prior_posterior,
                             delta_forest, eta_forest, lookup_matrix)
```

* `beta_prior_posterior`, `gamma_prior_posterior`: prior and posterior
  densities, with the intervals and the ensemble members underneath. Several
  can share one figure via `fig=`/`subplot_spec=`.
* `eta_forest`, `delta_forest`: the process effects (η for β; δ for γ, by
  region), each against its prior.
* `lookup_matrix`: which models include which processes.

### Notebooks

* `notebooks/CMIP.ipynb`: the CMIP6 analysis, including the emergent constraint.
* `notebooks/WIEMIP.ipynb`: the WIEMIP analysis, including the factorial experiments.

---

## Citation

*TODO: paper reference and data DOI.*

## License

*TODO: choose a license (e.g. MIT or BSD-3-Clause) and add a `LICENSE` file.*

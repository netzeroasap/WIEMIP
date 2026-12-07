# wiemip

Bayesian hierarchical models constraining the land carbon-concentration (β)
and carbon-climate (γ) feedbacks using which processes each model includes,
CMIP6 Earth system models, WIEMIP on/off land-model experiments, and an
optional emergent constraint on tropical γ.

## Install

```bash
pip install git+https://github.com/netzeroasap/WIEMIP.git
```

For development, clone the repo and run `pip install -e .`.

## Use

```python
from wiemip import models
from wiemip.read_wiemip_sheet import read_wiemip_sheet, read_priors_sheet

ds = read_wiemip_sheet()          # or read_wiemip_sheet("snapshot.xlsx")
priors = read_priors_sheet()
model = models.build_gamma_land_model(ds.gamma_tropics, ds.gamma_extratropics,
                                      ds.lookup_table, priors.gamma_land,
                                      factorials=ds, factorial_exact=True)
```

See `notebooks/` for the CMIP and WIEMIP analyses.

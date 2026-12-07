"""Bayesian process-based constraints on land carbon feedbacks (beta, gamma)
from CMIP ESMs and WIEMIP land-model experiments.

Modules
-------
wiemip.models             build_beta_land_model, build_gamma_land_model,
                          add_factorial_information, add_emergent_constraint
wiemip.builders           the underlying hierarchical process model
wiemip.read_wiemip_sheet  read_wiemip_sheet, read_priors_sheet (WIEMIP data)
wiemip.read_cmip_sheet    read_cmip_sheet / read_betagamma_sheet (CMIP data)
wiemip.plotting           figure helpers
"""
__version__ = "0.1.0"

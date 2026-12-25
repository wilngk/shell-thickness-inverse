"""Thickness identification of a shallow shell from its deflection (linear Marguerre theory, JAX).

Modules: grid (finite differences), marguerre (the shell model), inverse (loss and optimizers),
experiments (the runs of the slides), plotting (figures).
"""
import jax

jax.config.update("jax_enable_x64", True)   # the inverse problem is ill-conditioned: double precision

__version__ = "0.1.0"

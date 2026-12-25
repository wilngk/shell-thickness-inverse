"""Checks of the discrete Marguerre model and of the gradient used by the optimizers."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from thickness_inverse.experiments import build_case
from thickness_inverse.marguerre import model_checks


@pytest.fixture(scope="module")
def case():
    return build_case()          # the case of the slides


def test_six_rigid_modes_cost_no_energy(case):
    sh, b = case.shell, 1e-3
    X, Y, Z = sh.grid.X, sh.grid.Y, sh.Z
    one, zero = jnp.ones_like(X), jnp.zeros_like(X)
    K = sh.stiffness(jnp.full_like(X, case.t0))
    bend = jnp.stack([zero, zero, b * X ** 2]).ravel()
    scale = float(bend @ K @ bend / (bend @ bend))       # energy of a bending mode per unit norm
    modes = [(one, zero, zero), (zero, one, zero), (zero, zero, one),     # translations
             (-b * Z, zero, b * X), (zero, -b * Z, b * Y),               # rotations about y and x
             (-b * Y, b * X, zero)]                                       # in-plane rotation
    for u, v, w in modes:
        d = jnp.stack([u, v, w]).ravel()
        assert abs(float(d @ K @ d)) / float(d @ d) < 1e-10 * scale


def test_stiffness_symmetric_and_supports_remove_rigid_modes(case):
    sh = case.shell
    K = sh.stiffness(case.t_true)
    assert float(jnp.abs(K - K.T).max() / jnp.abs(K).max()) < 1e-15
    Kff = np.asarray(K)[np.ix_(sh.free, sh.free)]
    assert np.linalg.eigvalsh(Kff).min() > 0          # positive definite once pinned


def test_load_and_deflection(case):
    sh = case.shell
    assert abs(float(-sh.f.sum()) - sh.q) < 1e-15        # tributary areas sum to the unit plan
    c = model_checks(sh, case.t0)
    assert round(c["max_deflection"], 4) == 0.0042      # value reported in the slides
    assert abs(c["rigid_mode_energy"]) < 1e-10 * c["bending_mode_energy"]
    assert float(jnp.abs(sh.solve(case.t_true)[2][sh.pinned]).max()) == 0.0


def test_loss_is_zero_at_the_true_thickness(case):
    assert float(case.loss(case.s_true, case.w_true)) < 1e-12     # round-off of t0 * (t / t0)


def test_gradient_matches_finite_differences(case):
    s = case.s0 + 0.1 * jax.random.normal(jax.random.PRNGKey(1), case.s0.shape)
    g = jax.grad(case.loss)(s, case.w_true)
    eps = 1e-6
    for i in (40, 144, 200):                             # a few nodes, interior and near the edge
        e = jnp.zeros_like(s).at[i].set(eps)
        fd = (case.loss(s + e, case.w_true) - case.loss(s - e, case.w_true)) / (2 * eps)
        assert abs(float(fd - g[i])) < 1e-6 * float(jnp.abs(g).max())

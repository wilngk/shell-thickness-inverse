"""The package computes what the original notebook computed.

`notebook` below is the code of the notebook cells (grid, strains, operators, supports, load,
stiffness, solver, target, loss), copied with only the plots removed. Stiffness, deflection,
loss and gradient must agree to round-off.
"""
import jax
import jax.numpy as jnp
import numpy as np
from jax import grad, jit

from thickness_inverse.experiments import build_case


def notebook():
    n = 17
    h = 1.0 / (n - 1)
    nu = 0.2
    E = 1.0
    q = 1e-5
    t0 = 0.02
    rise = 0.1
    xg = jnp.linspace(0.0, 1.0, n)
    X, Y = jnp.meshgrid(xg, xg, indexing='ij')
    Z = rise * 0.5 * (jnp.sin(jnp.pi * X) + jnp.sin(jnp.pi * Y))

    def dx(a):
        return ((a[1:, :-1] + a[1:, 1:]) - (a[:-1, :-1] + a[:-1, 1:])) / (2 * h)

    def dy(a):
        return ((a[:-1, 1:] + a[1:, 1:]) - (a[:-1, :-1] + a[1:, :-1])) / (2 * h)

    zx, zy = dx(Z), dy(Z)

    def strains(dofs):
        u, v, w = dofs.reshape(3, n, n)
        exx = dx(u) + zx * dx(w)
        eyy = dy(v) + zy * dy(w)
        gxy = dy(u) + dx(v) + zx * dy(w) + zy * dx(w)
        wxx = (w[2:, 1:-1] - 2 * w[1:-1, 1:-1] + w[:-2, 1:-1]) / h**2
        wyy = (w[1:-1, 2:] - 2 * w[1:-1, 1:-1] + w[1:-1, :-2]) / h**2
        wxy = (w[2:, 2:] - w[2:, :-2] - w[:-2, 2:] + w[:-2, :-2]) / (4 * h**2)
        return [a.ravel() for a in (exx, eyy, gxy, wxx, wyy, wxy)]

    J = jax.jacfwd(lambda d: jnp.concatenate(strains(d)))(jnp.zeros(3 * n * n))
    sizes = [(n - 1)**2] * 3 + [(n - 2)**2] * 3
    Bxx, Byy, Bg, Cxx, Cyy, Cxy = jnp.split(J, np.cumsum(sizes)[:-1], axis=0)
    pin = np.zeros((n, n), bool)
    for i in (slice(0, 3), slice(n - 3, n)):
        for j in (slice(0, 3), slice(n - 3, n)):
            pin[i, j] = True
    fixed = np.tile(pin.ravel(), 3)
    free = np.where(~fixed)[0]
    area = np.full((n, n), h * h)
    area[[0, -1], :] *= 0.5
    area[:, [0, -1]] *= 0.5
    f_full = jnp.zeros(3 * n * n).at[2 * n * n:].set(-q * area.ravel())

    def stiffness(t):
        tc = 0.25 * (t[:-1, :-1] + t[1:, :-1] + t[:-1, 1:] + t[1:, 1:])
        c = (E * tc / (1 - nu**2)).ravel()[:, None]
        D = (E * t**3 / (12 * (1 - nu**2)))[1:-1, 1:-1].ravel()[:, None]
        Km = Bxx.T @ (c * Bxx) + nu * (Bxx.T @ (c * Byy) + Byy.T @ (c * Bxx)) + Byy.T @ (c * Byy) \
             + (1 - nu) / 2 * Bg.T @ (c * Bg)
        Kb = Cxx.T @ (D * Cxx) + Cyy.T @ (D * Cyy) + nu * (Cxx.T @ (D * Cyy) + Cyy.T @ (D * Cxx)) \
             + 2 * (1 - nu) * Cxy.T @ (D * Cxy)
        return h**2 * (Km + Kb)

    @jit
    def solve_shell(t):
        K = stiffness(t)
        d = jnp.zeros(3 * n * n).at[free].set(jnp.linalg.solve(K[jnp.ix_(free, free)], f_full[free]))
        return d.reshape(3, n, n)

    ttarget = t0 * (1.0 + 0.6 * jnp.exp(-((X - 0.65)**2 + (Y - 0.4)**2) / 0.02))
    wtarget = solve_shell(ttarget)[2]

    @jit
    def compute_loss(s):
        w = solve_shell(t0 * s.reshape(n, n))[2]
        return jnp.linalg.norm(w - wtarget) / jnp.linalg.norm(wtarget)

    return dict(stiffness=stiffness, ttarget=ttarget, wtarget=wtarget, loss=compute_loss,
                grad=jit(grad(compute_loss)))


def test_package_matches_notebook():
    ref = notebook()
    case = build_case()
    assert jnp.array_equal(case.t_true, ref["ttarget"])
    assert jnp.array_equal(case.shell.stiffness(case.t_true), ref["stiffness"](ref["ttarget"]))
    assert jnp.array_equal(case.w_true, ref["wtarget"])
    s_rand = case.s0 + 0.1 * jax.random.normal(jax.random.PRNGKey(3), case.s0.shape)
    for s in (case.s0, s_rand):
        assert abs(float(case.loss(s, case.w_true) - ref["loss"](s))) < 1e-15
        g, g_ref = jax.grad(case.loss)(s, case.w_true), ref["grad"](s)
        assert float(jnp.abs(g - g_ref).max()) < 1e-12 * float(jnp.abs(g_ref).max())
    # initial loss printed by the notebook
    assert f"{float(case.loss(case.s0, case.w_true)):.6e}" == "3.412499e-02"

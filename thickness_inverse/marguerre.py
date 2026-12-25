"""Linear Marguerre shallow shell, discretised by finite differences.

Unknowns at each node: in-plane displacements u, v and vertical displacement w.
Membrane strains are coupled to the shape z(x, y); bending is the plate bending of w:
    exx = u_x + z_x w_x,   eyy = v_y + z_y w_y,   gxy = u_y + v_x + z_x w_y + z_y w_x,
    kxx = w_xx,   kyy = w_yy,   kxy = w_xy.
Potential energy, with membrane stiffness E t / (1 - nu^2) and bending stiffness
D = E t^3 / (12 (1 - nu^2)):
    Pi(d; t) = U_m + U_b - int p w dA   ->   K(t) d = f.
The strains are linear in d, so their Jacobian B (the strain operator) is obtained once by
automatic differentiation, and K(t) = B^T C(t) B.
"""
import jax
import jax.numpy as jnp
import numpy as np

from .grid import Grid


def shell_shape(X, Y, rise):
    """Shape z(x, y) of the shell: a smooth dome of height `rise` (rise / span)."""
    return rise * 0.5 * (jnp.sin(jnp.pi * X) + jnp.sin(jnp.pi * Y))


class MarguerreShell:
    """Shell on an n x n grid, pinned (u = v = w = 0) on support x support node patches at the
    four corners, free edges, uniform downward load q per unit plan area."""

    def __init__(self, n=17, E=1.0, nu=0.2, q=1e-5, rise=0.1, support=3):
        self.n, self.E, self.nu, self.q = n, E, nu, q
        self.grid = g = Grid(n)
        self.Z = shell_shape(g.X, g.Y, rise)
        self.zx, self.zy = g.dx(self.Z), g.dy(self.Z)

        # strain operator, split into membrane (cells) and bending (interior nodes) rows
        J = jax.jacfwd(lambda d: jnp.concatenate(self.strains(d)))(jnp.zeros(3 * n * n))
        sizes = [(n - 1) ** 2] * 3 + [(n - 2) ** 2] * 3
        self.Bxx, self.Byy, self.Bg, self.Cxx, self.Cyy, self.Cxy = \
            jnp.split(J, np.cumsum(sizes)[:-1], axis=0)

        pin = np.zeros((n, n), bool)
        for i in (slice(0, support), slice(n - support, n)):
            for j in (slice(0, support), slice(n - support, n)):
                pin[i, j] = True
        self.pinned = pin
        self.free = np.where(~np.tile(pin.ravel(), 3))[0]

        area = np.full((n, n), g.h * g.h)          # tributary areas
        area[[0, -1], :] *= 0.5
        area[:, [0, -1]] *= 0.5
        self.f = jnp.zeros(3 * n * n).at[2 * n * n:].set(-q * area.ravel())

        self.solve = jax.jit(self._solve)

    def strains(self, dofs):
        """Membrane strains (exx, eyy, gxy) at the cells, curvatures (wxx, wyy, wxy) at the
        interior nodes, each flattened."""
        g, n = self.grid, self.n
        u, v, w = dofs.reshape(3, n, n)
        exx = g.dx(u) + self.zx * g.dx(w)
        eyy = g.dy(v) + self.zy * g.dy(w)
        gxy = g.dy(u) + g.dx(v) + self.zx * g.dy(w) + self.zy * g.dx(w)
        return [a.ravel() for a in (exx, eyy, gxy, g.dxx(w), g.dyy(w), g.dxy(w))]

    def membrane_stiffness(self, t):
        """E t / (1 - nu^2), proportional to t."""
        return self.E * t / (1 - self.nu ** 2)

    def bending_stiffness(self, t):
        """D = E t^3 / (12 (1 - nu^2)), proportional to t^3."""
        return self.E * t ** 3 / (12 * (1 - self.nu ** 2))

    def stiffness(self, t):
        """Global stiffness K(t), (3 n^2, 3 n^2), for a nodal thickness field t (n, n).
        Midpoint quadrature: the membrane energy uses t averaged on the cells."""
        nu = self.nu
        c = self.membrane_stiffness(self.grid.to_cells(t)).ravel()[:, None]
        D = self.bending_stiffness(t)[1:-1, 1:-1].ravel()[:, None]
        Bxx, Byy, Bg, Cxx, Cyy, Cxy = self.Bxx, self.Byy, self.Bg, self.Cxx, self.Cyy, self.Cxy
        Km = Bxx.T @ (c * Bxx) + nu * (Bxx.T @ (c * Byy) + Byy.T @ (c * Bxx)) + Byy.T @ (c * Byy) \
            + (1 - nu) / 2 * Bg.T @ (c * Bg)
        Kb = Cxx.T @ (D * Cxx) + Cyy.T @ (D * Cyy) + nu * (Cxx.T @ (D * Cyy) + Cyy.T @ (D * Cxx)) \
            + 2 * (1 - nu) * Cxy.T @ (D * Cxy)
        return self.grid.h ** 2 * (Km + Kb)

    def _solve(self, t):
        """Minimise the potential energy: solve K d = f on the free dofs. Returns (u, v, w)."""
        K = self.stiffness(t)
        free = self.free
        d = jnp.zeros(3 * self.n ** 2).at[free].set(jnp.linalg.solve(K[jnp.ix_(free, free)], self.f[free]))
        return d.reshape(3, self.n, self.n)


def model_checks(shell, t0, b=1e-3):
    """Checks of the discrete model for a uniform thickness t0:
    a rigid rotation (w = b x, u = -b z) must cost no energy (compared with a bending mode
    w = b x^2), K must be symmetric, and the deflection under the load is reported."""
    g, n = shell.grid, shell.n
    t = jnp.full((n, n), t0)
    K = shell.stiffness(t)
    zero = jnp.zeros((n, n))
    rigid = jnp.stack([-b * shell.Z, zero, b * g.X]).ravel()
    bend = jnp.stack([zero, zero, b * g.X ** 2]).ravel()
    w = shell.solve(t)[2]
    return dict(rigid_mode_energy=float(rigid @ K @ rigid), bending_mode_energy=float(bend @ K @ bend),
                symmetry_error=float(jnp.abs(K - K.T).max() / jnp.abs(K).max()),
                max_deflection=float(jnp.abs(w).max()))

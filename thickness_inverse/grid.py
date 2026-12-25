"""Uniform n x n grid on the unit square (the shell plan) and its finite differences.

Nodal fields are (n, n) arrays, x along axis 0 and y along axis 1. First derivatives are
taken at the (n-1) x (n-1) cell centres (average of the two edge differences); second
derivatives at the (n-2) x (n-2) interior nodes (central differences).
"""
import jax.numpy as jnp


class Grid:
    def __init__(self, n):
        self.n = n
        self.h = 1.0 / (n - 1)
        self.x = jnp.linspace(0.0, 1.0, n)
        self.X, self.Y = jnp.meshgrid(self.x, self.x, indexing="ij")

    def dx(self, a):
        """d/dx at the cell centres, (n-1, n-1)."""
        return ((a[1:, :-1] + a[1:, 1:]) - (a[:-1, :-1] + a[:-1, 1:])) / (2 * self.h)

    def dy(self, a):
        """d/dy at the cell centres, (n-1, n-1)."""
        return ((a[:-1, 1:] + a[1:, 1:]) - (a[:-1, :-1] + a[1:, :-1])) / (2 * self.h)

    def dxx(self, a):
        """d2/dx2 at the interior nodes, (n-2, n-2)."""
        return (a[2:, 1:-1] - 2 * a[1:-1, 1:-1] + a[:-2, 1:-1]) / self.h ** 2

    def dyy(self, a):
        return (a[1:-1, 2:] - 2 * a[1:-1, 1:-1] + a[1:-1, :-2]) / self.h ** 2

    def dxy(self, a):
        return (a[2:, 2:] - a[2:, :-2] - a[:-2, 2:] + a[:-2, :-2]) / (4 * self.h ** 2)

    def to_cells(self, a):
        """Nodal field -> cell-centre average, (n-1, n-1)."""
        return 0.25 * (a[:-1, :-1] + a[1:, :-1] + a[:-1, 1:] + a[1:, 1:])

    def cell_centres(self):
        xc = 0.5 * (self.x[:-1] + self.x[1:])
        return jnp.meshgrid(xc, xc, indexing="ij")

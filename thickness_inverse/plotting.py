"""Figures of the README (same plots as the original notebook, plus the Adam history)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_fig(fig, fig_dir, name):
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_dir / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def _maps(axes, X, Y, fields, unit_label=None):
    vmin, vmax = float(fields[0][1].min()), float(fields[0][1].max())   # scale of the target
    for a, (title, f) in zip(axes, fields):
        pc = a.pcolormesh(X, Y, f, vmin=vmin, vmax=vmax, shading="auto")
        plt.colorbar(pc, ax=a, label=unit_label)
        a.set(title=title, xlabel="x", ylabel="y", aspect="equal")


def thickness_fields(grid, fields):
    """fields: list of (title, t / t0 (n, n)), the target first."""
    fig, axes = plt.subplots(1, len(fields), figsize=(5 * len(fields), 4))
    _maps(axes, grid.X, grid.Y, fields)
    fig.tight_layout()
    return fig


def stiffness_fields(shell, fields):
    """fields: list of (title, t (n, n)), the target first. Top: membrane stiffness E t / (1 - nu^2)
    on the cells; bottom: bending stiffness D on the nodes."""
    g = shell.grid
    Xc, Yc = g.cell_centres()
    fig, axes = plt.subplots(2, len(fields), figsize=(5 * len(fields), 8))
    _maps(axes[0], Xc, Yc, [(f"Membrane stiffness, {k}", shell.membrane_stiffness(g.to_cells(t)))
                            for k, t in fields])
    _maps(axes[1], g.X, g.Y, [(f"Bending stiffness, {k}", shell.bending_stiffness(t)) for k, t in fields])
    fig.tight_layout()
    return fig


def deflection_profile(x, profiles, y_label):
    """profiles: list of (label, w along the line, style)."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, w, style in profiles:
        ax.plot(x, w, style, lw=2, label=label)
    ax.set(xlabel="x", ylabel=f"deflection w along {y_label}")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def adam_history(hist):
    """Loss and thickness error during Adam: the fit keeps improving, the thickness does not."""
    fig, ax = plt.subplots(figsize=(6, 4))
    it = np.arange(len(hist["loss"]))
    ax.semilogy(it, hist["loss"], label="loss ||w - w_meas|| / ||w_meas||")
    ax.semilogy(it, hist["t_error"], label="error on t")
    ax.set(xlabel="Adam step")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    return fig


def noise_curve(levels, errors, uniform_error=None):
    fig, ax = plt.subplots(figsize=(6, 4))
    pos = range(len(levels))
    ax.plot(pos, errors, "o-", label="L-BFGS-B")
    if uniform_error is not None:
        ax.axhline(uniform_error, ls="--", c="gray", label="uniform initial guess")
    ax.set_xticks(list(pos), [f"{e:.0e}" if e else "0" for e in levels])
    ax.set(xlabel="relative noise on w", ylabel="relative L2 error on t")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig

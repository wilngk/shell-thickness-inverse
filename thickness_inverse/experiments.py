"""The experiments of the slides, as functions that write their results to out_dir.

build_case       the shell, the true thickness and its deflection (the noise-free measurement)
run_inverse      identification from the noise-free deflection, with Adam and L-BFGS-B,
                 both from a uniform thickness -> inverse_results.json + figures
run_noise_study  L-BFGS-B on the deflection plus noise, for several noise levels
                 -> noise_study.json + figure
Both merge their results into their JSON file, so one optimizer or one noise level can be
rerun alone.
"""
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from .inverse import add_noise, make_loss, relative_error, run_adam, run_lbfgsb, target_thickness
from .marguerre import MarguerreShell, model_checks
from .plotting import adam_history, deflection_profile, noise_curve, save_fig, stiffness_fields, thickness_fields

NAMES = dict(adam="ADAM", lbfgsb="L-BFGS-B")


@dataclass
class Case:
    shell: MarguerreShell
    t0: float
    t_true: jnp.ndarray       # (n, n) thickness to identify
    w_true: jnp.ndarray       # (n, n) its deflection: the noise-free measurement
    loss: callable            # loss(s, w_meas), s = t / t0 flattened
    settings: dict = field(default_factory=dict)

    @property
    def s_true(self):
        return (self.t_true / self.t0).ravel()

    @property
    def s0(self):
        """Initial guess: uniform thickness t0."""
        return jnp.ones(self.shell.n ** 2)


def build_case(n=17, E=1.0, nu=0.2, q=1e-5, rise=0.1, support=3, t0=0.02,
               amplitude=0.6, centre=(0.65, 0.4), width=0.02):
    """Defaults: the case of the slides (non-dimensional, span 1). The true thickness is
    t0 (1 + amplitude exp(-|x - centre|^2 / width))."""
    settings = dict(n=n, E=E, nu=nu, q=q, rise=rise, support=support, t0=t0,
                    amplitude=amplitude, centre=list(centre), width=width)
    shell = MarguerreShell(n=n, E=E, nu=nu, q=q, rise=rise, support=support)
    t_true = target_thickness(shell.grid, t0, amplitude, centre, width)
    return Case(shell, t0, t_true, shell.solve(t_true)[2], make_loss(shell, t0), settings)


def _load(path):
    return json.load(open(path)) if Path(path).exists() else {}


def run_inverse(case, out_dir="results", methods=("adam", "lbfgsb"), adam_steps=500, adam_lr=2e-2,
                lbfgs_maxiter=300, lbfgs_tol=1e-10, lbfgs_maxls=20, bounds=(0.5, 2.5), figures=True):
    """Returns the results dict. The figures are made once both optimizers have results."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "inverse_results.json"
    res = _load(path)
    res["checks"] = model_checks(case.shell, case.t0)
    res["start"] = dict(loss=float(case.loss(case.s0, case.w_true)),
                        t_error=float(relative_error(case.s0, case.s_true)))

    for m in methods:
        t = time.time()
        print(f"{NAMES[m]}: running ({adam_steps if m == 'adam' else lbfgs_maxiter} "
              f"{'steps' if m == 'adam' else 'iterations, no progress shown until the end'})...", flush=True)
        if m == "adam":
            s, hist = run_adam(case.loss, case.s0, case.w_true, adam_steps, adam_lr, case.s_true)
            extra = dict(history=hist)
        else:
            s, it = run_lbfgsb(case.loss, case.s0, case.w_true, bounds, lbfgs_maxiter, lbfgs_tol, lbfgs_maxls)
            extra = dict(iterations=it)
        res[m] = dict(loss=float(case.loss(s, case.w_true)), t_error=float(relative_error(s, case.s_true)),
                      s=np.asarray(s).tolist(), seconds=time.time() - t, **extra)

    for k in ("start", "adam", "lbfgsb"):
        if k in res:
            print(f"{NAMES.get(k, 'start'):9s} loss {res[k]['loss']:.6e} | error on t {res[k]['t_error']:.4f}")
    res["settings"] = dict(case=case.settings, adam_steps=adam_steps, adam_lr=adam_lr,
                           lbfgs_maxiter=lbfgs_maxiter, lbfgs_tol=lbfgs_tol, lbfgs_maxls=lbfgs_maxls,
                           bounds=list(bounds))
    with open(path, "w") as f:
        json.dump(res, f, indent=1)

    if figures and "adam" in res and "lbfgsb" in res:
        n, t0, g = case.shell.n, case.t0, case.shell.grid
        s_hat = {NAMES[m]: jnp.array(res[m]["s"]).reshape(n, n) for m in NAMES}
        fig_dir = out / "figures"
        save_fig(thickness_fields(g, [("Target t / t0", case.t_true / t0)] + list(s_hat.items())),
                 fig_dir, "thickness_fields")
        save_fig(stiffness_fields(case.shell, [("Target", case.t_true)] +
                                  [(k, t0 * v) for k, v in s_hat.items()]), fig_dir, "stiffness_fields")
        j = int(jnp.argmin(jnp.abs(g.x - 0.4)))                  # grid line nearest to y = 0.4
        profiles = [("Initial", case.shell.solve(t0 * case.s0.reshape(n, n))[2][:, j], "b-.")] + \
                   [(k, case.shell.solve(t0 * v)[2][:, j], st) for (k, v), st in zip(s_hat.items(), ("r--", "g:"))] + \
                   [("Target (measured)", case.w_true[:, j], "c-")]
        save_fig(deflection_profile(g.x, profiles, f"y = {float(g.x[j]):.3f}"), fig_dir, "deflection_profile")
        save_fig(adam_history(res["adam"]["history"]), fig_dir, "adam_history")
        print("figures in", fig_dir)
    return res


def run_noise_study(case, out_dir="results", levels=(0.0, 1e-3, 1e-2, 5e-2), seed=0,
                    lbfgs_maxiter=300, lbfgs_tol=1e-10, lbfgs_maxls=20, bounds=(0.5, 2.5)):
    """Noise of norm level x ||w||, the same random field for every level. Returns the results dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "noise_study.json"
    res = _load(path)
    runs = res.setdefault("runs", {})

    for level in levels:
        t = time.time()
        print(f"noise {level:.0e}: running L-BFGS-B ({lbfgs_maxiter} iterations)...", flush=True)
        w_meas = add_noise(case.w_true, level, seed)
        s, it = run_lbfgsb(case.loss, case.s0, w_meas, bounds, lbfgs_maxiter, lbfgs_tol, lbfgs_maxls)
        r = dict(level=float(level), loss=float(case.loss(s, w_meas)),
                 t_error=float(relative_error(s, case.s_true)), iterations=it, seconds=time.time() - t)
        runs[f"{level:g}"] = r
        print(f"noise {level:.0e} | error on t {r['t_error']:.4f} | loss {r['loss']:.2e}")

    res["uniform_guess_t_error"] = float(relative_error(case.s0, case.s_true))
    res["settings"] = dict(case=case.settings, seed=seed, lbfgs_maxiter=lbfgs_maxiter, lbfgs_tol=lbfgs_tol,
                           lbfgs_maxls=lbfgs_maxls, bounds=list(bounds))
    with open(path, "w") as f:
        json.dump(res, f, indent=1)

    rows = sorted(runs.values(), key=lambda r: r["level"])
    save_fig(noise_curve([r["level"] for r in rows], [r["t_error"] for r in rows], res["uniform_guess_t_error"]),
             out / "figures", "noise_study")
    return res

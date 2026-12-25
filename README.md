# Thickness identification of a shallow shell from its deflection

Given the deflection of a shallow shell under a uniform load, measured at every node, find its
thickness field t(x, y). The forward model is a linear Marguerre shallow shell discretised by
finite differences in JAX. The thickness is found by differentiating through the linear solve
and minimising the misfit of the deflection, with Adam and with L-BFGS-B.

With exact data, the thickness is recovered within about 3 %. With 1 % noise on the deflection
the error rises to about 22 %, worse than the uniform initial guess: the problem is
ill-conditioned. Slides: [`docs/slides.pdf`](docs/slides.pdf).

## Problem

**Given**: a shallow shell of shape z(x, y) on four corner supports, free edges, uniform load p.
The deflection w(x, y) is measured at every node.

**Model** (linear Marguerre shallow shell), with displacements d = (u, v, w):

$$\varepsilon_{xx} = u_x + z_x w_x, \qquad \varepsilon_{yy} = v_y + z_y w_y, \qquad
\gamma_{xy} = u_y + v_x + z_x w_y + z_y w_x$$

$$U_m = \frac12 \int \frac{E\,t}{1-\nu^2}\left(\varepsilon_{xx}^2 + \varepsilon_{yy}^2
+ 2\nu\,\varepsilon_{xx}\varepsilon_{yy} + \frac{1-\nu}{2}\gamma_{xy}^2\right) dA$$

$$U_b = \frac12 \int D\left(w_{xx}^2 + w_{yy}^2 + 2\nu\, w_{xx} w_{yy} + 2(1-\nu)\, w_{xy}^2\right) dA,
\qquad D = \frac{E\,t^3}{12(1-\nu^2)}$$

$$\Pi(\mathbf d; t) = U_m + U_b - \int p\, w \, dA \quad\Longrightarrow\quad K(t)\,\mathbf d = \mathbf f$$

**Unknown**: the stiffness of the shell in stretching, E t / (1 - ν²), and in bending, D. Both
are set by the thickness, so the single unknown is t(x, y).

**Goal**:

$$\min_t \; \frac{\lVert w(t) - w_{\text{meas}} \rVert}{\lVert w_{\text{meas}} \rVert}$$

## Approach

1. Write the energy Π(d; t) in finite differences on a 17 x 17 grid: membrane strains at the
   cell centres, curvatures at the interior nodes.
2. Automatic differentiation gives the strain operator B = ∂(strains)/∂d, once; K(t) is
   assembled from B and t.
3. Solve K(t) d = f with the four corners pinned.
4. Loss: ‖w(t) - w_meas‖ / ‖w_meas‖.
5. JAX differentiates through the solve. Adam (500 steps) and L-BFGS-B (300 iterations, bounds
   0.5 to 2.5 on t / t0) update t, starting from a uniform thickness.

**Case** (non-dimensional, span L = 1, E = 1): ν = 0.2, rise / span = 1/10, t0 = 0.02
(t / L = 1/50), load q = 10⁻⁵, supports = 3 x 3 node patches pinned at the corners. The true
thickness is t0 plus a 60 % Gaussian thickening centred at (0.65, 0.4). The 289 unknowns are
s = t / t0 at the nodes. All settings are at the top of [`main.py`](main.py).

**Checks** for a uniform thickness: the energy of a rigid rotation is -1.3 x 10⁻²³ (a bending
mode: 5.3 x 10⁻¹⁰), the symmetry error of K is 3 x 10⁻¹⁷, and the maximum deflection is 0.0042.

## Results

| | Loss | Error on t |
|---|---|---|
| Start (uniform t0) | 3.4 x 10⁻² | 9.7 % |
| Adam, 500 steps | 1.3 x 10⁻³ | 2.6 % |
| L-BFGS-B, 300 iterations | 1.0 x 10⁻⁴ | 2.9 % |

<p align="center"><img src="results/figures/stiffness_fields.png" width="100%"></p>

*Membrane stiffness E t / (1 - ν²) (top) and bending stiffness D (bottom): target, Adam,
L-BFGS-B.*

L-BFGS-B fits the data 8 to 21 times better than Adam (over Adam's last 100 steps), but the
thickness error does not improve (2.6 % to 2.9 %). A better fit of the data does not give a better thickness, which is a sign of
ill-conditioning. The Adam history shows the same thing: the loss stops decreasing after about
50 steps and oscillates between 0.8 and 2.1 x 10⁻³ (step size 2 x 10⁻²), while the error on t
keeps decreasing slowly. The slides give the ratio at the last step, 12.

<p align="center"><img src="results/figures/adam_history.png" width="55%"></p>

### Sensitivity to noise

L-BFGS-B on w + noise, with noise of norm ε ‖w‖:

| Noise on w, ε | Loss | Error on t | Error on t in the slides |
|---|---|---|---|
| 0 | 1.0 x 10⁻⁴ | 2.9 % | 2.9 % |
| 10⁻³ | 6.6 x 10⁻⁴ | 4.2 % | 4.4 % |
| 10⁻² | 6.6 x 10⁻³ | 23 % | 22 % |
| 5 x 10⁻² | 3.5 x 10⁻² | 47 % | 47 % |

<p align="center"><img src="results/figures/noise_study.png" width="55%"></p>

The noise is amplified about 20 times (1 % to 22-23 %), so the recovery is not stable. At 1 %
noise and above it is worse than the uniform guess (9.7 %). With noise, the final misfit is
below the noise level (0.66 % for 1 % noise): the optimizer fits part of the noise, which is
what drives the thickness error up. Stopping when the misfit reaches the noise level
(discrepancy principle) or adding a regularisation term are the standard remedies; neither is
used here.

**Reproducibility.** The numbers above come from this repository (`results/*.json`, CPU). The
slides were produced on a Colab GPU. L-BFGS-B stops at its 300-iteration limit in every run and
Adam's loss oscillates, so the final values depend on round-off. The two machines agree to the
precision of the first table; in the noise study the errors on t differ by up to about one
percentage point (last column) and the losses by up to 3 %.

## How to run

**1. Get the code and the libraries.** Download the repository (green **Code** button, then
**Download ZIP**, or `git clone`), open a terminal in its folder and run:
```bash
python -m pip install -r requirements.txt
```

**2. Check the installation** (about 15 s):
```bash
python -m pytest
```
`7 passed` means everything works. No data is needed: the shell and its deflection are generated
by the code.

**3. Run the experiments.** The settings at the top of [`main.py`](main.py) are the case of the
slides; three switches choose the steps:

| Setting | Step | Writes | Time on one CPU core |
|---|---|---|---|
| `CHECKS` | 1. checks of the discrete model | printed | a few seconds |
| `INVERSE` | 2. Adam and L-BFGS-B without noise | `results/inverse_results.json`, figures | about 3 min |
| `NOISE` | 3. L-BFGS-B for each noise level | `results/noise_study.json`, figure | about 1 min per level |

```bash
python main.py
```

Each step merges its results into its JSON file, so one optimizer (`METHODS = ("lbfgsb",)`) or
one noise level (`NOISE_LEVELS = (1e-2,)`) can be rerun alone. The functions can also be
called directly, for example from a notebook:
```python
from thickness_inverse.experiments import build_case, run_inverse
run_inverse(build_case(), "results")
```

**4. Rerun everything and compare with the slides** (several minutes):
```bash
python -m pytest -m slow
```
## Repository layout

| File | Content | Step |
|---|---|---|
| `main.py` | settings of the slides and the three steps; the only file to run | all |
| `thickness_inverse/grid.py` | `Grid`: finite differences on the n x n grid | all |
| `thickness_inverse/marguerre.py` | `MarguerreShell`: strains, strain operator by autodiff, K(t), solver; `model_checks` | 1, 2, 3 |
| `thickness_inverse/inverse.py` | `target_thickness`, `make_loss`, `run_adam`, `run_lbfgsb`, `add_noise` | 2, 3 |
| `thickness_inverse/experiments.py` | `build_case`, `run_inverse`, `run_noise_study`: the runs, written to `results/` | 2, 3 |
| `thickness_inverse/plotting.py` | the figures | 2, 3 |
| `tests/` | checks of the model, of the gradient, and of the results against the notebook | |
| `notebooks/marguerre_inverse.ipynb` | the executed notebook of the slides, unchanged | record |
| `results/` | results and figures of this repository | record |
| `docs/slides.pdf` | the slides | |

Every file starts with a short comment on what it contains.
## Verification

- `tests/test_matches_notebook.py`: the package gives the same stiffness matrix, deflection,
  loss and gradient as the cells of the archived notebook.
- `tests/test_model.py`: the six rigid-body modes (three translations, three rotations) cost
  no energy; K is symmetric, and positive definite once the corners are pinned; the load
  sums to q; the gradient through the solve matches central finite differences.
- `tests/test_results.py`: the committed results agree with the values printed by the
  notebook, within the round-off variation described above; `-m slow` reruns them first.

## Limitations

- **Synthetic data.** The deflection is generated with the same model and grid as the
  inversion, so there is no model error, and it is known at all 289 nodes. Real measurements
  would add both model error and sparse sensors.
- **One noise realisation.** Every noise level uses the same random field, scaled; the
  errors are not averaged over realisations.
- **No convergence.** Neither optimizer reaches a converged minimum within its budget.
- **Scope.** One target shape, a coarse 17 x 17 grid, E and ν known, no regularisation.

## References

1. Marguerre K. Zur Theorie der gekrümmten Platte großer Formänderung. *Proc. 5th Int. Congress
   of Applied Mechanics*, Cambridge MA (1938) 93-101.
2. Byrd R. H., Lu P., Nocedal J., Zhu C. A limited memory algorithm for bound constrained
   optimization. *SIAM J. Sci. Comput.* 16 (1995) 1190-1208.
3. Kingma D. P., Ba J. Adam: a method for stochastic optimization. *ICLR* (2015).
4. Bradbury J. et al. JAX: composable transformations of Python+NumPy programs (2018),
   https://github.com/jax-ml/jax.
"""Runs the experiments of the slides. Edit the settings below, then run:  python main.py

Step 1  checks     rigid-mode energy, symmetry of K, maximum deflection (a few seconds)
Step 2  inverse    thickness from the noise-free deflection, Adam and L-BFGS-B
                   -> results/inverse_results.json + figures (about 3 min on one CPU core)
Step 3  noise      L-BFGS-B on the deflection plus noise, for each noise level
                   -> results/noise_study.json + figure (about 1 min per level)
"""
from thickness_inverse.experiments import build_case, run_inverse, run_noise_study
from thickness_inverse.marguerre import model_checks

# ---------------- settings: the case of the slides (non-dimensional, span 1) ----------------
N = 17                      # n x n grid nodes
E, NU = 1.0, 0.2
Q = 1e-5                    # uniform downward load per unit plan area
RISE = 0.1                  # rise / span
SUPPORT = 3                 # pinned patches of 3 x 3 nodes at the four corners
T0 = 0.02                   # reference thickness (t / span = 1/50), also the initial guess
AMPLITUDE, CENTRE, WIDTH = 0.6, (0.65, 0.4), 0.02   # true thickness t0 (1 + 0.6 exp(-r^2 / 0.02))

METHODS = ("adam", "lbfgsb")
ADAM_STEPS, ADAM_LR = 500, 2e-2
LBFGS_MAXITER, LBFGS_TOL, LBFGS_MAXLS = 300, 1e-10, 20
BOUNDS = (0.5, 2.5)         # on t / t0
NOISE_LEVELS = (0.0, 1e-3, 1e-2, 5e-2)              # ||noise|| / ||w||
NOISE_SEED = 0

RESULTS = "results"
CHECKS = True               # step 1
INVERSE = True              # step 2
NOISE = True                # step 3

print("building the shell model (a few seconds)...", flush=True)
case = build_case(n=N, E=E, nu=NU, q=Q, rise=RISE, support=SUPPORT, t0=T0,
                  amplitude=AMPLITUDE, centre=CENTRE, width=WIDTH)

# ---------------- step 1: checks of the discrete model ----------------
if CHECKS:
    for k, v in model_checks(case.shell, T0).items():
        print(f"{k:20s} {v:.2e}")

# ---------------- step 2: noise-free identification ----------------
if INVERSE:
    run_inverse(case, RESULTS, METHODS, ADAM_STEPS, ADAM_LR, LBFGS_MAXITER, LBFGS_TOL, LBFGS_MAXLS, BOUNDS)

# ---------------- step 3: sensitivity to noise ----------------
if NOISE:
    run_noise_study(case, RESULTS, NOISE_LEVELS, NOISE_SEED, LBFGS_MAXITER, LBFGS_TOL, LBFGS_MAXLS, BOUNDS)

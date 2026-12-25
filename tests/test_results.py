"""The results agree with the original notebook, the source of the slides (Colab, GPU).

L-BFGS-B stops at its 300-iteration limit and Adam's loss oscillates, so the final values
depend on round-off and differ slightly between machines; the tolerances below allow for it.
The fast test checks the committed results; `python -m pytest -m slow` reruns both experiments
(several minutes on a CPU).
"""
import json
from pathlib import Path

import pytest

from thickness_inverse.experiments import build_case, run_inverse, run_noise_study

ROOT = Path(__file__).resolve().parents[1]

# (loss, error on t) printed by the original notebook
NOTEBOOK = dict(start=(3.412499e-2, 0.0965), adam=(1.257005e-3, 0.0256), lbfgsb=(1.021190e-4, 0.0285))
NOTEBOOK_NOISE = {0.0: (9.84e-5, 0.0285), 1e-3: (6.59e-4, 0.0439), 1e-2: (6.68e-3, 0.2217),
                  5e-2: (3.53e-2, 0.4654)}


def check_against_notebook(inverse, noise):
    for k, (loss, err) in NOTEBOOK.items():
        assert abs(inverse[k]["loss"] / loss - 1) < (0.6 if k == "adam" else 0.1), k   # Adam's loss oscillates
        assert abs(inverse[k]["t_error"] - err) < 0.003, k
    runs = {r["level"]: r for r in noise["runs"].values()}
    for level, (loss, err) in NOTEBOOK_NOISE.items():
        assert abs(runs[level]["loss"] / loss - 1) < 0.1, level
        assert abs(runs[level]["t_error"] - err) < 0.015, level


def test_committed_results_match_notebook():
    check_against_notebook(json.load(open(ROOT / "results" / "inverse_results.json")),
                           json.load(open(ROOT / "results" / "noise_study.json")))


@pytest.mark.slow
def test_rerun_matches_notebook(tmp_path):
    case = build_case()
    inverse = run_inverse(case, tmp_path, figures=False)
    noise = run_noise_study(case, tmp_path)
    check_against_notebook(inverse, noise)

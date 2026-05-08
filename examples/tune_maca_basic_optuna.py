"""Tune MACA-Basic psi coefficients with Optuna (TPE).

This script performs outer-loop hyperparameter search on maca_basic_psi while
keeping maca_basic_psi_mode=fixed. Each trial launches examples/train.py and
uses the last eval average episode reward from progress.txt as the objective.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence, Tuple


def _build_trial_command(
    python_exe: str,
    algo: str,
    env: str,
    trial_exp_name: str,
    psi: Sequence[float],
    extra_train_args: Sequence[str],
) -> List[str]:
    psi_str = f"[{psi[0]:.8f},{psi[1]:.8f},{psi[2]:.8f}]"
    cmd = [
        python_exe,
        "examples/train.py",
        "--algo",
        algo,
        "--env",
        env,
        "--exp_name",
        trial_exp_name,
        "--maca_basic_psi_mode",
        "fixed",
        "--maca_basic_psi",
        psi_str,
        "--use_wandb",
        "False",
        "--use_eval",
        "True",
    ]
    cmd.extend(extra_train_args)
    return cmd


def _find_latest_progress_file(results_dir: Path, algo: str, exp_name: str) -> Path:
    candidates = []
    for run_dir in results_dir.rglob(f"{algo}/{exp_name}/seed-*"):
        progress = run_dir / "progress.txt"
        if progress.exists():
            candidates.append(progress)
    if not candidates:
        raise FileNotFoundError(
            f"Could not find progress.txt for algo={algo}, exp_name={exp_name} under {results_dir}"
        )
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _read_last_eval_reward(progress_file: Path) -> float:
    lines = []
    with open(progress_file, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                lines.append(s)
    if not lines:
        raise ValueError(
            f"No evaluation lines in {progress_file}. Ensure --use_eval True and eval runs at least once."
        )
    last = lines[-1]
    parts = last.split(",")
    if len(parts) < 2:
        raise ValueError(f"Unexpected progress format in {progress_file}: {last}")
    return float(parts[1])


def _sample_simplex3(trial) -> Tuple[float, float, float]:
    # Positive raw values -> normalize to simplex.
    x0 = trial.suggest_float("psi_ind_raw", 1e-3, 1.0, log=True)
    x1 = trial.suggest_float("psi_jnt_raw", 1e-3, 1.0, log=True)
    x2 = trial.suggest_float("psi_cor_raw", 1e-3, 1.0, log=True)
    s = x0 + x1 + x2
    return (x0 / s, x1 / s, x2 / s)


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--env", type=str, default="pettingzoo_mpe")
    parser.add_argument("--algo", type=str, default="maca_basic")
    parser.add_argument("--exp_name", type=str, default="optuna_maca_basic")
    parser.add_argument("--n_trials", type=int, default=20)
    parser.add_argument("--sampler_seed", type=int, default=1)
    parser.add_argument("--study_name", type=str, default="maca_basic_psi_tpe")
    parser.add_argument("--storage", type=str, default="")
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--timeout_sec", type=int, default=0)
    parser.add_argument("--save_best_json", type=str, default="")
    parser.add_argument(
        "--capture_trial_output",
        action="store_true",
        default=False,
        help="Capture each trial's train.py stdout/stderr instead of streaming it.",
    )
    args, extra_train_args = parser.parse_known_args()

    repo_root = Path(__file__).resolve().parents[1]
    results_dir = (repo_root / args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    try:
        import optuna
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Optuna is not installed. Install it first, e.g. `pip install optuna`."
        ) from exc

    def objective(trial) -> float:
        psi = _sample_simplex3(trial)
        trial_exp_name = f"{args.exp_name}_trial{trial.number:04d}"
        cmd = _build_trial_command(
            python_exe=sys.executable,
            algo=args.algo,
            env=args.env,
            trial_exp_name=trial_exp_name,
            psi=psi,
            extra_train_args=extra_train_args,
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo_root)

        print(
            f"[trial {trial.number}] psi=[{psi[0]:.4f}, {psi[1]:.4f}, {psi[2]:.4f}]"
        )
        print(f"[trial {trial.number}] running: {' '.join(cmd)}")
        if args.capture_trial_output:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        else:
            proc = subprocess.run(
                cmd,
                cwd=str(repo_root),
                env=env,
                check=False,
            )
        if proc.returncode != 0:
            if args.capture_trial_output:
                print(proc.stdout)
            raise RuntimeError(
                f"Training failed for trial {trial.number} (exit={proc.returncode})."
            )

        progress_file = _find_latest_progress_file(results_dir, args.algo, trial_exp_name)
        value = _read_last_eval_reward(progress_file)
        trial.set_user_attr("psi", [float(psi[0]), float(psi[1]), float(psi[2])])
        trial.set_user_attr("progress_file", str(progress_file))
        print(f"[trial {trial.number}] eval_avg_reward={value:.6f}")
        return value

    sampler = optuna.samplers.TPESampler(seed=args.sampler_seed)
    study = optuna.create_study(
        study_name=args.study_name,
        direction="maximize",
        sampler=sampler,
        storage=args.storage if args.storage else None,
        load_if_exists=True,
    )
    study.optimize(
        objective,
        n_trials=args.n_trials,
        timeout=args.timeout_sec if args.timeout_sec > 0 else None,
    )

    best = study.best_trial
    best_psi = best.user_attrs.get("psi", None)
    print("\n=== Optuna Result ===")
    print(f"best_value={best.value}")
    print(f"best_trial={best.number}")
    print(f"best_psi={best_psi}")

    if args.save_best_json:
        out = {
            "best_value": best.value,
            "best_trial": best.number,
            "best_psi": best_psi,
            "best_params_raw": best.params,
            "study_name": args.study_name,
        }
        out_path = (repo_root / args.save_best_json).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()

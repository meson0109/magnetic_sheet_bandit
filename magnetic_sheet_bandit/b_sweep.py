from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .bandit import save_best_design
from .config import load_config
from .evaluator import MagneticSheetEvaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-simulate one best design under multiple magnetic field strengths.")
    parser.add_argument("--config", required=True, help="Config used by the design.")
    parser.add_argument("--best-design", required=True, help="Path to best_design.json containing params.")
    parser.add_argument("--backend", choices=["mock", "voxelyze"], default="voxelyze")
    parser.add_argument("--b-values", nargs="+", type=float, default=[0.03, 0.06, 0.09])
    parser.add_argument("--results-dir", required=True, help="Output directory for the B sweep.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_config = load_config(args.config)
    best_json = json.loads(Path(args.best_design).read_text(encoding="utf-8"))
    params = np.asarray(best_json["params"], dtype=float)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary_path = results_dir / "b_sweep_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "Bz",
                "reward",
                "shape_error",
                "slope_mismatch",
                "curvature_mismatch",
                "z_sim_min",
                "z_sim_max",
                "z_sim_span",
                "z_target_min",
                "z_target_max",
                "z_target_span",
                "output_dir",
            ]
        )

        for b_value in args.b_values:
            config = replace(base_config, magnetics=replace(base_config.magnetics, B=(0.0, 0.0, float(b_value))))
            b_label = f"B_{b_value:.3f}".replace(".", "p")
            b_dir = results_dir / b_label
            b_dir.mkdir(parents=True, exist_ok=True)
            evaluator = MagneticSheetEvaluator(config, backend=args.backend, workdir=b_dir / "work")
            eval_params = params
            if config.optimization.optimize_B_magnitude:
                if params.size == len(config.optimization.bounds) - 1:
                    eval_params = np.concatenate([params, [float(b_value)]])
                elif params.size == len(config.optimization.bounds):
                    eval_params = params.copy()
                    eval_params[-1] = float(b_value)
            result = evaluator.evaluate(eval_params)
            save_best_design(b_dir, result)

            z_sim = np.asarray(result["edge_z"], dtype=float)
            z_target = np.asarray(result["target_z"], dtype=float)
            writer.writerow(
                [
                    b_value,
                    result["reward"],
                    result["shape_error"],
                    result.get("slope_mismatch", 0.0),
                    result.get("curvature_mismatch", 0.0),
                    float(np.min(z_sim)),
                    float(np.max(z_sim)),
                    float(np.max(z_sim) - np.min(z_sim)),
                    float(np.min(z_target)),
                    float(np.max(z_target)),
                    float(np.max(z_target) - np.min(z_target)),
                    str(b_dir),
                ]
            )
            print(
                f"[b_sweep] Bz={b_value:.3f} "
                f"shape_error={result['shape_error']:.6f} "
                f"z_span={float(np.max(z_sim) - np.min(z_sim)):.6g} "
                f"saved={b_dir}",
                flush=True,
            )

    print(f"Done. Summary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

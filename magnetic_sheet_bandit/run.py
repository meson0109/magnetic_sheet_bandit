from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import sys

from .bandit import local_segment_bandit_search, multi_objective_local_bandit_search, random_search, ucb_bandit_search
from .beam_inverse import generate_beam_inverse_warm_starts
from .config import default_config_path, load_config
from .evaluator import MagneticSheetEvaluator
from .geometry import build_sheet_geometry, voxel_positions, write_initial_positions_csv
from .hybrid_mcts_bo import mcts_bo_search
from .magnetization import decode_design, write_magnetization_csv
from .mechanism_chain import mechanism_chain_search
from .voxelyze_runner import explain_voxelyze_status


def next_run_dir(results_root: Path, method: str) -> Path:
    results_root.mkdir(parents=True, exist_ok=True)
    prefix = f"{method}_run_"
    existing = []
    for path in results_root.rglob(f"{prefix}*"):
        if path.is_dir() and path.name.startswith(prefix):
            try:
                existing.append(int(path.name.removeprefix(prefix)))
            except ValueError:
                pass
    next_idx = max(existing, default=0) + 1
    return results_root / f"{prefix}{next_idx:03d}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bandit-based magnetic sheet inverse design.")
    parser.add_argument("--config", default=str(default_config_path()), help="Path to JSON experiment config.")
    parser.add_argument("--backend", choices=["mock", "voxelyze"], default="mock", help="Simulation backend.")
    parser.add_argument(
        "--method",
        choices=["random", "ucb", "local", "multi_local", "mcts_bo", "mechanism_chain"],
        default="random",
        help="Optimization method.",
    )
    parser.add_argument("--iterations", type=int, default=20, help="Number of evaluations.")
    parser.add_argument("--init-samples", type=int, default=10, help="Initial random samples for UCB.")
    parser.add_argument("--candidate-count", type=int, default=2000, help="Candidate pool size for UCB.")
    parser.add_argument("--oracle-batch-size", type=int, default=1, help="True simulator evaluations per MCTS/BO leaf.")
    parser.add_argument("--parallel-workers", type=int, default=1, help="Parallel true simulator workers for MCTS/BO.")
    parser.add_argument("--archive-size", type=int, default=24, help="Maximum elite archive size for MCTS/BO.")
    parser.add_argument("--retrain-interval", type=int, default=8, help="Surrogate retraining interval for MCTS/BO.")
    parser.add_argument(
        "--warm-start-design",
        action="append",
        default=[],
        help="Path to a best_design.json used to seed the MCTS/BO archive. Can be repeated.",
    )
    parser.add_argument(
        "--physics-warm-start",
        action="store_true",
        help="Seed MCTS/BO with target-beam inverse magnetization/hinge candidates.",
    )
    parser.add_argument(
        "--physics-warm-start-variants",
        type=int,
        default=4,
        help="Number of target-beam inverse warm-start variants to evaluate.",
    )
    parser.add_argument("--seed", type=int, default=11, help="Random seed.")
    parser.add_argument("--results-dir", default=None, help="Output directory.")
    parser.add_argument("--write-step-files", action="store_true", help="Write step-1/step-4 debug CSV files.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    project_root = Path(__file__).resolve().parents[1]
    results_dir = Path(args.results_dir) if args.results_dir else next_run_dir(project_root / "results", args.method)
    results_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(args, config, results_dir)

    print(explain_voxelyze_status(), flush=True)
    print(
        f"Running method={args.method}, backend={args.backend}, "
        f"iterations={args.iterations}, seed={args.seed}",
        flush=True,
    )

    occupancy = build_sheet_geometry(config.nx, config.ny, config.nz)
    initial_positions = voxel_positions(occupancy, config.geometry.voxel_size)

    if args.write_step_files:
        write_initial_positions_csv(project_root / "results" / "outputs" / "step1_sheet_initial_positions.csv", occupancy, initial_positions)
        zeros = [0.0] * len(config.optimization.bounds)
        _, M_dirs = decode_design(zeros, config)
        write_magnetization_csv(project_root / "results" / "outputs" / "step4_magnetization_vectors.csv", M_dirs)

    evaluator = MagneticSheetEvaluator(config, backend=args.backend, workdir=results_dir / "work")

    if args.method == "random":
        random_search(evaluator.evaluate, config.optimization.bounds, args.iterations, args.seed, results_dir)
    elif args.method == "ucb":
        ucb_bandit_search(
            evaluator.evaluate,
            config.optimization.bounds,
            args.iterations,
            args.seed,
            results_dir,
            init_samples=args.init_samples,
            candidate_count=args.candidate_count,
        )
    elif args.method == "local":
        local_segment_bandit_search(
            evaluator.evaluate,
            config.optimization.bounds,
            args.iterations,
            args.seed,
            results_dir,
            init_samples=args.init_samples,
        )
    elif args.method == "multi_local":
        multi_objective_local_bandit_search(
            evaluator.evaluate,
            config.optimization.bounds,
            args.iterations,
            args.seed,
            results_dir,
            init_samples=args.init_samples,
        )
    elif args.method == "mechanism_chain":
        mechanism_chain_search(
            evaluator.evaluate,
            config,
            args.iterations,
            args.seed,
            results_dir,
            init_samples=args.init_samples,
            candidate_count=args.candidate_count,
            archive_size=args.archive_size,
            oracle_batch_size=args.oracle_batch_size,
            parallel_workers=args.parallel_workers,
            parallel_config=config,
            parallel_backend=args.backend,
            parallel_workdir=results_dir / "work",
        )
    else:
        physics_warm_starts = []
        if args.physics_warm_start:
            physics_warm_starts = [
                (params, f"beam_inverse_variant_{idx + 1}")
                for idx, params in enumerate(
                    generate_beam_inverse_warm_starts(
                        config,
                        config.optimization.bounds,
                        variants=args.physics_warm_start_variants,
                    )
                )
            ]
            print(f"Physics warm starts: {len(physics_warm_starts)}", flush=True)
        mcts_bo_search(
            evaluator.evaluate,
            config.optimization.bounds,
            args.iterations,
            args.seed,
            results_dir,
            init_samples=args.init_samples,
            candidate_count=args.candidate_count,
            oracle_batch_size=args.oracle_batch_size,
            archive_size=args.archive_size,
            retrain_interval=args.retrain_interval,
            field_values=config.optimization.B_magnitude_values,
            warm_start_designs=args.warm_start_design,
            warm_start_params=physics_warm_starts,
            parallel_workers=args.parallel_workers,
            parallel_config=config,
            parallel_backend=args.backend,
            parallel_workdir=results_dir / "work",
        )

    print(f"Done. Results are in {results_dir}", flush=True)
    viewer_path = results_dir / "best_viewer.html"
    if viewer_path.exists():
        print(f"Interactive viewer: {viewer_path}", flush=True)
    return 0


def write_run_metadata(args: argparse.Namespace, config, results_dir: Path) -> None:
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "script": os.environ.get("MAGNETIC_SHEET_RUN_SCRIPT", "direct python/module call"),
        "command": " ".join(sys.argv),
        "config_path": args.config,
        "backend": args.backend,
        "method": args.method,
        "iterations": args.iterations,
        "init_samples": args.init_samples,
        "candidate_count": args.candidate_count,
        "oracle_batch_size": args.oracle_batch_size,
        "parallel_workers": args.parallel_workers,
        "archive_size": args.archive_size,
        "retrain_interval": args.retrain_interval,
        "warm_start_design": args.warm_start_design,
        "physics_warm_start": args.physics_warm_start,
        "physics_warm_start_variants": args.physics_warm_start_variants,
        "seed": args.seed,
        "parameterization": config.optimization.parameterization,
        "bounds_count": len(config.optimization.bounds),
        "shape_metric": config.reward.shape_metric,
        "segment_balance_weight": config.reward.segment_balance_weight,
    }
    (results_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    (results_dir / "config_snapshot.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())

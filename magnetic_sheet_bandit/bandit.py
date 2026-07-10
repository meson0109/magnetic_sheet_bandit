from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Callable
import warnings
import time

import numpy as np

from .visualization import make_target_positions, render_interactive_viewer, render_views


ACTIVE_MAGNETIZATION_THRESHOLD = 0.08


def sample_uniform(bounds: list[tuple[float, float]], rng: np.random.Generator, n: int = 1) -> np.ndarray:
    lows = np.array([b[0] for b in bounds], dtype=float)
    highs = np.array([b[1] for b in bounds], dtype=float)
    return rng.uniform(lows, highs, size=(n, len(bounds)))


def random_search(
    evaluate: Callable[[np.ndarray], dict],
    bounds: list[tuple[float, float]],
    iterations: int,
    seed: int,
    results_dir: str | Path,
) -> dict:
    rng = np.random.default_rng(seed)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / "history.csv"

    best: dict | None = None
    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "reward", "shape_error", "roughness", "max_strain", "elapsed_s", "params_json"])
        iteration = 1
        rejected_since_valid = 0
        while iteration <= iterations:
            iter_start = time.time()
            params = sample_uniform(bounds, rng, 1)[0]
            result = evaluate(params)
            if _is_invalid(result):
                rejected_since_valid += 1
                _report_rejections("random", rejected_since_valid, result)
                continue

            save_individual_result(results_dir, iteration, result)
            elapsed_s = time.time() - iter_start
            if best is None or result["reward"] > best["reward"]:
                best = result
            writer.writerow(
                [
                    iteration,
                    result["reward"],
                    result["shape_error"],
                    result["roughness"],
                    result["max_strain"],
                    elapsed_s,
                    json.dumps(params.tolist()),
                ]
            )
            print(
                f"[random] {iteration}/{iterations} "
                f"reward={result['reward']:.6f} best={best['reward']:.6f} "
                f"shape_error={result['shape_error']:.6f} "
                f"iter_time={elapsed_s:.2f}s"
                f"{_rejected_suffix(rejected_since_valid)}",
                flush=True,
            )
            if _should_save_artifacts(iteration, iterations):
                save_best_design(results_dir, best)
            iteration += 1
            rejected_since_valid = 0

    assert best is not None
    save_best_design(results_dir, best)
    return best


def ucb_bandit_search(
    evaluate: Callable[[np.ndarray], dict],
    bounds: list[tuple[float, float]],
    iterations: int,
    seed: int,
    results_dir: str | Path,
    init_samples: int = 10,
    candidate_count: int = 2000,
    kappa: float = 2.0,
) -> dict:
    """Lightweight UCB-style optimizer.

    If scikit-learn is available, this uses a Gaussian process. Otherwise it
    falls back to random search while preserving the same history format.
    """
    try:
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
    except Exception:
        print("[ucb] scikit-learn is unavailable; falling back to random search.", flush=True)
        return random_search(evaluate, bounds, iterations, seed, results_dir)

    rng = np.random.default_rng(seed)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / "history.csv"

    X: list[np.ndarray] = []
    y: list[float] = []
    best: dict | None = None

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "reward", "shape_error", "roughness", "max_strain", "elapsed_s", "params_json"])

        iteration = 1
        rejected_since_valid = 0
        while iteration <= iterations:
            iter_start = time.time()
            if iteration <= init_samples or len(X) < 2:
                params = sample_uniform(bounds, rng, 1)[0]
            else:
                kernel = Matern(nu=2.5) + WhiteKernel(noise_level=1e-5)
                gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, random_state=seed)
                gp.fit(np.vstack(X), np.array(y))
                candidates = sample_uniform(bounds, rng, candidate_count)
                mu, sigma = gp.predict(candidates, return_std=True)
                params = candidates[int(np.argmax(mu + kappa * sigma))]

            result = evaluate(params)
            if _is_invalid(result):
                rejected_since_valid += 1
                _report_rejections("ucb", rejected_since_valid, result)
                continue

            save_individual_result(results_dir, iteration, result)
            elapsed_s = time.time() - iter_start
            X.append(params)
            y.append(float(result["reward"]))
            if best is None or result["reward"] > best["reward"]:
                best = result

            writer.writerow(
                [
                    iteration,
                    result["reward"],
                    result["shape_error"],
                    result["roughness"],
                    result["max_strain"],
                    elapsed_s,
                    json.dumps(params.tolist()),
                ]
            )
            print(
                f"[ucb] {iteration}/{iterations} "
                f"reward={result['reward']:.6f} best={best['reward']:.6f} "
                f"shape_error={result['shape_error']:.6f} "
                f"iter_time={elapsed_s:.2f}s"
                f"{_rejected_suffix(rejected_since_valid)}",
                flush=True,
            )
            if _should_save_artifacts(iteration, iterations):
                save_best_design(results_dir, best)
            iteration += 1
            rejected_since_valid = 0

    assert best is not None
    save_best_design(results_dir, best)
    return best


def local_segment_bandit_search(
    evaluate: Callable[[np.ndarray], dict],
    bounds: list[tuple[float, float]],
    iterations: int,
    seed: int,
    results_dir: str | Path,
    init_samples: int = 10,
) -> dict:
    """Local action bandit for segmented_2d_hinge designs.

    The first 10 params are theta signs, the next 10 are phi, and the final
    10 are hole ratios. Each step mutates one segment/action on the current
    best design, then updates that segment-action score from local and global
    improvement.
    """
    rng = np.random.default_rng(seed)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / "history.csv"
    action_path = results_dir / "local_action_values.csv"

    has_field_param = len(bounds) % 3 == 1
    design_bound_count = len(bounds) - 1 if has_field_param else len(bounds)
    if design_bound_count % 3 != 0:
        raise ValueError("local_segment_bandit expects theta/phi/hole params with equal segment counts.")
    segment_count = design_bound_count // 3
    actions = _local_actions(has_field_param)
    q_values = np.zeros((segment_count, len(actions)), dtype=float)
    counts = np.zeros((segment_count, len(actions)), dtype=int)

    best: dict | None = None
    current: dict | None = None
    current_params: np.ndarray | None = None

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iteration",
                "reward",
                "best_reward",
                "shape_error",
                "roughness",
                "max_strain",
                "elapsed_s",
                "accepted",
                "segment",
                "action",
                "local_feedback",
                "params_json",
            ]
        )

        iteration = 1
        rejected_since_valid = 0
        while iteration <= iterations:
            iter_start = time.time()

            if current_params is None or iteration <= init_samples:
                params = sample_uniform(bounds, rng, 1)[0]
                segment = -1
                action_name = "init_random"
            else:
                segment, action_idx = _select_local_action(q_values, counts, current["position_error_profile"], iteration)
                action_name, _param_index, _value = actions[action_idx]
                params = current_params.copy()
                params = _apply_local_action(params, bounds, segment_count, segment, actions[action_idx])

            result = evaluate(params)
            if _is_invalid(result):
                rejected_since_valid += 1
                _report_rejections("local", rejected_since_valid, result)
                continue

            elapsed_s = time.time() - iter_start
            accepted = False
            local_feedback = 0.0

            if current is None:
                accepted = True
            else:
                local_feedback = _local_feedback(current, result, segment, segment_count)
                global_drop = float(result["reward"] - current["reward"])
                accepted = result["reward"] >= current["reward"] or (local_feedback > 0.0 and global_drop > -0.003)
                if segment >= 0:
                    counts[segment, action_idx] += 1
                    n = counts[segment, action_idx]
                    q_values[segment, action_idx] += (local_feedback - q_values[segment, action_idx]) / n

            if accepted:
                current = result
                current_params = np.asarray(params, dtype=float)

            if best is None or result["reward"] > best["reward"]:
                best = result

            save_individual_result(results_dir, iteration, result)
            writer.writerow(
                [
                    iteration,
                    result["reward"],
                    best["reward"],
                    result["shape_error"],
                    result["roughness"],
                    result["max_strain"],
                    elapsed_s,
                    int(accepted),
                    segment,
                    action_name,
                    local_feedback,
                    json.dumps(params.tolist()),
                ]
            )
            print(
                f"[local] {iteration}/{iterations} "
                f"reward={result['reward']:.6f} best={best['reward']:.6f} "
                f"shape_error={result['shape_error']:.6f} "
                f"accepted={int(accepted)} segment={segment} action={action_name} "
                f"local_feedback={local_feedback:.6f} iter_time={elapsed_s:.2f}s"
                f"{_rejected_suffix(rejected_since_valid)}",
                flush=True,
            )
            if _should_save_artifacts(iteration, iterations):
                save_best_design(results_dir, best)
            iteration += 1
            rejected_since_valid = 0

    assert best is not None
    save_best_design(results_dir, best)
    _save_local_action_values(action_path, q_values, counts, actions)
    return best


def multi_objective_local_bandit_search(
    evaluate: Callable[[np.ndarray], dict],
    bounds: list[tuple[float, float]],
    iterations: int,
    seed: int,
    results_dir: str | Path,
    init_samples: int = 10,
) -> dict:
    """Segment-action bandit with local multi-objective credit assignment."""
    rng = np.random.default_rng(seed)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    history_path = results_dir / "history.csv"
    action_path = results_dir / "multi_local_action_values.csv"

    has_field_param = len(bounds) % 3 == 1
    design_bound_count = len(bounds) - 1 if has_field_param else len(bounds)
    if design_bound_count % 3 != 0:
        raise ValueError("multi_objective_local_bandit expects theta/phi/hole params with equal segment counts.")
    segment_count = design_bound_count // 3
    actions = _local_actions(has_field_param)
    q_values = np.zeros((segment_count, len(actions)), dtype=float)
    counts = np.zeros((segment_count, len(actions)), dtype=int)

    best: dict | None = None
    best_score = -np.inf
    current: dict | None = None
    current_params: np.ndarray | None = None
    no_improve = 0

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iteration",
                "reward",
                "multi_score",
                "best_multi_score",
                "shape_error",
                "roughness",
                "elapsed_s",
                "accepted",
                "segment",
                "action",
                "utility",
                "local_gain",
                "direction_gain",
                "slope_gain",
                "neighbor_gain",
                "remote_damage",
                "topology_gain",
                "order_gain",
                "global_gain",
                "params_json",
            ]
        )

        iteration = 1
        rejected_since_valid = 0
        while iteration <= iterations:
            iter_start = time.time()

            if current_params is None or iteration <= init_samples:
                params = sample_uniform(bounds, rng, 1)[0]
                segment = -1
                action_idx = -1
                action_name = "init_random"
            elif best is not None and no_improve >= 35:
                params = _shake_params(best["params"], bounds, rng, segment_count, edits=4)
                segment = -2
                action_idx = -1
                action_name = "archive_shake"
                no_improve = 0
            else:
                segment, action_idx = _select_multi_objective_action(q_values, counts, current, iteration)
                action_name, _param_index, _value = actions[action_idx]
                params = current_params.copy()
                params = _apply_local_action(params, bounds, segment_count, segment, actions[action_idx])

            result = evaluate(params)
            if _is_invalid(result):
                rejected_since_valid += 1
                _report_rejections("multi_local", rejected_since_valid, result)
                continue

            elapsed_s = time.time() - iter_start
            accepted = False
            feedback = _empty_multi_feedback()

            if current is None:
                accepted = True
            elif action_name == "archive_shake":
                feedback = _multi_objective_feedback(current, result, 0, segment_count)
                accepted = _multi_design_score(result) > _multi_design_score(current)
            else:
                feedback = _multi_objective_feedback(current, result, segment, segment_count)
                accepted = _accept_multi_objective_move(feedback)
                if segment >= 0 and action_idx >= 0:
                    counts[segment, action_idx] += 1
                    n = counts[segment, action_idx]
                    q_values[segment, action_idx] += (feedback["utility"] - q_values[segment, action_idx]) / n

            if accepted:
                current = result
                current_params = np.asarray(params, dtype=float)

            multi_score = _multi_design_score(result)
            if best is None or multi_score > best_score:
                best = result
                best_score = multi_score
                no_improve = 0
            else:
                no_improve += 1

            save_individual_result(results_dir, iteration, result)
            writer.writerow(
                [
                    iteration,
                    result["reward"],
                    multi_score,
                    best_score,
                    result["shape_error"],
                    result["roughness"],
                    elapsed_s,
                    int(accepted),
                    segment,
                    action_name,
                    feedback["utility"],
                    feedback["local_gain"],
                    feedback["direction_gain"],
                    feedback["slope_gain"],
                    feedback["neighbor_gain"],
                    feedback["remote_damage"],
                    feedback["topology_gain"],
                    feedback["order_gain"],
                    feedback["global_gain"],
                    json.dumps(params.tolist()),
                ]
            )
            print(
                f"[multi_local] {iteration}/{iterations} "
                f"reward={result['reward']:.6f} multi={multi_score:.6f} best_multi={best_score:.6f} "
                f"shape_error={result['shape_error']:.6f} accepted={int(accepted)} "
                f"segment={segment} action={action_name} utility={feedback['utility']:.6f} "
                f"local={feedback['local_gain']:.6f} neighbor={feedback['neighbor_gain']:.6f} "
                f"remote_damage={feedback['remote_damage']:.6f} topo={feedback['topology_gain']:.6f} "
                f"order={feedback['order_gain']:.6f} "
                f"iter_time={elapsed_s:.2f}s{_rejected_suffix(rejected_since_valid)}",
                flush=True,
            )
            if _should_save_artifacts(iteration, iterations):
                save_best_design(results_dir, best)
            iteration += 1
            rejected_since_valid = 0

    assert best is not None
    save_best_design(results_dir, best)
    _save_local_action_values(action_path, q_values, counts, actions)
    return best


def save_best_design(
    results_dir: Path,
    best: dict,
    render_artifacts: bool = True,
    render_static_artifacts: bool = False,
) -> None:
    b_magnitude = _result_B_magnitude(best)
    best_json = {
        "reward": best["reward"],
        "shape_error": best["shape_error"],
        "slope_mismatch": best.get("slope_mismatch", 0.0),
        "curvature_mismatch": best.get("curvature_mismatch", 0.0),
        "roughness": best["roughness"],
        "max_strain": best["max_strain"],
        "B_magnitude": b_magnitude,
        "params": best["params"].tolist(),
    }
    (results_dir / "best_design.json").write_text(json.dumps(best_json, indent=2), encoding="utf-8")

    target_positions = _target_positions_from_result(best)
    edge_y = best["config"]["target"]["edge_y_index"]
    target_edge = target_positions[:, edge_y, 0, :]
    shape = np.column_stack([np.arange(len(best["edge_z"])), best["edge_z"], target_edge[:, 2]])
    np.savetxt(
        results_dir / "best_shape.csv",
        shape,
        delimiter=",",
        header="x_index,z_sim,z_target",
        comments="",
    )

    material = best["material"].astype(int)
    final_positions = _active_points(best["final_positions"], material)
    initial_positions = _active_points(best["initial_positions"], material)
    np.savetxt(
        results_dir / "best_final_positions.csv",
        final_positions,
        delimiter=",",
        header="x,y,z",
        comments="",
    )
    np.savetxt(
        results_dir / "best_material.csv",
        material.reshape((-1, 1)),
        delimiter=",",
        header="material",
        comments="",
        fmt="%d",
    )
    if best.get("position_error_profile") is not None:
        error_profile = np.column_stack(
            [np.arange(len(best["position_error_profile"])), best["position_error_profile"]]
        )
        np.savetxt(
            results_dir / "best_position_error_profile.csv",
            error_profile,
            delimiter=",",
            header="x_index,normalized_position_error",
            comments="",
        )

    np.savetxt(
        results_dir / "best_target_edge_positions.csv",
        target_edge,
        delimiter=",",
        header="x,y,z",
        comments="",
    )
    _write_voxel_design_csv(results_dir / "best_voxel_design.csv", best)

    if not render_artifacts:
        return

    try:
        if render_static_artifacts:
            import matplotlib.pyplot as plt

            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(shape[:, 0], shape[:, 2], label="target", linewidth=2)
            ax.plot(shape[:, 0], shape[:, 1], label="sim", linewidth=2)
            ax.set_title(f"Best edge shape | B={b_magnitude:.4f} T")
            ax.set_xlabel("x index")
            ax.set_ylabel("edge z")
            ax.legend()
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(results_dir / "best_shape.png", dpi=180)
            plt.close(fig)

            render_views(
                final_positions,
                results_dir / "finalData",
                "finalShape3D",
                target_points=target_positions,
                initial_points=initial_positions,
                title=f"Best simulated point cloud | B={b_magnitude:.4f} T",
            )

        render_interactive_viewer(
            best,
            results_dir / "best_viewer.html",
            title=f"Best magnetic sheet design | B={b_magnitude:.4f} T",
        )
    except Exception as exc:
        print(f"[plot] Could not save plots: {exc}", flush=True)


def save_individual_result(results_dir: Path, iteration: int, result: dict) -> None:
    if not _should_save_artifacts(iteration, 10**12):
        return

    ind_dir = results_dir / "allIndividualsData" / "banditTriangle" / f"Ind--id_{iteration:07d}"
    ind_dir.mkdir(parents=True, exist_ok=True)

    final_positions = _active_points(result["final_positions"], result["material"])
    np.savetxt(ind_dir / f"id_{iteration:07d}_final_positions.csv", final_positions, delimiter=",", header="x,y,z", comments="")
    _write_voxel_design_csv(ind_dir / f"id_{iteration:07d}_voxel_design.csv", result)


def _should_save_artifacts(iteration: int, iterations: int, every: int = 20) -> bool:
    return iteration == iterations or iteration % every == 0


def _result_B_magnitude(result: dict) -> float:
    return float(result.get("B_magnitude", result["config"]["magnetics"]["B"][2]))


def _write_voxel_design_csv(path: Path, result: dict) -> None:
    material = np.asarray(result["material"], dtype=int)
    M_dirs = np.asarray(result["magnetization_vectors"], dtype=float)
    M_strength = np.asarray(result.get("magnetization_strength", np.ones_like(material, dtype=float)), dtype=float)
    initial = np.asarray(result["initial_positions"], dtype=float)
    final = np.asarray(result["final_positions"], dtype=float)
    target = _target_positions_from_result(result)
    full_params = np.asarray(result["params"], dtype=float)
    params = np.asarray(result.get("design_params", full_params), dtype=float)
    b_magnitude = _result_B_magnitude(result)
    b_vec = np.asarray(result["config"]["magnetics"].get("B", [0.0, 0.0, b_magnitude]), dtype=float)
    if np.linalg.norm(b_vec) <= 1e-12:
        b_vec = np.asarray([0.0, 0.0, b_magnitude], dtype=float)
    config = result["config"]
    segment_size = tuple(config["optimization"].get("material_segment_size", [material.shape[0], material.shape[1], material.shape[2]]))
    segment_shape = tuple((size + step - 1) // step for size, step in zip(material.shape, segment_size))
    segment_count = int(np.prod(segment_shape))
    has_hinge_params = params.size == 3 * segment_count
    has_segmented_params = params.size in (2 * segment_count, 3 * segment_count)
    roles, role_names = _mechanism_roles_for_csv(result, segment_shape)
    segment_hole_ratio = _actual_segment_hole_ratio(material, segment_size, segment_shape)

    rows = []
    for x in range(material.shape[0]):
        for y in range(material.shape[1]):
            for z in range(material.shape[2]):
                seg_xyz = tuple(
                    min(index // step, segment_shape[axis] - 1)
                    for axis, (index, step) in enumerate(zip((x, y, z), segment_size))
                )
                segment_id = int(np.ravel_multi_index(seg_xyz, segment_shape))
                mx, my, mz = M_dirs[x, y, z]
                strength = float(M_strength[x, y, z]) if material[x, y, z] > 0 else 0.0
                torque = np.cross(np.asarray([mx, my, mz], dtype=float) * strength, b_vec)
                mtheta = float(np.arctan2(my, mx))
                mphi = float(np.arccos(np.clip(mz, -1.0, 1.0)))
                theta_param = float(params[segment_id]) if has_segmented_params else np.nan
                phi_param = float(params[segment_count + segment_id]) if has_segmented_params else np.nan
                hole_param = float(params[2 * segment_count + segment_id]) if has_hinge_params else np.nan
                actual_hole_ratio = float(segment_hole_ratio[seg_xyz])
                role = int(roles[seg_xyz])
                rows.append(
                    [
                        x,
                        y,
                        z,
                        segment_id,
                        seg_xyz[0],
                        seg_xyz[1],
                        seg_xyz[2],
                        int(material[x, y, z]),
                        int(material[x, y, z] == 0),
                        theta_param,
                        phi_param,
                        hole_param,
                        actual_hole_ratio,
                        role,
                        b_magnitude,
                        mx,
                        my,
                        mz,
                        strength,
                        int(strength >= ACTIVE_MAGNETIZATION_THRESHOLD),
                        torque[0],
                        torque[1],
                        torque[2],
                        mtheta,
                        mphi,
                        initial[x, y, z, 0],
                        initial[x, y, z, 1],
                        initial[x, y, z, 2],
                        final[x, y, z, 0],
                        final[x, y, z, 1],
                        final[x, y, z, 2],
                        target[x, y, z, 0],
                        target[x, y, z, 1],
                        target[x, y, z, 2],
                    ]
                )

    header = (
        "x_index,y_index,z_index,segment_id,segment_x,segment_y,segment_z,"
        "material,is_hole,theta_param,phi_param,hole_param,actual_segment_hole_ratio,"
        "mechanism_role,"
        "B_magnitude,"
        "Mx,My,Mz,magnetization_strength,is_magnetized,torque_x,torque_y,torque_z,Mtheta,Mphi,"
        "initial_x,initial_y,initial_z,final_x,final_y,final_z,target_x,target_y,target_z"
    )
    np.savetxt(path, np.asarray(rows, dtype=float), delimiter=",", header=header, comments="")
    role_path = path.with_name(path.stem + "_role_map.json")
    role_path.write_text(json.dumps(role_names, indent=2), encoding="utf-8")


def _actual_segment_hole_ratio(
    material: np.ndarray,
    segment_size: tuple[int, int, int],
    segment_shape: tuple[int, int, int],
) -> np.ndarray:
    ratios = np.zeros(segment_shape, dtype=float)
    sx, sy, sz = segment_size
    for seg_x in range(segment_shape[0]):
        for seg_y in range(segment_shape[1]):
            for seg_z in range(segment_shape[2]):
                block = material[
                    seg_x * sx : min((seg_x + 1) * sx, material.shape[0]),
                    seg_y * sy : min((seg_y + 1) * sy, material.shape[1]),
                    seg_z * sz : min((seg_z + 1) * sz, material.shape[2]),
                ]
                ratios[seg_x, seg_y, seg_z] = float(np.mean(block <= 0)) if block.size else 0.0
    return ratios


def _mechanism_roles_for_csv(result: dict, segment_shape: tuple[int, int, int]) -> tuple[np.ndarray, dict[str, str]]:
    config = result["config"]
    parameterization = str(config["optimization"].get("parameterization", ""))
    if parameterization.startswith("fact_") or parameterization in (
        "articulated_planar_hinge_panel",
        "articulated_width_hinge_panel",
        "articulated_width_mode_hinge_panel",
        "mechanism_chain_2d",
    ):
        from .config import ExperimentConfig, GeometryConfig, BoundaryConfig, MaterialConfig, MagneticsConfig, TargetConfig, RewardConfig, OptimizationConfig
        from .magnetization import fact_segment_roles, learned_articulated_segment_roles

        cfg = ExperimentConfig(
            geometry=GeometryConfig(**config["geometry"]),
            boundary=BoundaryConfig(**config["boundary"]),
            material=MaterialConfig(**config["material"]),
            magnetics=MagneticsConfig(**config["magnetics"]),
            target=TargetConfig(**config["target"]),
            reward=RewardConfig(**config["reward"]),
            optimization=OptimizationConfig(**config["optimization"]),
        )
        params = np.asarray(result.get("design_params", result.get("params", [])), dtype=float)
        if parameterization == "mechanism_chain_2d":
            from .mechanism_chain import build_mechanism_chain_layout

            layout = build_mechanism_chain_layout(cfg)
            roles = np.zeros(segment_shape, dtype=int)
            for seg_x in range(segment_shape[0]):
                x0 = min(seg_x * cfg.optimization.material_segment_size[0], cfg.nx - 1)
                roles[seg_x, :, :] = int(layout.roles_x[x0])
        elif parameterization in (
            "articulated_planar_hinge_panel",
            "articulated_width_hinge_panel",
            "articulated_width_mode_hinge_panel",
        ) and params.size >= 3 * int(np.prod(segment_shape)):
            roles, _allowed, _probs = learned_articulated_segment_roles(params, cfg, segment_shape)
        else:
            roles, _allowed = fact_segment_roles(cfg, segment_shape)
    else:
        roles = np.ones(segment_shape, dtype=int)
        params = np.asarray(result.get("design_params", result.get("params", [])), dtype=float)
        segment_count = int(np.prod(segment_shape))
        if params.size >= 3 * segment_count:
            holes = params[2 * segment_count : 3 * segment_count].reshape(segment_shape)
            roles = np.where(holes > 0.12, 3, 1)
    return roles, {"0": "protected_panel", "1": "panel", "2": "transition", "3": "hinge"}


def _active_points(positions: np.ndarray, material: np.ndarray) -> np.ndarray:
    pts = np.asarray(positions, dtype=float)[np.asarray(material) > 0]
    return pts[np.isfinite(pts).all(axis=1)]


def _target_positions_from_result(result: dict) -> np.ndarray:
    target_positions = result.get("target_positions")
    if target_positions is not None:
        return np.asarray(target_positions, dtype=float)
    return make_target_positions(result["initial_positions"], result["target_z"])


def _is_invalid(result: dict) -> bool:
    return result.get("invalid_reason") is not None


def _rejected_suffix(rejected_count: int) -> str:
    return f" rejected_before={rejected_count}" if rejected_count else ""


def _report_rejections(method: str, rejected_count: int, result: dict) -> None:
    if rejected_count == 1 or rejected_count % 25 == 0:
        print(
            f"[{method}] rejected invalid candidate "
            f"count={rejected_count} reason={result['invalid_reason']}",
            flush=True,
        )


def _local_actions(has_field_param: bool = False):
    actions = [
        ("theta_flip", lambda segment_count, segment: segment, 2.0),
        ("phi_up", lambda segment_count, segment: segment_count + segment, 0.22),
        ("phi_down", lambda segment_count, segment: segment_count + segment, -0.22),
        ("phi_big_up", lambda segment_count, segment: segment_count + segment, 0.75),
        ("phi_big_down", lambda segment_count, segment: segment_count + segment, -0.75),
        ("phi_snap_low", lambda segment_count, segment: segment_count + segment, 0.0),
        ("phi_snap_mid", lambda segment_count, segment: segment_count + segment, 0.5 * np.pi),
        ("phi_snap_high", lambda segment_count, segment: segment_count + segment, np.pi),
        ("hole_up", lambda segment_count, segment: 2 * segment_count + segment, 0.06),
        ("hole_down", lambda segment_count, segment: 2 * segment_count + segment, -0.06),
    ]
    if has_field_param:
        actions += [
            ("B_up", lambda segment_count, segment: 3 * segment_count, 0.005),
            ("B_down", lambda segment_count, segment: 3 * segment_count, -0.005),
            ("B_big_up", lambda segment_count, segment: 3 * segment_count, 0.015),
            ("B_big_down", lambda segment_count, segment: 3 * segment_count, -0.015),
        ]
    return actions


def _apply_local_action(
    params: np.ndarray,
    bounds: list[tuple[float, float]],
    segment_count: int,
    segment: int,
    action: tuple[str, object, float],
) -> np.ndarray:
    action_name, param_index, value = action
    idx = param_index(segment_count, segment)
    low, high = bounds[idx]
    if action_name == "theta_flip":
        params[idx] = -params[idx] if abs(params[idx]) > 1e-9 else 1.0
    elif action_name.startswith("phi_snap"):
        params[idx] = np.clip(float(value), low, high)
    else:
        params[idx] = np.clip(params[idx] + float(value), low, high)
    return params


def _select_local_action(
    q_values: np.ndarray,
    counts: np.ndarray,
    error_profile: np.ndarray | None,
    iteration: int,
) -> tuple[int, int]:
    segment_count, action_count = q_values.shape
    if error_profile is None:
        segment_scores = np.ones(segment_count)
    else:
        profile = np.asarray(error_profile, dtype=float)
        segment_scores = np.zeros(segment_count, dtype=float)
        x_per_segment = max(len(profile) // segment_count, 1)
        for segment in range(segment_count):
            start = segment * x_per_segment
            end = len(profile) if segment == segment_count - 1 else min((segment + 1) * x_per_segment, len(profile))
            segment_scores[segment] = np.nanmean(profile[start:end])
        if np.nanmax(segment_scores) > 1e-12:
            segment_scores = segment_scores / np.nanmax(segment_scores)

    total_counts = counts.sum(axis=1)
    if np.max(total_counts) > 0:
        # Keep the search from collapsing onto one high-error segment. This is
        # a budget-balancing term, not a physics prior: over-sampled segments
        # must keep improving globally to remain attractive.
        mean_count = max(float(np.mean(total_counts)), 1.0)
        overuse_penalty = 0.35 * (total_counts / mean_count)
        segment_scores = segment_scores - overuse_penalty

    segment_bonus = np.sqrt(np.log(iteration + 1.0) / np.maximum(total_counts, 1))
    segment = int(np.nanargmax(segment_scores + 0.25 * segment_bonus))

    action_bonus = np.sqrt(np.log(iteration + 1.0) / np.maximum(counts[segment], 1))
    action_idx = int(np.argmax(q_values[segment] + 0.5 * action_bonus))
    return segment, action_idx


def _select_multi_objective_action(
    q_values: np.ndarray,
    counts: np.ndarray,
    current: dict,
    iteration: int,
) -> tuple[int, int]:
    segment_count, _action_count = q_values.shape
    priorities = _segment_context_priority(current, segment_count)
    total_counts = counts.sum(axis=1)
    mean_count = max(float(np.mean(total_counts)), 1.0)
    overuse_penalty = 0.45 * (total_counts / mean_count)
    uncertainty = np.sqrt(np.log(iteration + 1.0) / np.maximum(total_counts, 1))
    segment = int(np.argmax(priorities - overuse_penalty + 0.35 * uncertainty))

    action_bonus = np.sqrt(np.log(iteration + 1.0) / np.maximum(counts[segment], 1))
    action_idx = int(np.argmax(q_values[segment] + 0.45 * action_bonus))
    return segment, action_idx


def _segment_context_priority(result: dict, segment_count: int) -> np.ndarray:
    profile = result.get("position_error_profile")
    edge_z = np.asarray(result["edge_z"], dtype=float)
    target_z = _target_edge_z(result)
    residual = edge_z - target_z

    if profile is None:
        local_error = _segment_means(np.abs(residual), segment_count)
    else:
        local_error = _segment_means(np.asarray(profile, dtype=float), segment_count)
    direction_error = np.abs(_segment_means(residual, segment_count))
    slope_error = _segment_slope_mismatch(edge_z, target_z, segment_count)
    topology = _topology_profile(result["material"], segment_count)

    priority = _normalize(local_error) + 0.7 * _normalize(direction_error) + 0.45 * _normalize(slope_error)
    priority -= 0.25 * _normalize(topology)
    return priority


def _local_feedback(before: dict, after: dict, segment: int, segment_count: int) -> float:
    global_gain = float(after["reward"] - before["reward"])
    if segment < 0 or before.get("position_error_profile") is None or after.get("position_error_profile") is None:
        return global_gain

    before_profile = np.asarray(before["position_error_profile"], dtype=float)
    after_profile = np.asarray(after["position_error_profile"], dtype=float)
    x_per_segment = max(len(before_profile) // segment_count, 1)
    start = segment * x_per_segment
    end = len(before_profile) if segment == segment_count - 1 else min((segment + 1) * x_per_segment, len(before_profile))
    local_gain = float(np.nanmean(before_profile[start:end]) - np.nanmean(after_profile[start:end]))

    neighbor_gains = []
    for neighbor in (segment - 1, segment + 1):
        if 0 <= neighbor < segment_count:
            n_start = neighbor * x_per_segment
            n_end = len(before_profile) if neighbor == segment_count - 1 else min((neighbor + 1) * x_per_segment, len(before_profile))
            neighbor_gains.append(float(np.nanmean(before_profile[n_start:n_end]) - np.nanmean(after_profile[n_start:n_end])))
    neighbor_gain = float(np.mean(neighbor_gains)) if neighbor_gains else 0.0
    return local_gain + 0.35 * neighbor_gain + 0.25 * global_gain


def _multi_objective_feedback(before: dict, after: dict, segment: int, segment_count: int) -> dict[str, float]:
    if segment < 0:
        global_gain = float(after["reward"] - before["reward"])
        return {
            **_empty_multi_feedback(),
            "global_gain": global_gain,
            "utility": global_gain,
        }

    before_profile = _error_profile_or_residual(before)
    after_profile = _error_profile_or_residual(after)
    local_gain = _segment_gain(before_profile, after_profile, segment, segment_count)
    neighbor_gain = _neighbor_gain(before_profile, after_profile, segment, segment_count)
    remote_damage = _remote_damage(before_profile, after_profile, segment, segment_count)

    before_residual = np.asarray(before["edge_z"], dtype=float) - _target_edge_z(before)
    after_residual = np.asarray(after["edge_z"], dtype=float) - _target_edge_z(after)
    direction_gain = _segment_abs_gain(before_residual, after_residual, segment, segment_count)

    before_slope = _local_slope_error(before["edge_z"], _target_edge_z(before))
    after_slope = _local_slope_error(after["edge_z"], _target_edge_z(after))
    slope_gain = _segment_gain(before_slope, after_slope, segment, segment_count)

    before_topology = _topology_profile(before["material"], segment_count)
    after_topology = _topology_profile(after["material"], segment_count)
    topology_gain = float(before_topology[segment] - after_topology[segment])
    order_gain = float(_curve_order_penalty(before) - _curve_order_penalty(after))
    global_gain = float(after["reward"] - before["reward"])

    utility = (
        1.00 * local_gain
        + 0.75 * direction_gain
        + 0.55 * slope_gain
        + 0.45 * neighbor_gain
        + 0.25 * global_gain
        + 0.35 * topology_gain
        + 0.90 * order_gain
        - 0.90 * max(remote_damage, 0.0)
    )
    return {
        "utility": float(utility),
        "local_gain": float(local_gain),
        "direction_gain": float(direction_gain),
        "slope_gain": float(slope_gain),
        "neighbor_gain": float(neighbor_gain),
        "remote_damage": float(remote_damage),
        "topology_gain": float(topology_gain),
        "order_gain": float(order_gain),
        "global_gain": float(global_gain),
    }


def _accept_multi_objective_move(feedback: dict[str, float]) -> bool:
    if feedback["global_gain"] >= 0.0 and feedback["remote_damage"] <= 0.02 and feedback["order_gain"] > -0.002:
        return True
    return (
        feedback["utility"] > 0.0
        and feedback["local_gain"] + feedback["direction_gain"] > 0.0
        and feedback["global_gain"] > -0.0025
        and feedback["remote_damage"] < 0.012
        and feedback["topology_gain"] > -0.04
        and feedback["order_gain"] > -0.004
    )


def _empty_multi_feedback() -> dict[str, float]:
    return {
        "utility": 0.0,
        "local_gain": 0.0,
        "direction_gain": 0.0,
        "slope_gain": 0.0,
        "neighbor_gain": 0.0,
        "remote_damage": 0.0,
        "topology_gain": 0.0,
        "order_gain": 0.0,
        "global_gain": 0.0,
    }


def _multi_design_score(result: dict) -> float:
    return float(
        result["reward"]
        - 0.20 * np.nanmean(_topology_profile(result["material"], _infer_segment_count(result)))
        - 0.65 * _curve_order_penalty(result)
    )


def _infer_segment_count(result: dict) -> int:
    params = np.asarray(result.get("design_params", result["params"]), dtype=float)
    return max(int(params.size // 3), 1)


def _target_edge_z(result: dict) -> np.ndarray:
    target_positions = result.get("target_positions")
    if target_positions is not None:
        edge_y = result["config"]["target"]["edge_y_index"]
        return np.asarray(target_positions, dtype=float)[:, edge_y, 0, 2]
    return np.asarray(result["target_z"], dtype=float)


def _error_profile_or_residual(result: dict) -> np.ndarray:
    profile = result.get("position_error_profile")
    if profile is not None:
        return np.asarray(profile, dtype=float)
    return np.abs(np.asarray(result["edge_z"], dtype=float) - _target_edge_z(result))


def _segment_means(values: np.ndarray, segment_count: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    means = np.zeros(segment_count, dtype=float)
    for segment, start, end in _segment_spans(len(values), segment_count):
        means[segment] = float(np.nanmean(values[start:end])) if end > start else 0.0
    return means


def _segment_gain(before_values: np.ndarray, after_values: np.ndarray, segment: int, segment_count: int) -> float:
    before = _segment_means(before_values, segment_count)
    after = _segment_means(after_values, segment_count)
    return float(before[segment] - after[segment])


def _segment_abs_gain(before_values: np.ndarray, after_values: np.ndarray, segment: int, segment_count: int) -> float:
    before = _segment_means(np.abs(before_values), segment_count)
    after = _segment_means(np.abs(after_values), segment_count)
    return float(before[segment] - after[segment])


def _neighbor_gain(before_values: np.ndarray, after_values: np.ndarray, segment: int, segment_count: int) -> float:
    gains = []
    for neighbor in (segment - 1, segment + 1):
        if 0 <= neighbor < segment_count:
            gains.append(_segment_gain(before_values, after_values, neighbor, segment_count))
    return float(np.mean(gains)) if gains else 0.0


def _remote_damage(before_values: np.ndarray, after_values: np.ndarray, segment: int, segment_count: int) -> float:
    before = _segment_means(before_values, segment_count)
    after = _segment_means(after_values, segment_count)
    protected = {segment - 1, segment, segment + 1}
    remote = [i for i in range(segment_count) if i not in protected]
    if not remote:
        return 0.0
    return float(np.nanmean(after[remote] - before[remote]))


def _segment_slope_mismatch(edge_z: np.ndarray, target_z: np.ndarray, segment_count: int) -> np.ndarray:
    return _segment_means(_local_slope_error(edge_z, target_z), segment_count)


def _local_slope_error(edge_z: np.ndarray, target_z: np.ndarray) -> np.ndarray:
    sim = np.asarray(edge_z, dtype=float)
    target = np.asarray(target_z, dtype=float)
    if sim.size < 2:
        return np.zeros_like(sim)
    slope_error = np.abs(np.diff(sim) - np.diff(target))
    padded = np.zeros_like(sim)
    padded[:-1] += slope_error
    padded[1:] += slope_error
    counts = np.ones_like(sim)
    counts[1:-1] = 2.0
    return padded / counts


def _topology_profile(material: np.ndarray, segment_count: int) -> np.ndarray:
    mat = np.asarray(material) > 0
    if mat.ndim == 3:
        mat2 = mat[:, :, 0]
    else:
        mat2 = mat.reshape((mat.shape[0], -1))
    row_sums = mat2.sum(axis=1)
    ny = max(mat2.shape[1], 1)
    missing_fraction = 1.0 - row_sums / ny
    profile = _segment_means(missing_fraction, segment_count)

    # Penalize long same-side cuts more than isolated notches. This rewards
    # bridge-like reconnection after a cut.
    long_cut = np.zeros(segment_count, dtype=float)
    for segment, start, end in _segment_spans(mat2.shape[0], segment_count):
        if end <= start:
            continue
        cut_rows = row_sums[start:end] < ny
        if np.any(cut_rows):
            longest = _longest_true_run(cut_rows)
            long_cut[segment] = longest / max(end - start, 1)
    return profile + 0.5 * long_cut


def _curve_order_penalty(result: dict) -> float:
    """Penalize reverse curling relative to the target slope direction."""
    sim = np.asarray(result["edge_z"], dtype=float)
    target = _target_edge_z(result)
    if sim.size < 2:
        return 0.0
    sim_slope = np.diff(sim)
    target_slope = np.diff(target)
    scale = max(float(abs(result["config"]["target"]["amplitude"])), 1e-8)
    active = np.abs(target_slope) > 0.03 * scale
    if not np.any(active):
        return 0.0
    reverse = np.maximum(0.0, -np.sign(target_slope[active]) * sim_slope[active]) / scale
    # The tail is especially prone to curling back to touch the target.
    weights = np.ones_like(reverse)
    active_indices = np.flatnonzero(active)
    weights[active_indices >= int(0.7 * sim_slope.size)] = 1.8
    return float(np.mean(reverse * weights))


def _shake_params(
    base_params: np.ndarray,
    bounds: list[tuple[float, float]],
    rng: np.random.Generator,
    segment_count: int,
    edits: int = 4,
) -> np.ndarray:
    params = np.asarray(base_params, dtype=float).copy()
    has_field_param = len(bounds) % 3 == 1
    actions = _local_actions(has_field_param)
    for _ in range(edits):
        segment = int(rng.integers(0, segment_count))
        action = actions[int(rng.integers(0, len(actions)))]
        params = _apply_local_action(params, bounds, segment_count, segment, action)
    return params


def _longest_true_run(values: np.ndarray) -> int:
    longest = 0
    current = 0
    for value in values:
        if bool(value):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _segment_spans(length: int, segment_count: int):
    for segment in range(segment_count):
        start = int(round(segment * length / segment_count))
        end = int(round((segment + 1) * length / segment_count))
        yield segment, start, max(end, start + 1)


def _normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = np.where(np.isfinite(values), values, 0.0)
    max_value = float(np.max(np.abs(values))) if values.size else 0.0
    if max_value <= 1e-12:
        return np.zeros_like(values)
    return values / max_value


def _save_local_action_values(path: Path, q_values: np.ndarray, counts: np.ndarray, actions) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["segment", "action", "q_value", "count"])
        for segment in range(q_values.shape[0]):
            for action_idx, (action_name, _param_index, _delta) in enumerate(actions):
                writer.writerow([segment, action_name, q_values[segment, action_idx], counts[segment, action_idx]])

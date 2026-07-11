from __future__ import annotations

import concurrent.futures
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time
import traceback

import numpy as np

from .bandit import save_best_design
from .shape_manifold import extract_shape_manifold


ROLE_PROTECTED = 0
ROLE_PANEL = 1
ROLE_TRANSITION = 2
ROLE_HINGE = 3

ROLE_NAMES = {
    "0": "protected_panel",
    "1": "panel",
    "2": "transition",
    "3": "hinge",
}


@dataclass(frozen=True)
class MechanismChainLayout:
    target_z: np.ndarray
    target_angle: np.ndarray
    hinge_centers: tuple[int, ...]
    roles_x: np.ndarray
    panel_id_x: np.ndarray
    panel_count: int


def mechanism_chain_param_count(config) -> int:
    layout = build_mechanism_chain_layout(config)
    # panel alpha, panel magnetic activity, hinge release.
    return 2 * layout.panel_count + len(layout.hinge_centers)


def mechanism_chain_bounds(config) -> list[tuple[float, float]]:
    layout = build_mechanism_chain_layout(config)
    bounds: list[tuple[float, float]] = []
    # For this 2D folding grammar the magnetization only needs an x-z
    # half-plane direction. Allowing the full [-pi, pi] range creates many
    # equivalent or flipped torque states, which makes the search prefer
    # wrapped/curled local optima instead of an origami-like crease chain.
    bounds += [(-0.5 * np.pi, 0.5 * np.pi)] * layout.panel_count
    bounds += [(0.0, 1.0)] * layout.panel_count
    if bool(getattr(config.optimization, "mechanism_chain_allow_holes", True)):
        bounds += [(0.0, 1.0)] * len(layout.hinge_centers)
    else:
        bounds += [(0.0, 0.0)] * len(layout.hinge_centers)
    return bounds


def build_mechanism_chain_layout(config) -> MechanismChainLayout:
    descriptor = extract_shape_manifold(config)
    target_z = descriptor.target_z
    target_angle = descriptor.tangent_angle
    hinge_centers = descriptor.feature_points
    roles_x = np.full(config.nx, ROLE_PANEL, dtype=int)

    hinge_half_width = max(1, int(round(config.nx / 96)))
    transition_width = max(2, int(round(config.nx / 48)))
    for center in hinge_centers:
        for x in range(max(0, center - transition_width), min(config.nx, center + transition_width + 1)):
            roles_x[x] = ROLE_TRANSITION
        for x in range(max(0, center - hinge_half_width), min(config.nx, center + hinge_half_width + 1)):
            roles_x[x] = ROLE_HINGE

    fixed_prefix = max(0, int(config.boundary.fixed_x_index))
    if fixed_prefix > 0:
        roles_x[: fixed_prefix + 1] = ROLE_PROTECTED

    panel_id_x = np.zeros(config.nx, dtype=int)
    panel_id = 0
    previous_was_boundary = True
    for x, role in enumerate(roles_x):
        if role == ROLE_HINGE:
            previous_was_boundary = True
            panel_id_x[x] = max(panel_id - 1, 0)
            continue
        if previous_was_boundary and x > 0:
            panel_id += 1
        panel_id_x[x] = panel_id
        previous_was_boundary = False

    return MechanismChainLayout(
        target_z=target_z,
        target_angle=target_angle,
        hinge_centers=hinge_centers,
        roles_x=roles_x,
        panel_id_x=panel_id_x,
        panel_count=int(panel_id_x.max()) + 1,
    )


def decode_mechanism_chain_2d(params: np.ndarray, config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode an interpretable panel-hinge chain.

    Panels have nearly uniform planar magnetization and magnetic activity.
    Hinges are explicit mechanical boundaries. They may release stiffness, but
    their magnetization is suppressed so the bend is driven mainly by adjacent
    panels rather than by arbitrary hinge torques.
    """
    layout = build_mechanism_chain_layout(config)
    params = np.asarray(params, dtype=float)
    expected = 2 * layout.panel_count + len(layout.hinge_centers)
    if params.shape != (expected,):
        raise ValueError(f"mechanism_chain_2d expects {expected} params, got {params.shape}.")

    panel_alpha = params[: layout.panel_count]
    panel_activity = params[layout.panel_count : 2 * layout.panel_count]
    hinge_release = params[2 * layout.panel_count :]

    material = np.ones((config.nx, config.ny, config.nz), dtype=int)
    M_dirs = np.zeros((config.nx, config.ny, config.nz, 3), dtype=float)
    M_strength = np.zeros((config.nx, config.ny, config.nz), dtype=float)

    for x in range(config.nx):
        role = int(layout.roles_x[x])
        panel_id = int(np.clip(layout.panel_id_x[x], 0, layout.panel_count - 1))
        alpha = float(panel_alpha[panel_id])
        activity = float(np.clip(panel_activity[panel_id], 0.0, 1.0))

        if role == ROLE_HINGE:
            alpha = _neighbor_panel_alpha(panel_alpha, panel_id)
            activity *= 0.12
        elif role == ROLE_TRANSITION:
            alpha = _transition_alpha(panel_alpha, layout.panel_id_x, x)
            activity *= 0.72
        elif role == ROLE_PROTECTED:
            activity = 0.0

        M_dirs[x, :, :, 0] = np.sin(alpha)
        M_dirs[x, :, :, 1] = 0.0
        M_dirs[x, :, :, 2] = np.cos(alpha)
        M_strength[x, :, :] = activity

    _apply_hinge_release(material, layout, hinge_release, config)
    M_strength = np.where(material > 0, M_strength, 0.0)
    return material, M_dirs, M_strength


def mechanism_chain_seed_params(config, variants: int = 8) -> list[np.ndarray]:
    layout = build_mechanism_chain_layout(config)
    bounds = mechanism_chain_bounds(config)
    panel_angles = _target_panel_angles(layout)

    jumps = _hinge_jump_strength(layout)
    seeds: list[np.ndarray] = []
    signs = [1.0, -1.0]
    gains = [0.75, 1.05, 1.35, 1.75, 2.15]
    for idx in range(max(1, int(variants))):
        sign = signs[idx % len(signs)]
        gain = gains[idx % len(gains)]
        params = np.zeros(len(bounds), dtype=float)
        params[: layout.panel_count] = sign * gain * panel_angles
        params[layout.panel_count : 2 * layout.panel_count] = np.clip(
            0.45 + 0.45 * np.abs(np.sin(gain * panel_angles)),
            0.25,
            1.0,
        )
        params[2 * layout.panel_count :] = np.clip(0.18 + 0.58 * jumps, 0.0, 0.82)
        seeds.append(_clip(params, bounds))
    # Strong panel-torque templates: origami-like folding is often driven by
    # near-uniform panel actuation and passive compliant hinges, not smooth
    # magnetization gradients everywhere.
    levels = [0.85, 1.15, 1.45]
    target_sign = np.sign(panel_angles)
    for level in levels:
        params = np.zeros(len(bounds), dtype=float)
        params[: layout.panel_count] = level * target_sign
        params[layout.panel_count : 2 * layout.panel_count] = 0.92
        params[2 * layout.panel_count :] = np.clip(0.12 + 0.50 * jumps, 0.0, 0.76)
        seeds.append(_clip(params, bounds))
        params = np.zeros(len(bounds), dtype=float)
        params[: layout.panel_count] = -level * target_sign
        params[layout.panel_count : 2 * layout.panel_count] = 0.92
        params[2 * layout.panel_count :] = np.clip(0.12 + 0.50 * jumps, 0.0, 0.76)
        seeds.append(_clip(params, bounds))
    return seeds


def mechanism_chain_search(
    evaluate,
    config,
    iterations: int,
    seed: int,
    results_dir: Path,
    init_samples: int = 12,
    candidate_count: int = 96,
    archive_size: int = 24,
    oracle_batch_size: int = 1,
    parallel_workers: int = 1,
    parallel_config=None,
    parallel_backend: str | None = None,
    parallel_workdir: str | Path | None = None,
) -> None:
    """Search only inside the explicit panel-hinge mechanism grammar."""
    rng = np.random.default_rng(seed)
    bounds = mechanism_chain_bounds(config)
    low = np.asarray([b[0] for b in bounds], dtype=float)
    high = np.asarray([b[1] for b in bounds], dtype=float)
    span = np.maximum(high - low, 1e-12)
    layout = build_mechanism_chain_layout(config)

    (results_dir / "mechanism_layout.json").write_text(
        json.dumps(
            {
                "hinge_centers": list(layout.hinge_centers),
                "panel_count": layout.panel_count,
                "roles_x": layout.roles_x.tolist(),
                "panel_id_x": layout.panel_id_x.tolist(),
                "role_names": ROLE_NAMES,
                "note": "First obtuse angle is an explicit hinge inferred from the target slope jump.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    seeds = mechanism_chain_seed_params(config, variants=max(init_samples, 4))
    archive: list[dict] = []
    best: dict | None = None
    best_key: tuple[float, float, float] | None = None
    history_path = results_dir / "history.csv"
    eval_count = 0
    batch_id = 0

    while eval_count < iterations:
        batch_id += 1
        batch_size = min(max(int(oracle_batch_size), 1), iterations - eval_count)
        candidates: list[tuple[np.ndarray, str]] = []
        for _ in range(batch_size):
            next_index = eval_count + len(candidates) + 1
            if next_index <= len(seeds):
                candidates.append((seeds[next_index - 1], "target_chain_seed"))
            else:
                candidates.append(
                    (
                        _sample_mechanism_candidate(
                            rng,
                            archive,
                            low,
                            high,
                            span,
                            next_index,
                            iterations,
                            candidate_count,
                            layout,
                        ),
                        "mechanism_mutation",
                    )
                )

        rows = _evaluate_mechanism_batch(
            evaluate,
            candidates,
            parallel_workers=parallel_workers,
            parallel_config=parallel_config,
            parallel_backend=parallel_backend,
            parallel_workdir=parallel_workdir or results_dir / "work",
            batch_id=batch_id,
        )

        for params, source, result, elapsed_s, error in rows:
            eval_count += 1
            if error:
                result = {
                    "shape_error": 10.0,
                    "reward": -10.0,
                    "roughness": 0.0,
                    "max_strain": 0.0,
                    "B_magnitude": float(config.magnetics.B[2]),
                    "invalid_reason": "mechanism_eval_exception",
                    "eval_error": error,
                }
            result["design_params"] = np.asarray(params, dtype=float)
            result["mechanism_source"] = source
            _attach_chain_angle_metrics(result, layout)
            mechanism_invalid = _mechanism_invalid_reason(result, config)
            if mechanism_invalid:
                result["invalid_reason"] = mechanism_invalid
                result["reward"] = -10.0
                result["shape_error"] = 10.0

            key = _mechanism_selection_key(result)
            if not result.get("invalid_reason") and (best is None or best_key is None or key < best_key):
                best = result
                best_key = key
                save_best_design(results_dir, best)

            if not result.get("invalid_reason"):
                archive.append(result)
                archive = sorted(archive, key=_mechanism_selection_key)[:archive_size]

            _append_mechanism_history(history_path, eval_count, result, best, source, elapsed_s)
            print(
                f"[mechanism_chain] {eval_count}/{iterations} "
                f"source={source} shape_error={float(result['shape_error']):.6f} "
                f"first_angle={float(result.get('first_hinge_angle_error', np.nan)):.4f} "
                f"mean_angle={float(result.get('mean_hinge_angle_error', np.nan)):.4f} "
                f"panel_angle={float(result.get('mean_panel_angle_error', np.nan)):.4f} "
                f"best={float(best['shape_error']) if best else float('nan'):.6f} "
                f"invalid={result.get('invalid_reason', '')} "
                f"eval_time={elapsed_s:.2f}s",
                flush=True,
            )

    if best is not None:
        save_best_design(results_dir, best)


def _evaluate_mechanism_batch(
    evaluate,
    candidates: list[tuple[np.ndarray, str]],
    parallel_workers: int,
    parallel_config,
    parallel_backend: str | None,
    parallel_workdir: str | Path,
    batch_id: int,
) -> list[tuple[np.ndarray, str, dict, float, str]]:
    if parallel_workers <= 1 or len(candidates) <= 1 or parallel_config is None or parallel_backend is None:
        rows = []
        for params, source in candidates:
            start = time.time()
            try:
                rows.append((params, source, evaluate(params), time.time() - start, ""))
            except Exception:
                rows.append((params, source, {}, time.time() - start, traceback.format_exc()))
        return rows

    from .evaluator import MagneticSheetEvaluator

    max_workers = min(int(parallel_workers), len(candidates))
    base_workdir = Path(parallel_workdir)
    futures = {}
    rows_by_index: dict[int, tuple[np.ndarray, str, dict, float, str]] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as executor:
        for idx, (params, source) in enumerate(candidates, start=1):
            task_workdir = base_workdir / f"mechanism_parallel_batch_{batch_id:05d}" / f"eval_{idx:02d}"
            future = executor.submit(
                _parallel_mechanism_evaluate_one,
                parallel_config,
                parallel_backend,
                str(task_workdir),
                np.asarray(params, dtype=float),
            )
            futures[future] = (idx, params, source)
        for future in concurrent.futures.as_completed(futures):
            idx, params, source = futures[future]
            try:
                result, elapsed_s, error = future.result()
            except Exception:
                result, elapsed_s, error = {}, 0.0, traceback.format_exc()
            rows_by_index[idx] = (params, source, result, float(elapsed_s), error)
    return [rows_by_index[idx] for idx in sorted(rows_by_index)]


def _parallel_mechanism_evaluate_one(config, backend: str, workdir: str, params: np.ndarray) -> tuple[dict, float, str]:
    from .evaluator import MagneticSheetEvaluator

    start = time.time()
    try:
        evaluator = MagneticSheetEvaluator(config, backend=backend, workdir=workdir)
        result = evaluator.evaluate(np.asarray(params, dtype=float))
        return result, time.time() - start, ""
    except Exception:
        return {}, time.time() - start, traceback.format_exc()


def _neighbor_panel_alpha(panel_alpha: np.ndarray, panel_id: int) -> float:
    left = int(np.clip(panel_id, 0, panel_alpha.size - 1))
    right = int(np.clip(panel_id + 1, 0, panel_alpha.size - 1))
    return float(0.5 * (panel_alpha[left] + panel_alpha[right]))


def _transition_alpha(panel_alpha: np.ndarray, panel_id_x: np.ndarray, x: int) -> float:
    panel_id = int(np.clip(panel_id_x[x], 0, panel_alpha.size - 1))
    neighbor = int(np.clip(panel_id + 1, 0, panel_alpha.size - 1))
    return float(0.7 * panel_alpha[panel_id] + 0.3 * panel_alpha[neighbor])


def _attach_chain_angle_metrics(result: dict, layout: MechanismChainLayout) -> None:
    if "final_positions" not in result or "material" not in result:
        result["mean_hinge_angle_error"] = float("inf")
        result["first_hinge_angle_error"] = float("inf")
        result["worst_hinge_angle_error"] = float("inf")
        result["mean_panel_angle_error"] = float("inf")
        return
    final = np.asarray(result["final_positions"], dtype=float)
    material = np.asarray(result["material"]) > 0
    actual_panel_angles = _panel_angles_from_positions(final, material, layout)
    target_panel_angles = _target_panel_angles(layout)
    hinge_actual = []
    hinge_target = []
    hinge_errors = []
    for center in layout.hinge_centers:
        left_panel, right_panel = _hinge_neighbor_panels(layout, center)
        actual_turn = _angle_delta(actual_panel_angles[right_panel], actual_panel_angles[left_panel])
        target_turn = _angle_delta(target_panel_angles[right_panel], target_panel_angles[left_panel])
        hinge_actual.append(actual_turn)
        hinge_target.append(target_turn)
        hinge_errors.append(abs(_angle_delta(actual_turn, target_turn)))
    errors = np.asarray(hinge_errors, dtype=float)
    result["actual_panel_angles"] = actual_panel_angles
    result["target_panel_angles"] = target_panel_angles
    result["actual_hinge_turns"] = np.asarray(hinge_actual, dtype=float)
    result["target_hinge_turns"] = np.asarray(hinge_target, dtype=float)
    result["hinge_angle_errors"] = errors
    result["mean_hinge_angle_error"] = float(np.mean(errors)) if errors.size else 0.0
    result["first_hinge_angle_error"] = float(errors[0]) if errors.size else 0.0
    result["worst_hinge_angle_error"] = float(np.max(errors)) if errors.size else 0.0
    panel_errors = np.asarray(
        [
            abs(_angle_delta(actual_panel_angles[idx], target_panel_angles[idx]))
            for idx in range(min(actual_panel_angles.size, target_panel_angles.size))
        ],
        dtype=float,
    )
    result["mean_panel_angle_error"] = float(np.mean(panel_errors)) if panel_errors.size else 0.0


def _panel_angles_from_positions(final_positions: np.ndarray, material: np.ndarray, layout: MechanismChainLayout) -> np.ndarray:
    centerline = np.full((final_positions.shape[0], 2), np.nan, dtype=float)
    for x in range(final_positions.shape[0]):
        active = material[x]
        if np.any(active):
            pts = final_positions[x][active]
            centerline[x, 0] = float(np.mean(pts[:, 0]))
            centerline[x, 1] = float(np.mean(pts[:, 2]))
    panel_angles = np.zeros(layout.panel_count, dtype=float)
    for panel_id in range(layout.panel_count):
        xs = np.where((layout.panel_id_x == panel_id) & (layout.roles_x != ROLE_HINGE))[0]
        xs = xs[np.isfinite(centerline[xs, 0])]
        if xs.size < 2:
            panel_angles[panel_id] = 0.0
            continue
        start = centerline[xs[0]]
        end = centerline[xs[-1]]
        panel_angles[panel_id] = float(np.arctan2(end[1] - start[1], end[0] - start[0]))
    return panel_angles


def _target_panel_angles(layout: MechanismChainLayout) -> np.ndarray:
    panel_angles = np.zeros(layout.panel_count, dtype=float)
    for panel_id in range(layout.panel_count):
        mask = (layout.panel_id_x == panel_id) & (layout.roles_x != ROLE_HINGE)
        panel_angles[panel_id] = float(np.mean(layout.target_angle[mask])) if np.any(mask) else 0.0
    return panel_angles


def _hinge_neighbor_panels(layout: MechanismChainLayout, center: int) -> tuple[int, int]:
    left_indices = np.where((np.arange(layout.panel_id_x.size) < center) & (layout.roles_x != ROLE_HINGE))[0]
    right_indices = np.where((np.arange(layout.panel_id_x.size) > center) & (layout.roles_x != ROLE_HINGE))[0]
    left = int(layout.panel_id_x[left_indices[-1]]) if left_indices.size else 0
    right = int(layout.panel_id_x[right_indices[0]]) if right_indices.size else min(left + 1, layout.panel_count - 1)
    return int(np.clip(left, 0, layout.panel_count - 1)), int(np.clip(right, 0, layout.panel_count - 1))


def _angle_delta(a: float, b: float) -> float:
    return float(np.arctan2(np.sin(a - b), np.cos(a - b)))


def _mechanism_selection_key(result: dict) -> tuple[float, float, float, float, float]:
    if result.get("invalid_reason"):
        return (float("inf"), float("inf"), float("inf"), float("inf"), float("inf"))
    first = float(result.get("first_hinge_angle_error", float("inf")))
    mean = float(result.get("mean_hinge_angle_error", float("inf")))
    worst = float(result.get("worst_hinge_angle_error", float("inf")))
    shape = float(result.get("shape_error", float("inf")))
    fold_is_clear = first <= 0.08 and mean <= 0.28 and worst <= 0.58
    if fold_is_clear:
        # Once the crease-chain is mechanically clear enough, compare designs
        # by geometric fit. This avoids selecting an over-folded shape merely
        # because one angle is numerically perfect.
        return (0.0, shape, worst, first, mean)
    # Before the mechanism is clear, prioritize crease-chain plausibility.
    return (1.0, worst, first, mean, shape)


def _apply_hinge_release(material: np.ndarray, layout: MechanismChainLayout, hinge_release: np.ndarray, config) -> None:
    if not bool(getattr(config.optimization, "mechanism_chain_allow_holes", True)):
        return
    if material.shape[1] < 3:
        return
    center_y = material.shape[1] // 2
    for idx, center in enumerate(layout.hinge_centers):
        release = float(hinge_release[idx]) if idx < hinge_release.size else 0.0
        if release < 0.68:
            continue
        width = 1 if release < 0.86 else 2
        for x in range(max(0, center - width), min(config.nx, center + width + 1)):
            # Leave side rails connected; remove only center material in the
            # hinge band. This is a mechanism grammar, not a reward penalty.
            material[x, center_y, :] = 0


def _hinge_jump_strength(layout: MechanismChainLayout) -> np.ndarray:
    if not layout.hinge_centers:
        return np.zeros(0, dtype=float)
    jumps = np.abs(np.diff(layout.target_angle, prepend=layout.target_angle[0]))
    values = np.asarray([jumps[c] for c in layout.hinge_centers], dtype=float)
    scale = float(np.max(values)) if values.size else 0.0
    return values / scale if scale > 1e-12 else np.zeros_like(values)


def _hinge_jump_strength_from_layout(layout: MechanismChainLayout) -> np.ndarray:
    if not layout.hinge_centers:
        return np.zeros(0, dtype=float)
    jumps = np.abs(np.diff(layout.target_angle, prepend=layout.target_angle[0]))
    values = np.asarray([jumps[c] for c in layout.hinge_centers], dtype=float)
    scale = float(np.max(values)) if values.size else 0.0
    return values / scale if scale > 1e-12 else np.zeros_like(values)


def _sample_mechanism_candidate(
    rng: np.random.Generator,
    archive: list[dict],
    low: np.ndarray,
    high: np.ndarray,
    span: np.ndarray,
    iteration: int,
    iterations: int,
    candidate_count: int,
    layout: MechanismChainLayout | None = None,
) -> np.ndarray:
    if layout is not None and (not archive or rng.random() < 0.50):
        return _sample_target_chain_candidate(rng, low, high, layout)
    if not archive:
        return rng.uniform(low, high)
    elite_count = min(len(archive), max(3, int(np.sqrt(max(candidate_count, 1)))))
    elite = archive[:elite_count]
    parent = elite[int(rng.integers(0, elite_count))]
    base = np.asarray(parent["design_params"], dtype=float)
    progress = iteration / max(iterations, 1)
    sigma = (0.18 - 0.10 * progress) * span
    if rng.random() < 0.12:
        # Occasional mechanism-level restart, still inside the grammar.
        if layout is not None:
            return _sample_target_chain_candidate(rng, low, high, layout)
        return rng.uniform(low, high)
    proposal = base + rng.normal(0.0, sigma)
    return np.clip(proposal, low, high)


def _sample_target_chain_candidate(
    rng: np.random.Generator,
    low: np.ndarray,
    high: np.ndarray,
    layout: MechanismChainLayout,
) -> np.ndarray:
    """Draw a candidate from the target panel-chain manifold.

    This is a mechanism prior rather than a reward penalty: the candidate is
    still free to vary, but it varies around the low-dimensional crease-chain
    implied by the desired shape instead of sampling arbitrary wrapped panel
    magnetization angles.
    """
    panel_angles = _target_panel_angles(layout)
    hinge_jumps = _hinge_jump_strength_from_layout(layout)
    panel_count = layout.panel_count
    params = np.zeros_like(low)
    target_sign = np.sign(panel_angles)
    if rng.random() < 0.42:
        level = float(rng.uniform(0.75, 1.45))
        sign = 1.0 if rng.random() < 0.82 else -1.0
        params[:panel_count] = sign * level * target_sign + rng.normal(0.0, 0.08, size=panel_count)
    else:
        gain = float(rng.uniform(0.65, 2.25))
        sign = 1.0 if rng.random() < 0.78 else -1.0
        offset = float(rng.normal(0.0, 0.12))
        local = rng.normal(0.0, 0.12, size=panel_count)
        params[:panel_count] = sign * gain * panel_angles + offset + local
    activity_base = 0.42 + 0.42 * np.abs(np.sin(params[:panel_count]))
    params[panel_count : 2 * panel_count] = np.clip(
        activity_base + rng.normal(0.0, 0.08, size=panel_count),
        0.18,
        1.0,
    )
    if high.size > 2 * panel_count:
        release = 0.18 + 0.58 * hinge_jumps + rng.normal(0.0, 0.10, size=hinge_jumps.size)
        params[2 * panel_count :] = release
    return np.clip(params, low, high)


def _mechanism_invalid_reason(result: dict, config) -> str | None:
    if result.get("invalid_reason"):
        return str(result["invalid_reason"])
    material = np.asarray(result["material"]) > 0
    final = np.asarray(result["final_positions"], dtype=float)
    if final.shape[:3] != material.shape:
        return "mechanism_position_shape"
    if config.nz == 1 and config.target.kind in ("triangle_wave", "flat_then_triangle_wave"):
        for x in range(config.nx):
            active_y = [y for y in range(config.ny) if material[x, y, 0]]
            if len(active_y) < 2:
                continue
            final_y = [float(final[x, y, 0, 1]) for y in active_y]
            if any(final_y[idx] > final_y[idx + 1] for idx in range(len(final_y) - 1)):
                return "mechanism_cross_section_flip"
    return None


def _append_mechanism_history(path: Path, iteration: int, result: dict, best: dict | None, source: str, elapsed_s: float) -> None:
    needs_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if needs_header:
            writer.writerow(
                [
                    "iteration",
                    "source",
                    "shape_error",
                    "reward",
                    "best_shape_error",
                    "first_hinge_angle_error",
                    "mean_hinge_angle_error",
                    "worst_hinge_angle_error",
                    "mean_panel_angle_error",
                    "invalid_reason",
                    "B_magnitude",
                    "elapsed_s",
                    "actual_hinge_turns_json",
                    "target_hinge_turns_json",
                    "params_json",
                ]
            )
        writer.writerow(
            [
                iteration,
                source,
                result.get("shape_error"),
                result.get("reward"),
                best.get("shape_error") if best else "",
                result.get("first_hinge_angle_error", ""),
                result.get("mean_hinge_angle_error", ""),
                result.get("worst_hinge_angle_error", ""),
                result.get("mean_panel_angle_error", ""),
                result.get("invalid_reason", ""),
                result.get("B_magnitude", ""),
                elapsed_s,
                json.dumps(np.asarray(result.get("actual_hinge_turns", []), dtype=float).tolist()),
                json.dumps(np.asarray(result.get("target_hinge_turns", []), dtype=float).tolist()),
                json.dumps(np.asarray(result.get("design_params", []), dtype=float).tolist()),
            ]
        )


def _clip(params: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    out = np.asarray(params, dtype=float).copy()
    for idx, (lo, hi) in enumerate(bounds):
        out[idx] = np.clip(out[idx], lo, hi)
    return out

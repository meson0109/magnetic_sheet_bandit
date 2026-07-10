from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .bandit import save_best_design
from .target import make_target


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
    bounds += [(-np.pi, np.pi)] * layout.panel_count
    bounds += [(0.0, 1.0)] * layout.panel_count
    bounds += [(0.0, 1.0)] * len(layout.hinge_centers)
    return bounds


def build_mechanism_chain_layout(config) -> MechanismChainLayout:
    target_z = make_target(
        config.target.kind,
        config.nx,
        config.target.amplitude,
        periods=config.target.periods,
        phase=config.target.phase,
        flat_prefix_fraction=config.target.flat_prefix_fraction,
    )
    dx = max(float(config.geometry.voxel_size), 1e-12)
    target_angle = np.arctan(np.gradient(target_z, dx))
    hinge_centers = _infer_hinge_centers(config, target_angle)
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
    panel_angles = np.zeros(layout.panel_count, dtype=float)
    for panel_id in range(layout.panel_count):
        mask = layout.panel_id_x == panel_id
        if np.any(mask):
            panel_angles[panel_id] = float(np.mean(layout.target_angle[mask]))

    jumps = _hinge_jump_strength(layout)
    seeds: list[np.ndarray] = []
    signs = [1.0, -1.0]
    gains = [0.8, 1.15, 0.55, 1.45]
    for idx in range(max(1, int(variants))):
        sign = signs[idx % len(signs)]
        gain = gains[idx % len(gains)]
        params = np.zeros(len(bounds), dtype=float)
        params[: layout.panel_count] = sign * gain * np.clip(panel_angles, -np.pi, np.pi)
        params[layout.panel_count : 2 * layout.panel_count] = np.clip(
            0.35 + 0.55 * np.abs(np.sin(panel_angles)),
            0.12,
            1.0,
        )
        params[2 * layout.panel_count :] = np.clip(0.18 + 0.58 * jumps, 0.0, 0.82)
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
    history_path = results_dir / "history.csv"

    for iteration in range(1, iterations + 1):
        if iteration <= len(seeds):
            params = seeds[iteration - 1]
            source = "target_chain_seed"
        else:
            params = _sample_mechanism_candidate(rng, archive, low, high, span, iteration, iterations, candidate_count)
            source = "mechanism_mutation"

        result = evaluate(params)
        result["design_params"] = np.asarray(params, dtype=float)
        result["mechanism_source"] = source
        mechanism_invalid = _mechanism_invalid_reason(result, config)
        if mechanism_invalid:
            result["invalid_reason"] = mechanism_invalid
            result["reward"] = -10.0
            result["shape_error"] = 10.0

        score = float(result["shape_error"])
        if best is None or score < float(best["shape_error"]):
            best = result
            save_best_design(results_dir, best)

        if not result.get("invalid_reason"):
            archive.append(result)
            archive = sorted(archive, key=lambda item: float(item["shape_error"]))[:archive_size]

        _append_mechanism_history(history_path, iteration, result, best, source)
        print(
            f"[mechanism_chain] {iteration}/{iterations} "
            f"source={source} shape_error={float(result['shape_error']):.6f} "
            f"best={float(best['shape_error']):.6f} "
            f"invalid={result.get('invalid_reason', '')}",
            flush=True,
        )

    if best is not None:
        save_best_design(results_dir, best)


def _infer_hinge_centers(config, target_angle: np.ndarray) -> tuple[int, ...]:
    jumps = np.abs(np.diff(target_angle, prepend=target_angle[0]))
    centers: list[int] = []
    flat_count = int(round(config.nx * float(np.clip(config.target.flat_prefix_fraction, 0.0, 0.8))))
    if 1 <= flat_count < config.nx - 1:
        centers.append(flat_count)

    max_jump = float(np.nanmax(jumps)) if jumps.size else 0.0
    if max_jump > 1e-9:
        threshold = max(0.22 * max_jump, 0.08)
        for x in range(1, config.nx - 1):
            if jumps[x] >= threshold and jumps[x] >= jumps[x - 1] and jumps[x] >= jumps[x + 1]:
                centers.append(x)

    centers = sorted(set(int(np.clip(c, 1, config.nx - 2)) for c in centers))
    clustered: list[int] = []
    min_gap = max(3, int(round(config.nx / 24)))
    for c in centers:
        if not clustered or c - clustered[-1] >= min_gap:
            clustered.append(c)
        elif jumps[c] > jumps[clustered[-1]]:
            clustered[-1] = c
    return tuple(clustered)


def _neighbor_panel_alpha(panel_alpha: np.ndarray, panel_id: int) -> float:
    left = int(np.clip(panel_id, 0, panel_alpha.size - 1))
    right = int(np.clip(panel_id + 1, 0, panel_alpha.size - 1))
    return float(0.5 * (panel_alpha[left] + panel_alpha[right]))


def _transition_alpha(panel_alpha: np.ndarray, panel_id_x: np.ndarray, x: int) -> float:
    panel_id = int(np.clip(panel_id_x[x], 0, panel_alpha.size - 1))
    neighbor = int(np.clip(panel_id + 1, 0, panel_alpha.size - 1))
    return float(0.7 * panel_alpha[panel_id] + 0.3 * panel_alpha[neighbor])


def _apply_hinge_release(material: np.ndarray, layout: MechanismChainLayout, hinge_release: np.ndarray, config) -> None:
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


def _sample_mechanism_candidate(
    rng: np.random.Generator,
    archive: list[dict],
    low: np.ndarray,
    high: np.ndarray,
    span: np.ndarray,
    iteration: int,
    iterations: int,
    candidate_count: int,
) -> np.ndarray:
    if not archive:
        return rng.uniform(low, high)
    elite_count = min(len(archive), max(3, int(np.sqrt(max(candidate_count, 1)))))
    elite = archive[:elite_count]
    parent = elite[int(rng.integers(0, elite_count))]
    base = np.asarray(parent["design_params"], dtype=float)
    progress = iteration / max(iterations, 1)
    sigma = (0.28 - 0.18 * progress) * span
    if rng.random() < 0.18:
        # Occasional mechanism-level restart, still inside the grammar.
        return rng.uniform(low, high)
    proposal = base + rng.normal(0.0, sigma)
    return np.clip(proposal, low, high)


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


def _append_mechanism_history(path: Path, iteration: int, result: dict, best: dict | None, source: str) -> None:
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
                    "invalid_reason",
                    "B_magnitude",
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
                result.get("invalid_reason", ""),
                result.get("B_magnitude", ""),
                json.dumps(np.asarray(result.get("design_params", []), dtype=float).tolist()),
            ]
        )


def _clip(params: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    out = np.asarray(params, dtype=float).copy()
    for idx, (lo, hi) in enumerate(bounds):
        out[idx] = np.clip(out[idx], lo, hi)
    return out

from __future__ import annotations

import numpy as np


def compute_shape_error(z_sim: np.ndarray, z_target: np.ndarray, amplitude: float) -> float:
    z_sim_c = np.asarray(z_sim, dtype=float) - np.mean(z_sim)
    z_tar_c = np.asarray(z_target, dtype=float) - np.mean(z_target)
    rmse = np.sqrt(np.mean((z_sim_c - z_tar_c) ** 2))
    return float(rmse / max(float(abs(amplitude)), 1e-8))


def compute_position_error(final_positions: np.ndarray, target_positions: np.ndarray, material: np.ndarray, voxel_size: float) -> float:
    mask = np.asarray(material) > 0
    final = np.asarray(final_positions, dtype=float)[mask]
    target = np.asarray(target_positions, dtype=float)[mask]
    distances = np.linalg.norm(final - target, axis=1)
    # The legacy project computes positionMSE in millimeters, then normalizes
    # NN labels by twice the longest robot dimension. Use the same scale here
    # so the reward is comparable to the old triangleWave logs.
    normalizer = _legacy_position_normalizer(final_positions, voxel_size)
    return float(np.mean(distances) * 1e3 / normalizer)


def compute_voxel_position_error(
    final_positions: np.ndarray,
    target_positions: np.ndarray,
    material: np.ndarray,
    voxel_size: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return full-sheet pointwise 3D error.

    This metric keeps the one-to-one voxel identity: voxel (x, y, z) is compared
    with the target position of that same voxel. It prevents a single edge or an
    averaged z curve from hiding a flipped cross-section or a twisted sheet.
    """
    final = np.asarray(final_positions, dtype=float)
    target = np.asarray(target_positions, dtype=float)
    filled = np.asarray(material) > 0
    normalizer = _legacy_position_normalizer(final_positions, voxel_size)
    residual_vectors = target - final
    distances = np.linalg.norm(residual_vectors, axis=-1) * 1e3 / normalizer
    active_distances = distances[filled]
    if active_distances.size == 0:
        return float("inf"), np.full(final.shape[0], np.nan), residual_vectors

    profile = np.zeros(final.shape[0], dtype=float)
    for x_index in range(final.shape[0]):
        active = filled[x_index]
        profile[x_index] = float(np.mean(distances[x_index][active])) if np.any(active) else np.nan

    # Keep the scalar for ranking, but make it pointwise: average local point
    # error plus a modest max-section term so a twisted/torn segment cannot be
    # hidden by many easy points.
    mean_error = float(np.mean(active_distances))
    max_section_error = float(np.nanmax(profile)) if np.any(np.isfinite(profile)) else mean_error
    return mean_error + 0.35 * max_section_error, profile, residual_vectors


def compute_target_edge_position_error(
    final_positions: np.ndarray,
    target_positions: np.ndarray,
    material: np.ndarray,
    edge_y_index: int,
    voxel_size: float,
) -> tuple[float, np.ndarray]:
    """Return ordered target-edge point error and one local error per x.

    This is the main metric for shape-following tasks. It compares the same
    physical long-edge voxel at every x-index against its target point. Unlike
    whole-body mean position error, it cannot hide a bad bend or a curled tail
    behind many easy interior/panel voxels.
    """
    final = np.asarray(final_positions, dtype=float)
    target = np.asarray(target_positions, dtype=float)
    filled = np.asarray(material) > 0
    edge_y = int(np.clip(edge_y_index, 0, final.shape[1] - 1))
    normalizer = _legacy_position_normalizer(final_positions, voxel_size)

    profile = np.zeros(final.shape[0], dtype=float)
    for x_index in range(final.shape[0]):
        edge_active = filled[x_index, edge_y, :]
        if np.any(edge_active):
            edge_final = final[x_index, edge_y, edge_active]
            edge_target = target[x_index, edge_y, edge_active]
        else:
            active = filled[x_index]
            if not np.any(active):
                profile[x_index] = np.nan
                continue
            edge_final = final[x_index][active]
            edge_target = target[x_index][active]
        distances = np.linalg.norm(edge_final - edge_target, axis=-1)
        profile[x_index] = float(np.mean(distances) * 1e3 / normalizer)

    return float(np.nanmean(profile)), profile


def compute_position_error_profile(
    final_positions: np.ndarray,
    target_positions: np.ndarray,
    material: np.ndarray,
    voxel_size: float,
) -> np.ndarray:
    """Return one normalized position error per x cross-section."""
    final = np.asarray(final_positions, dtype=float)
    target = np.asarray(target_positions, dtype=float)
    filled = np.asarray(material) > 0
    normalizer = _legacy_position_normalizer(final_positions, voxel_size)
    distances = np.linalg.norm(final - target, axis=-1) * 1e3 / normalizer
    profile = np.zeros(final.shape[0], dtype=float)
    for x_index in range(final.shape[0]):
        active = filled[x_index]
        profile[x_index] = float(np.mean(distances[x_index][active])) if np.any(active) else np.nan
    return profile


def compute_signed_target_edge_residual(final_positions: np.ndarray, target_positions: np.ndarray, edge_y_index: int) -> np.ndarray:
    """Positive residual means the target edge should move upward in z."""
    final = np.asarray(final_positions, dtype=float)
    target = np.asarray(target_positions, dtype=float)
    edge_y = int(np.clip(edge_y_index, 0, final.shape[1] - 1))
    return target[:, edge_y, 0, 2] - final[:, edge_y, 0, 2]


def compute_slope_mismatch(z_sim: np.ndarray, z_target: np.ndarray, amplitude: float) -> float:
    """Penalize slope mismatch instead of slope itself, preserving target bends."""
    sim = np.asarray(z_sim, dtype=float)
    target = np.asarray(z_target, dtype=float)
    if sim.shape != target.shape or sim.size < 2:
        return 0.0
    scale = max(float(abs(amplitude)), 1e-8)
    return float(np.sqrt(np.mean((np.diff(sim) - np.diff(target)) ** 2)) / scale)


def compute_curvature_mismatch(z_sim: np.ndarray, z_target: np.ndarray, amplitude: float) -> float:
    """Penalize curvature mismatch, not absolute curvature."""
    sim = np.asarray(z_sim, dtype=float)
    target = np.asarray(z_target, dtype=float)
    if sim.shape != target.shape or sim.size < 3:
        return 0.0
    scale = max(float(abs(amplitude)), 1e-8)
    return float(np.sqrt(np.mean((np.diff(sim, n=2) - np.diff(target, n=2)) ** 2)) / scale)


def _legacy_position_normalizer(positions: np.ndarray, voxel_size: float) -> float:
    longest_dim_mm = max(np.asarray(positions).shape[:3]) * float(voxel_size) * 1e3
    return max(2.0 * longest_dim_mm, 1e-12)


def compute_reward(
    shape_error: float,
    roughness: float,
    strain_penalty: float,
    w_shape: float = 1.0,
    w_rough: float = 0.01,
    w_strain: float = 0.0,
) -> float:
    return float(-w_shape * shape_error - w_rough * roughness - w_strain * strain_penalty)

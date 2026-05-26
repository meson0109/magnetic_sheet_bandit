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

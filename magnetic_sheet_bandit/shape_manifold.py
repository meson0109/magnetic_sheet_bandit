from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .target import make_target


@dataclass(frozen=True)
class ShapeManifoldDescriptor:
    """Low-dimensional geometric descriptor of a high-dimensional target.

    This is the project's current "manifold" layer: a dense target point cloud
    is compressed to tangent angles, curvature/slope-jump signals, and a small
    set of feature points. The optimizer should act on this descriptor rather
    than directly treating every voxel as an unrelated degree of freedom.

    References are listed in REFERENCES.md, especially principal curves,
    latent-space metamaterial design, and explicit moving morphable components.
    """

    target_z: np.ndarray
    tangent_angle: np.ndarray
    curvature: np.ndarray
    slope_jump: np.ndarray
    feature_points: tuple[int, ...]


def extract_shape_manifold(config) -> ShapeManifoldDescriptor:
    """Extract a feature-level manifold descriptor from the target shape."""
    target_z = make_target(
        config.target.kind,
        config.nx,
        config.target.amplitude,
        periods=config.target.periods,
        phase=config.target.phase,
        flat_prefix_fraction=config.target.flat_prefix_fraction,
    )
    dx = max(float(config.geometry.voxel_size), 1e-12)
    tangent_angle = np.arctan(np.gradient(target_z, dx))
    curvature = np.gradient(tangent_angle, dx)
    slope_jump = np.r_[0.0, np.abs(np.diff(tangent_angle))]
    feature_points = _feature_points_from_jumps(config, slope_jump)
    return ShapeManifoldDescriptor(
        target_z=target_z,
        tangent_angle=tangent_angle,
        curvature=curvature,
        slope_jump=slope_jump,
        feature_points=feature_points,
    )


def _feature_points_from_jumps(config, slope_jump: np.ndarray) -> tuple[int, ...]:
    centers: list[int] = []
    flat_count = int(round(config.nx * float(np.clip(config.target.flat_prefix_fraction, 0.0, 0.8))))
    if 1 <= flat_count < config.nx - 1:
        centers.append(flat_count)

    max_jump = float(np.nanmax(slope_jump)) if slope_jump.size else 0.0
    if max_jump > 1e-9:
        threshold = max(0.22 * max_jump, 0.08)
        for x in range(1, config.nx - 1):
            if slope_jump[x] >= threshold and slope_jump[x] >= slope_jump[x - 1] and slope_jump[x] >= slope_jump[x + 1]:
                centers.append(x)

    centers = sorted(set(int(np.clip(c, 1, config.nx - 2)) for c in centers))
    return _cluster_feature_points(centers, slope_jump, min_gap=max(3, int(round(config.nx / 24))))


def _cluster_feature_points(centers: list[int], score: np.ndarray, min_gap: int) -> tuple[int, ...]:
    clustered: list[int] = []
    for center in centers:
        if not clustered or center - clustered[-1] >= min_gap:
            clustered.append(center)
        elif score[center] > score[clustered[-1]]:
            clustered[-1] = center
    return tuple(clustered)

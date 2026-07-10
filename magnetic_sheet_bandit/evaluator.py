from __future__ import annotations

from dataclasses import asdict
from dataclasses import replace
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

from .config import ExperimentConfig
from .geometry import build_sheet_geometry, extract_target_edge, voxel_positions
from .legacy_voxelyze import LegacyVoxelyzeEvaluator
from .magnetization import compute_magnetization_roughness, decode_design_with_strength
from .reward import (
    compute_curvature_mismatch,
    compute_position_error,
    compute_position_error_profile,
    compute_reward,
    compute_shape_error,
    compute_signed_target_edge_residual,
    compute_slope_mismatch,
    compute_target_edge_position_error,
    compute_voxel_position_error,
)
from .target import make_legacy_shape_positions, make_target
from .voxelyze_runner import VoxelyzeRunner


class MagneticSheetEvaluator:
    """Unified evaluate(params) interface for optimization loops."""

    def __init__(self, config: ExperimentConfig, backend: str = "mock", workdir: str | Path = "results/work") -> None:
        self.config = config
        self.backend = backend
        self.workdir = Path(workdir)
        self.runner = VoxelyzeRunner()
        self._legacy_voxelyze = None
        self._eval_counter = 0

    def evaluate(self, params: np.ndarray) -> dict[str, Any]:
        params = np.asarray(params, dtype=float)
        config = self._config_for_params(params)
        design_params = self._design_params(params)
        occupancy = build_sheet_geometry(config.nx, config.ny, config.nz)
        initial_positions = voxel_positions(occupancy, config.geometry.voxel_size)
        material, M_dirs, M_strength = decode_design_with_strength(design_params, config)
        z_target = make_target(
            kind=config.target.kind,
            nx=config.nx,
            amplitude=config.target.amplitude,
            periods=config.target.periods,
            phase=config.target.phase,
            flat_prefix_fraction=config.target.flat_prefix_fraction,
        )
        target_positions = self._target_positions(initial_positions, z_target, config)
        z_target = target_positions[:, config.target.edge_y_index, 0, 2].copy()

        invalid_reason = validate_material(material, config)
        if invalid_reason is not None:
            return self._invalid_result(
                params,
                initial_positions,
                z_target,
                target_positions,
                material,
                M_dirs,
                invalid_reason,
                config,
                M_strength,
            )

        if self.backend == "mock":
            final_positions = self._mock_deformation(initial_positions, M_dirs, material, M_strength)
        elif self.backend == "voxelyze":
            try:
                final_positions = self._voxelyze_deformation(initial_positions, M_dirs, material, M_strength, config)
            except subprocess.TimeoutExpired:
                return self._invalid_result(
                    params,
                    initial_positions,
                    z_target,
                    target_positions,
                    material,
                    M_dirs,
                    "voxelyze_timeout",
                    config,
                    M_strength,
                )
            except RuntimeError as exc:
                return self._invalid_result(
                    params,
                    initial_positions,
                    z_target,
                    target_positions,
                    material,
                    M_dirs,
                    f"voxelyze_failed:{str(exc).splitlines()[0][:80]}",
                    config,
                    M_strength,
                )
        else:
            raise ValueError(f"Unknown backend: {self.backend}")

        invalid_reason = validate_final_connectivity(final_positions, material, config)
        if invalid_reason is not None:
            return self._invalid_result(
                params,
                initial_positions,
                z_target,
                target_positions,
                material,
                M_dirs,
                invalid_reason,
                config,
                M_strength,
            )

        edge = extract_target_edge(final_positions, config.target.edge_y_index)
        z_sim = edge[:, 2]

        target_edge_error_profile = None
        point_residual_vectors = target_positions - final_positions
        signed_edge_residual = compute_signed_target_edge_residual(
            final_positions,
            target_positions,
            config.target.edge_y_index,
        )

        if config.reward.shape_metric == "legacy_position":
            shape_error = compute_position_error(final_positions, target_positions, material, config.geometry.voxel_size)
            position_error_profile = compute_position_error_profile(
                final_positions,
                target_positions,
                material,
                config.geometry.voxel_size,
            )
            if config.reward.segment_balance_weight > 0.0:
                shape_error += config.reward.segment_balance_weight * float(np.nanmax(position_error_profile))
        elif config.reward.shape_metric == "target_edge_position":
            shape_error, target_edge_error_profile = compute_target_edge_position_error(
                final_positions,
                target_positions,
                material,
                config.target.edge_y_index,
                config.geometry.voxel_size,
            )
            position_error_profile = target_edge_error_profile
        elif config.reward.shape_metric == "voxel_position":
            shape_error, position_error_profile, point_residual_vectors = compute_voxel_position_error(
                final_positions,
                target_positions,
                material,
                config.geometry.voxel_size,
            )
        else:
            shape_error = compute_shape_error(z_sim, z_target, config.target.amplitude)
            position_error_profile = None
        slope_mismatch = compute_slope_mismatch(z_sim, z_target, config.target.amplitude)
        curvature_mismatch = compute_curvature_mismatch(z_sim, z_target, config.target.amplitude)
        shape_error += config.reward.slope_mismatch_weight * slope_mismatch
        shape_error += config.reward.curvature_mismatch_weight * curvature_mismatch
        roughness = compute_magnetization_roughness(M_dirs * M_strength[..., None])
        strain_penalty = 0.0
        reward = compute_reward(
            shape_error,
            roughness,
            strain_penalty,
            w_shape=config.reward.w_shape,
            w_rough=config.reward.w_rough,
            w_strain=config.reward.w_strain,
        )

        return {
            "reward": reward,
            "shape_error": shape_error,
            "slope_mismatch": slope_mismatch,
            "curvature_mismatch": curvature_mismatch,
            "roughness": roughness,
            "strain_penalty": strain_penalty,
            "max_strain": 0.0,
            "params": params,
            "design_params": design_params,
            "B_magnitude": float(config.magnetics.B[2]),
            "final_positions": final_positions,
            "initial_positions": initial_positions,
            "edge_z": z_sim,
            "target_z": z_target,
            "target_positions": target_positions,
            "position_error_profile": position_error_profile,
            "target_edge_error_profile": target_edge_error_profile,
            "signed_edge_residual": signed_edge_residual,
            "point_residual_vectors": point_residual_vectors,
            "magnetization_vectors": M_dirs,
            "magnetization_strength": M_strength,
            "material": material,
            "invalid_reason": None,
            "config": asdict(config),
        }

    def _config_for_params(self, params: np.ndarray) -> ExperimentConfig:
        if not self.config.optimization.optimize_B_magnitude:
            return self.config
        b_value = float(params[-1])
        return replace(self.config, magnetics=replace(self.config.magnetics, B=(0.0, 0.0, b_value)))

    def _design_params(self, params: np.ndarray) -> np.ndarray:
        if self.config.optimization.optimize_B_magnitude:
            return np.asarray(params[:-1], dtype=float)
        return np.asarray(params, dtype=float)

    def _invalid_result(
        self,
        params: np.ndarray,
        initial_positions: np.ndarray,
        z_target: np.ndarray,
        target_positions: np.ndarray,
        material: np.ndarray,
        M_dirs: np.ndarray,
        invalid_reason: str,
        config: ExperimentConfig,
        M_strength: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if M_strength is None:
            M_strength = np.ones_like(material, dtype=float)
        edge = extract_target_edge(initial_positions, config.target.edge_y_index)
        return {
            "reward": -10.0,
            "shape_error": 10.0,
            "slope_mismatch": 0.0,
            "curvature_mismatch": 0.0,
            "roughness": compute_magnetization_roughness(M_dirs * M_strength[..., None]),
            "strain_penalty": 0.0,
            "max_strain": 0.0,
            "params": np.asarray(params, dtype=float),
            "design_params": self._design_params(params),
            "B_magnitude": float(config.magnetics.B[2]),
            "final_positions": initial_positions.copy(),
            "initial_positions": initial_positions,
            "edge_z": edge[:, 2],
            "target_z": z_target,
            "target_positions": target_positions,
            "position_error_profile": None,
            "target_edge_error_profile": None,
            "signed_edge_residual": np.zeros_like(z_target, dtype=float),
            "point_residual_vectors": target_positions - initial_positions,
            "magnetization_vectors": M_dirs,
            "magnetization_strength": M_strength,
            "material": material,
            "invalid_reason": invalid_reason,
            "config": asdict(config),
        }

    def _target_positions(self, initial_positions: np.ndarray, z_target: np.ndarray, config: ExperimentConfig) -> np.ndarray:
        if config.reward.shape_metric in ("legacy_position", "voxel_position"):
            return make_legacy_shape_positions(
                config.target.kind,
                config.nx,
                config.ny,
                config.nz,
                config.geometry.voxel_size,
                flat_prefix_fraction=config.target.flat_prefix_fraction,
            )
        target_positions = initial_positions.copy()
        target_positions[:, :, :, 2] = z_target[:, None, None]
        return target_positions

    def _mock_deformation(
        self,
        initial_positions: np.ndarray,
        M_dirs: np.ndarray,
        material: np.ndarray,
        M_strength: np.ndarray,
    ) -> np.ndarray:
        """Fast placeholder model used only to debug the optimization loop."""
        final_positions = initial_positions.copy()
        nx, ny, nz, _ = M_dirs.shape

        # A simple surrogate: external B is +z, so in-plane mx/my create bending.
        # This is not physical Voxelyze simulation; it just makes reward non-trivial.
        weighted = M_dirs[:, :, :, 0] * material * M_strength
        denom = np.maximum(material.sum(axis=(1, 2)), 1)
        column_signal = weighted.sum(axis=(1, 2)) / denom
        column_signal -= np.mean(column_signal)
        if np.max(np.abs(column_signal)) > 1e-12:
            column_signal /= np.max(np.abs(column_signal))

        s = np.linspace(0.0, 1.0, nx)
        clamp_ramp = s**1.5
        z_deflection = self.config.target.amplitude * clamp_ramp * column_signal
        for i in range(nx):
            final_positions[i, :, :, 2] += z_deflection[i]
        return final_positions

    def _voxelyze_deformation(
        self,
        initial_positions: np.ndarray,
        M_dirs: np.ndarray,
        material: np.ndarray,
        M_strength: np.ndarray,
        config: ExperimentConfig,
    ) -> np.ndarray:
        if not self.runner.check_available():
            raise FileNotFoundError("Voxelyze backend requested, but bin/voxelyze is missing.")

        if self._legacy_voxelyze is None or self._legacy_voxelyze.config.magnetics.B != config.magnetics.B:
            self._legacy_voxelyze = LegacyVoxelyzeEvaluator(
                config,
                workdir=self.workdir / f"voxelyze_run_B_{config.magnetics.B[2]:.3f}".replace(".", "p"),
                executable=self.runner.executable,
                run_name="banditTriangle",
            )

        self._eval_counter += 1
        return self._legacy_voxelyze.simulate(self._eval_counter, M_dirs, material, M_strength)


def validate_material(material: np.ndarray, config: ExperimentConfig) -> str | None:
    """Apply the legacy 2D sheet validity checks before an expensive simulation."""
    filled = np.asarray(material) > 0
    volume_ratio = float(np.mean(filled))
    if volume_ratio < config.optimization.min_volume_ratio:
        return f"volume_ratio<{config.optimization.min_volume_ratio:g}"
    if volume_ratio > config.optimization.max_volume_ratio:
        return f"volume_ratio>{config.optimization.max_volume_ratio:g}"

    if config.nz == 1:
        voxel_map = filled[:, :, 0]
        if not np.all(np.sum(voxel_map, axis=1)):
            return "missing_x_cross_section"
        if not np.all(np.sum(voxel_map, axis=0)):
            return "missing_y_coverage"

    sx, sy, sz = config.optimization.material_segment_size
    if sx <= 0 or sy <= 0 or sz <= 0:
        raise ValueError("material_segment_size must contain positive integers.")
    if config.optimization.parameterization == "articulated_width_hinge_panel":
        return None
    for x in range(0, config.nx, sx):
        for y in range(0, config.ny, sy):
            for z in range(0, config.nz, sz):
                segment = filled[x : x + sx, y : y + sy, z : z + sz]
                if not segment.size:
                    continue
                if float(np.mean(segment)) < config.optimization.min_volume_ratio:
                    return "segment_volume_ratio"
    return None


def validate_final_connectivity(final_positions: np.ndarray, material: np.ndarray, config: ExperimentConfig) -> str | None:
    """Reject numerically broken simulations where bonded neighbors separate too far.

    Material connectivity is checked before Voxelyze. This post-check catches
    either true solver blow-ups or parser/order mistakes: adjacent material
    voxels should not end up many voxel lengths apart.
    """
    filled = np.asarray(material) > 0
    final = np.asarray(final_positions, dtype=float)
    max_neighbor_distance = 8.0 * config.geometry.voxel_size
    nx, ny, nz = filled.shape
    for x in range(nx):
        for y in range(ny):
            for z in range(nz):
                if not filled[x, y, z]:
                    continue
                for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    xn, yn, zn = x + dx, y + dy, z + dz
                    if xn >= nx or yn >= ny or zn >= nz or not filled[xn, yn, zn]:
                        continue
                    distance = float(np.linalg.norm(final[x, y, z] - final[xn, yn, zn]))
                    if not np.isfinite(distance) or distance > max_neighbor_distance:
                        return "final_neighbor_separation"
    return None

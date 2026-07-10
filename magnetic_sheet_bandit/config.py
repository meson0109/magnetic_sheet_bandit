from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any


@dataclass
class GeometryConfig:
    nx: int = 15
    ny: int = 5
    nz: int = 1
    voxel_size: float = 1.0


@dataclass
class BoundaryConfig:
    fixed_x_index: int = 0


@dataclass
class MaterialConfig:
    young_modulus: float = 150_000.0
    poisson_ratio: float = 0.49
    density: float = 2400.0


@dataclass
class MagneticsConfig:
    B: tuple[float, float, float] = (0.0, 0.0, 0.03)
    C_mag: float = 1.0
    use_voxel_rotation: bool = False


@dataclass
class TargetConfig:
    kind: str = "sine"
    edge_y_index: int = 4
    amplitude: float = 1.0
    periods: int = 1
    phase: float = 0.0
    flat_prefix_fraction: float = 0.0


@dataclass
class RewardConfig:
    w_shape: float = 1.0
    w_rough: float = 0.01
    w_strain: float = 0.0
    allowed_strain: float = 0.3
    shape_metric: str = "target_edge_position"
    segment_balance_weight: float = 0.0
    slope_mismatch_weight: float = 0.0
    curvature_mismatch_weight: float = 0.0


@dataclass
class OptimizationConfig:
    parameterization: str = "fourier_10"
    bounds: list[tuple[float, float]] = field(default_factory=list)
    cppn_hidden_nodes: int = 8
    cppn_weight_bound: float = 2.0
    material_threshold: float = 0.0
    min_volume_ratio: float = 0.6
    max_volume_ratio: float = 1.0
    material_segment_size: tuple[int, int, int] = (3, 5, 1)
    preserve_sheet_frame: bool = False
    optimize_B_magnitude: bool = False
    B_magnitude_bounds: tuple[float, float] = (0.03, 0.09)
    B_magnitude_values: tuple[float, ...] = ()
    mechanism_chain_allow_holes: bool = True


@dataclass
class ExperimentConfig:
    geometry: GeometryConfig = field(default_factory=GeometryConfig)
    boundary: BoundaryConfig = field(default_factory=BoundaryConfig)
    material: MaterialConfig = field(default_factory=MaterialConfig)
    magnetics: MagneticsConfig = field(default_factory=MagneticsConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    reward: RewardConfig = field(default_factory=RewardConfig)
    optimization: OptimizationConfig = field(default_factory=OptimizationConfig)

    @property
    def nx(self) -> int:
        return self.geometry.nx

    @property
    def ny(self) -> int:
        return self.geometry.ny

    @property
    def nz(self) -> int:
        return self.geometry.nz


def _get(data: dict[str, Any], key: str) -> dict[str, Any]:
    value = data.get(key, {})
    if not isinstance(value, dict):
        raise ValueError(f"Config section {key!r} must be an object.")
    return value


def load_config(path: str | Path) -> ExperimentConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    opt = _get(raw, "optimization")
    bounds = [tuple(pair) for pair in opt.get("bounds", [])]
    parameterization = opt.get("parameterization", "fourier_10")
    hidden_nodes = int(opt.get("cppn_hidden_nodes", 8))
    weight_bound = float(opt.get("cppn_weight_bound", 2.0))
    if parameterization == "cppn" and not bounds:
        # Architecture: 5 inputs -> hidden_nodes -> 3 outputs.
        # +1 terms are biases for hidden and output layers.
        param_count = (5 + 1) * hidden_nodes + (hidden_nodes + 1) * 3
        bounds = [(-weight_bound, weight_bound)] * param_count
    if parameterization == "morph_cppn_segmented_2d" and not bounds:
        # Morphology CPPN: 5 inputs -> hidden_nodes -> 1 material output.
        morphology_params = (5 + 1) * hidden_nodes + (hidden_nodes + 1)
        segment_size = tuple(opt.get("material_segment_size", [3, 5, 1]))
        segment_count = 1
        for size, step in zip(
            (_get(raw, "geometry").get("nx", 15), _get(raw, "geometry").get("ny", 5), _get(raw, "geometry").get("nz", 1)),
            segment_size,
        ):
            segment_count *= (int(size) + int(step) - 1) // int(step)
        # Each magnetization segment stores a 2D theta sign and a continuous phi angle.
        bounds = [(-weight_bound, weight_bound)] * morphology_params
        bounds += [(-1.0, 1.0)] * segment_count
        bounds += [(0.0, 3.141592653589793)] * segment_count
    if parameterization in (
        "segmented_2d",
        "segmented_2d_hinge",
        "segmented_2d_hinge_guided",
        "fact_hinge_panel",
        "fact_smooth_hinge_panel",
        "fact_planar_passive_hinge_panel",
        "articulated_planar_hinge_panel",
        "articulated_width_hinge_panel",
        "articulated_width_mode_hinge_panel",
        "mechanism_chain_2d",
    ) and not bounds:
        segment_size = tuple(opt.get("material_segment_size", [3, 5, 1]))
        geom = _get(raw, "geometry")
        segment_count = 1
        for size, step in zip(
            (geom.get("nx", 15), geom.get("ny", 5), geom.get("nz", 1)),
            segment_size,
        ):
            segment_count *= (int(size) + int(step) - 1) // int(step)
        if parameterization == "mechanism_chain_2d":
            from .mechanism_chain import mechanism_chain_bounds

            temp_config = ExperimentConfig(
                geometry=GeometryConfig(**_get(raw, "geometry")),
                boundary=BoundaryConfig(**_get(raw, "boundary")),
                material=MaterialConfig(**_get(raw, "material")),
                magnetics=MagneticsConfig(
                    B=tuple(_get(raw, "magnetics").get("B", [0.0, 0.0, 0.03])),
                    C_mag=_get(raw, "magnetics").get("C_mag", 1.0),
                    use_voxel_rotation=_get(raw, "magnetics").get("use_voxel_rotation", False),
                ),
                target=TargetConfig(**_get(raw, "target")),
                reward=RewardConfig(**_get(raw, "reward")),
                optimization=OptimizationConfig(
                    parameterization=parameterization,
                    material_segment_size=segment_size,
                    mechanism_chain_allow_holes=bool(opt.get("mechanism_chain_allow_holes", True)),
                ),
            )
            bounds = mechanism_chain_bounds(temp_config)
        elif parameterization == "fact_smooth_hinge_panel":
            bounds = [(-3.141592653589793, 3.141592653589793)] * segment_count
            bounds += [(0.0, 3.141592653589793)] * segment_count
            bounds += [(0.0, 1.0)] * segment_count
        elif parameterization in (
            "fact_planar_passive_hinge_panel",
            "articulated_planar_hinge_panel",
            "articulated_width_hinge_panel",
            "articulated_width_mode_hinge_panel",
        ):
            # Planar passive FACT stores x-z magnetization angle, hinge
            # strength, and magnetic activity. Material and magnetization are
            # intentionally separated.
            bounds = [(-3.141592653589793, 3.141592653589793)] * segment_count
            bounds += [(0.0, 1.0)] * segment_count
            bounds += [(0.0, 1.0)] * segment_count
        else:
            bounds = [(-1.0, 1.0)] * segment_count
            bounds += [(0.0, 3.141592653589793)] * segment_count
        if parameterization == "segmented_2d_hinge":
            bounds += [(0.0, 0.6)] * segment_count
        if parameterization in ("segmented_2d_hinge_guided", "fact_hinge_panel"):
            target = _get(raw, "target")
            if parameterization == "fact_hinge_panel":
                hole_bounds = _fact_hinge_hole_bounds(
                    kind=target.get("kind", "triangle_wave"),
                    nx=int(geom.get("nx", 15)),
                    nz=int(geom.get("nz", 1)),
                    segment_size=segment_size,
                    amplitude=float(target.get("amplitude", 1.0)),
                    periods=int(target.get("periods", 1)),
                    phase=float(target.get("phase", 0.0)),
                    flat_prefix_fraction=float(target.get("flat_prefix_fraction", 0.0)),
                )
            else:
                hole_bounds = _guided_hole_bounds(
                    kind=target.get("kind", "triangle_wave"),
                    nx=int(geom.get("nx", 15)),
                    nz=int(geom.get("nz", 1)),
                    segment_size=segment_size,
                    amplitude=float(target.get("amplitude", 1.0)),
                    periods=int(target.get("periods", 1)),
                    phase=float(target.get("phase", 0.0)),
                    flat_prefix_fraction=float(target.get("flat_prefix_fraction", 0.0)),
                )
            bounds += [(0.0, upper) for upper in hole_bounds]

    if parameterization == "fact_hinge_panel" and not bounds:
        target = _get(raw, "target")
        geom = _get(raw, "geometry")
        segment_size = tuple(opt.get("material_segment_size", [1, 5, 1]))
        hole_bounds = _fact_hinge_hole_bounds(
                kind=target.get("kind", "triangle_wave"),
                nx=int(geom.get("nx", 15)),
                nz=int(geom.get("nz", 1)),
                segment_size=segment_size,
                amplitude=float(target.get("amplitude", 1.0)),
                periods=int(target.get("periods", 1)),
                phase=float(target.get("phase", 0.0)),
                flat_prefix_fraction=float(target.get("flat_prefix_fraction", 0.0)),
            )
        segment_count = len(hole_bounds)
        bounds = [(-1.0, 1.0)] * segment_count
        bounds += [(0.0, 3.141592653589793)] * segment_count
        bounds += [(0.0, upper) for upper in hole_bounds]

    optimize_B_magnitude = bool(opt.get("optimize_B_magnitude", False))
    B_magnitude_bounds = tuple(opt.get("B_magnitude_bounds", [0.03, 0.09]))
    B_magnitude_values = tuple(float(value) for value in opt.get("B_magnitude_values", []))
    if optimize_B_magnitude and not _bounds_include_B(bounds, parameterization):
        bounds += [(float(B_magnitude_bounds[0]), float(B_magnitude_bounds[1]))]

    return ExperimentConfig(
        geometry=GeometryConfig(**_get(raw, "geometry")),
        boundary=BoundaryConfig(**_get(raw, "boundary")),
        material=MaterialConfig(**_get(raw, "material")),
        magnetics=MagneticsConfig(
            B=tuple(_get(raw, "magnetics").get("B", [0.0, 0.0, 0.03])),
            C_mag=_get(raw, "magnetics").get("C_mag", 1.0),
            use_voxel_rotation=_get(raw, "magnetics").get("use_voxel_rotation", False),
        ),
        target=TargetConfig(**_get(raw, "target")),
        reward=RewardConfig(**_get(raw, "reward")),
        optimization=OptimizationConfig(
            parameterization=parameterization,
            bounds=bounds,
            cppn_hidden_nodes=hidden_nodes,
            cppn_weight_bound=weight_bound,
            material_threshold=float(opt.get("material_threshold", 0.0)),
            min_volume_ratio=float(opt.get("min_volume_ratio", 0.6)),
            max_volume_ratio=float(opt.get("max_volume_ratio", 1.0)),
            material_segment_size=tuple(opt.get("material_segment_size", [3, 5, 1])),
            preserve_sheet_frame=bool(opt.get("preserve_sheet_frame", False)),
            optimize_B_magnitude=optimize_B_magnitude,
            B_magnitude_bounds=(float(B_magnitude_bounds[0]), float(B_magnitude_bounds[1])),
            B_magnitude_values=B_magnitude_values,
            mechanism_chain_allow_holes=bool(opt.get("mechanism_chain_allow_holes", True)),
        ),
    )


def _bounds_include_B(bounds: list[tuple[float, float]], parameterization: str) -> bool:
    if not bounds:
        return False
    if parameterization in (
        "segmented_2d",
        "segmented_2d_hinge",
        "segmented_2d_hinge_guided",
        "fact_hinge_panel",
        "fact_smooth_hinge_panel",
        "fact_planar_passive_hinge_panel",
        "articulated_planar_hinge_panel",
        "articulated_width_hinge_panel",
        "articulated_width_mode_hinge_panel",
        "mechanism_chain_2d",
    ):
        return len(bounds) % 3 == 1
    return False


def default_config_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "sine_sheet_base.json"


def _guided_hole_bounds(
    kind: str,
    nx: int,
    nz: int,
    segment_size: tuple[int, int, int],
    amplitude: float,
    periods: int,
    phase: float,
    flat_prefix_fraction: float,
) -> list[float]:
    target_z = _target_z_for_guidance(kind, nx, amplitude, periods, phase, flat_prefix_fraction)
    curvature = np_abs_second_difference(target_z)
    sx, _sy, sz = segment_size
    segment_x = (nx + sx - 1) // sx
    segment_z = (nz + sz - 1) // sz
    scores = []
    for seg_x in range(segment_x):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, nx)
        scores.append(float(np_max(curvature[x0:x1])))
    max_score = max(scores) if scores else 0.0
    if max_score <= 1e-12:
        normalized = [0.0 for _ in scores]
    else:
        normalized = [score / max_score for score in scores]

    bounds_x = []
    for seg_x, score in enumerate(normalized):
        # Curvature gives a target-derived prior, while the low baseline keeps
        # smooth targets such as sine waves from being completely forbidden.
        upper = 0.12 + 0.48 * score
        if seg_x == 0:
            upper = min(upper, 0.2)
        if seg_x >= max(segment_x - 2, 0):
            upper = min(upper, 0.25)
        bounds_x.append(float(min(max(upper, 0.08), 0.6)))

    return [value for value in bounds_x for _ in range(segment_z)]


def _fact_hinge_hole_bounds(
    kind: str,
    nx: int,
    nz: int,
    segment_size: tuple[int, int, int],
    amplitude: float,
    periods: int,
    phase: float,
    flat_prefix_fraction: float,
) -> list[float]:
    """FACT-style prior: holes are mostly allowed only near target curvature peaks."""
    target_z = _target_z_for_guidance(kind, nx, amplitude, periods, phase, flat_prefix_fraction)
    curvature = np_abs_second_difference(target_z)
    sx, _sy, sz = segment_size
    segment_x = (nx + sx - 1) // sx
    segment_z = (nz + sz - 1) // sz
    flat_limit = int(round(nx * min(max(flat_prefix_fraction, 0.0), 0.8)))

    scores = []
    for seg_x in range(segment_x):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, nx)
        scores.append(float(np_max(curvature[x0:x1])))

    max_score = max(scores) if scores else 0.0
    if max_score <= 1e-12:
        normalized = [0.0 for _ in scores]
    else:
        normalized = [score / max_score for score in scores]

    bounds_x = []
    for seg_x, score in enumerate(normalized):
        x_center = seg_x * sx + 0.5 * sx
        in_prefix = x_center < flat_limit
        # Panels should remain almost intact; hinge candidates get real freedom.
        if in_prefix:
            upper = 0.0
        elif score >= 0.45:
            upper = 0.6
        elif score >= 0.15:
            upper = 0.25
        else:
            upper = 0.04
        bounds_x.append(float(upper))

    return [value for value in bounds_x for _ in range(segment_z)]


def _target_z_for_guidance(
    kind: str,
    nx: int,
    amplitude: float,
    periods: int,
    phase: float,
    flat_prefix_fraction: float,
) -> list[float]:
    if kind == "flat_then_triangle_wave":
        flat_count = int(round(nx * min(max(flat_prefix_fraction, 0.0), 0.8)))
        tail = _target_z_for_guidance("triangle_wave", max(nx - flat_count, 2), amplitude, periods, phase, 0.0)
        return [0.0] * flat_count + tail[: max(nx - flat_count, 0)]
    if kind == "triangle_wave":
        control_x = [0.0, 0.25, 0.75, 1.0]
        control_z = [0.0, -amplitude, amplitude, 0.0]
        return [_interp(i / max(nx - 1, 1), control_x, control_z) for i in range(nx)]
    if kind == "sine":
        import math

        return [amplitude * math.sin(2.0 * math.pi * periods * i / max(nx - 1, 1) + phase) for i in range(nx)]
    return [0.0 for _ in range(nx)]


def np_abs_second_difference(values: list[float]) -> list[float]:
    if len(values) < 3:
        return [0.0 for _ in values]
    out = [0.0 for _ in values]
    for i in range(1, len(values) - 1):
        out[i] = abs(values[i - 1] - 2.0 * values[i] + values[i + 1])
    out[0] = out[1]
    out[-1] = out[-2]
    return out


def np_max(values: list[float]) -> float:
    return max(values) if values else 0.0


def _interp(x: float, xs: list[float], ys: list[float]) -> float:
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            span = xs[i + 1] - xs[i]
            t = 0.0 if span == 0 else (x - xs[i]) / span
            return ys[i] * (1.0 - t) + ys[i + 1] * t
    return ys[-1]

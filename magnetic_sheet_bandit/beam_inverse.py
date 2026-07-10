from __future__ import annotations

import numpy as np

from .target import make_target


def generate_beam_inverse_warm_starts(config, bounds: list[tuple[float, float]], variants: int = 4) -> list[np.ndarray]:
    """Generate physics-guided seeds from the fixed target centerline.

    The articulated parameterizations store three fields per segment:
    planar magnetization angle, hinge/mechanism request, and magnetic activity.
    This initializer reads the target as a beam: slope gives panel rotation
    demand, curvature gives hinge/bending-moment demand, and both are mapped
    into bounded design parameters. Voxelyze still decides which sign/magnitude
    convention is actually useful.
    """
    segment_count = _infer_segment_count(bounds)
    if segment_count <= 0 or len(bounds) < 3 * segment_count:
        return []
    if not _is_planar_articulated_layout(bounds, segment_count):
        return []

    segment_size = tuple(config.optimization.material_segment_size)
    segment_shape = _segment_shape((config.nx, config.ny, config.nz), segment_size)
    if int(np.prod(segment_shape)) != segment_count:
        return []

    target_z = np.asarray(
        make_target(
            kind=config.target.kind,
            nx=config.nx,
            amplitude=config.target.amplitude,
            periods=config.target.periods,
            phase=config.target.phase,
            flat_prefix_fraction=config.target.flat_prefix_fraction,
        ),
        dtype=float,
    )
    if target_z.size != config.nx:
        return []

    dx = max(float(config.geometry.voxel_size), 1e-12)
    slope = np.gradient(target_z, dx)
    theta = np.arctan(slope)
    signed_curvature = np.gradient(theta, dx)
    bend_proxy = _smooth_1d(signed_curvature, passes=3)
    hinge_proxy = _smooth_1d(np.abs(signed_curvature), passes=2)

    # Triangle-wave targets are piecewise straight, so the hinge demand lives at
    # slope jumps. Keep that sharp signal but spread it over a finite hinge band.
    slope_jump = np.r_[0.0, np.abs(np.diff(theta))]
    hinge_proxy = np.maximum(hinge_proxy, _smooth_1d(slope_jump, passes=2))

    flat_limit = int(round(config.nx * min(max(config.target.flat_prefix_fraction, 0.0), 0.8)))
    if flat_limit > 0:
        bend_proxy[:flat_limit] = 0.0
        hinge_proxy[:flat_limit] = 0.0

    bend_segments = _segment_reduce(bend_proxy, segment_shape, segment_size, mode="mean")
    hinge_segments = _segment_reduce(hinge_proxy, segment_shape, segment_size, mode="max")
    slope_segments = _segment_reduce(theta, segment_shape, segment_size, mode="mean")

    bend_norm = _normalize_signed(bend_segments)
    hinge_norm = _normalize_positive(hinge_segments)
    slope_norm = _normalize_signed(slope_segments)

    starts: list[np.ndarray] = []
    requested = max(int(variants), 1)
    sign_options = [1.0, -1.0]
    gain_options = [0.85, 1.15, 0.65, 1.35]
    for idx in range(requested):
        sign = sign_options[idx % len(sign_options)]
        gain = gain_options[idx % len(gain_options)]
        params = np.zeros(len(bounds), dtype=float)

        # For a triangle-wave target, most of the shape is made from nearly
        # straight panels. Let target slope drive panel actuation, while target
        # curvature mostly decides where stiffness should be released.
        moment_proxy = 0.85 * slope_norm + 0.15 * bend_norm
        alpha = sign * gain * (0.5 * np.pi) * np.clip(moment_proxy, -1.0, 1.0)
        # Keep the seed mechanically connected. In the width-mode vocabulary,
        # values above ~0.84 request an aggressive center-neck cut; that is
        # useful as a later mutation but too brittle for a deterministic seed.
        hinge = np.clip(0.12 + 0.66 * hinge_norm, 0.0, 0.78)
        activity = np.clip(0.46 + 0.48 * np.abs(slope_norm), 0.0, 1.0)

        # Hinges should release stiffness more than actuate. Adjacent panels
        # carry most of the magnetic work.
        activity = np.where(hinge_norm > 0.55, np.minimum(activity, 0.16), activity)
        alpha = np.where(hinge_norm > 0.72, 0.35 * alpha, alpha)

        if flat_limit > 0:
            sx, _sy, _sz = segment_size
            flat_segments = min(segment_shape[0], max(0, (flat_limit + sx - 1) // sx))
            alpha[:flat_segments, :, :] = 0.0
            hinge[:flat_segments, :, :] = 0.0
            activity[:flat_segments, :, :] = 0.0

        params[:segment_count] = alpha.reshape(-1)
        params[segment_count : 2 * segment_count] = hinge.reshape(-1)
        params[2 * segment_count : 3 * segment_count] = activity.reshape(-1)
        if len(bounds) == 3 * segment_count + 1:
            params[-1] = float(config.magnetics.B[2])
        starts.append(_clip_to_bounds(params, bounds))
    return starts


def _infer_segment_count(bounds: list[tuple[float, float]]) -> int:
    n = len(bounds)
    if n % 3 == 0:
        return n // 3
    if (n - 1) % 3 == 0:
        return (n - 1) // 3
    return 0


def _is_planar_articulated_layout(bounds: list[tuple[float, float]], segment_count: int) -> bool:
    first_low, first_high = bounds[0]
    second_low, second_high = bounds[segment_count]
    third_low, third_high = bounds[2 * segment_count]
    return (
        first_low <= -3.0
        and first_high >= 3.0
        and 0.0 <= second_low <= second_high <= 1.0
        and 0.0 <= third_low <= third_high <= 1.0
    )


def _segment_shape(size_xyz: tuple[int, int, int], segment_size_xyz: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple((size + step - 1) // step for size, step in zip(size_xyz, segment_size_xyz))


def _segment_reduce(values_x: np.ndarray, segment_shape: tuple[int, int, int], segment_size_xyz: tuple[int, int, int], mode: str) -> np.ndarray:
    sx, _sy, _sz = segment_size_xyz
    out = np.zeros(segment_shape, dtype=float)
    for seg_x in range(segment_shape[0]):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, values_x.size)
        chunk = values_x[x0:x1] if x1 > x0 else values_x[-1:]
        value = float(np.max(chunk)) if mode == "max" else float(np.mean(chunk))
        out[seg_x, :, :] = value
    return out


def _normalize_signed(values: np.ndarray) -> np.ndarray:
    scale = float(np.nanmax(np.abs(values))) if values.size else 0.0
    if scale <= 1e-12:
        return np.zeros_like(values, dtype=float)
    return np.clip(values / scale, -1.0, 1.0)


def _normalize_positive(values: np.ndarray) -> np.ndarray:
    scale = float(np.nanmax(values)) if values.size else 0.0
    if scale <= 1e-12:
        return np.zeros_like(values, dtype=float)
    return np.clip(values / scale, 0.0, 1.0)


def _smooth_1d(values: np.ndarray, passes: int) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    if out.size < 3:
        return out
    for _ in range(max(int(passes), 0)):
        padded = np.pad(out, (1, 1), mode="edge")
        out = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    return out


def _clip_to_bounds(params: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    out = np.asarray(params, dtype=float).copy()
    for idx, (low, high) in enumerate(bounds):
        out[idx] = np.clip(out[idx], low, high)
    return out

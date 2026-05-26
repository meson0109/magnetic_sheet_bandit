from __future__ import annotations

import numpy as np


def make_sine_target(nx: int = 15, amplitude: float = 1.0, periods: int = 1, phase: float = 0.0) -> np.ndarray:
    s = np.linspace(0.0, 1.0, nx)
    return amplitude * np.sin(2.0 * np.pi * periods * s + phase)


def make_triangle_wave_target(nx: int = 30, amplitude: float = 1.0) -> np.ndarray:
    """Return a triangle-wave-like target matching the old triangleWave demo style."""
    control_x = np.array([0.0, 0.25, 0.75, 1.0])
    control_z = amplitude * np.array([0.0, -1.0, 1.0, 0.0])
    x = np.linspace(0.0, 1.0, nx)
    return np.interp(x, control_x, control_z)


def make_flat_then_triangle_wave_target(
    nx: int = 36,
    amplitude: float = 1.0,
    flat_prefix_fraction: float = 1.0 / 6.0,
) -> np.ndarray:
    """Return a flat clamped prefix followed by the old triangle-wave target."""
    flat_count = _flat_prefix_count(nx, flat_prefix_fraction)
    if flat_count <= 0:
        return make_triangle_wave_target(nx=nx, amplitude=amplitude)
    remaining = max(nx - flat_count, 2)
    target = np.zeros(nx, dtype=float)
    target[flat_count:] = make_triangle_wave_target(nx=remaining, amplitude=amplitude)
    return target


def make_target(
    kind: str,
    nx: int,
    amplitude: float,
    periods: int = 1,
    phase: float = 0.0,
    flat_prefix_fraction: float = 0.0,
) -> np.ndarray:
    if kind == "sine":
        return make_sine_target(nx=nx, amplitude=amplitude, periods=periods, phase=phase)
    if kind == "triangle_wave":
        return make_triangle_wave_target(nx=nx, amplitude=amplitude)
    if kind == "flat_then_triangle_wave":
        return make_flat_then_triangle_wave_target(
            nx=nx,
            amplitude=amplitude,
            flat_prefix_fraction=flat_prefix_fraction,
        )
    raise ValueError(f"Unknown target kind: {kind}")


def make_legacy_shape_positions(
    kind: str,
    nx: int,
    ny: int,
    nz: int,
    voxel_size: float,
    flat_prefix_fraction: float = 0.0,
) -> np.ndarray:
    if kind not in ("triangle_wave", "flat_then_triangle_wave"):
        raise ValueError(f"Legacy point-cloud target is not implemented for {kind!r}.")
    if nz != 1:
        raise ValueError("Legacy 2D triangle target currently expects nz=1.")

    if kind == "flat_then_triangle_wave":
        flat_count = _flat_prefix_count(nx, flat_prefix_fraction)
        if flat_count <= 0:
            return make_legacy_shape_positions("triangle_wave", nx, ny, nz, voxel_size)
        remaining = nx - flat_count
        if remaining < 2:
            raise ValueError("flat_then_triangle_wave needs at least two non-flat x samples.")
        positions = np.zeros((nx, ny, nz, 3), dtype=float)
        flat_z = 0.5 * voxel_size
        for x in range(flat_count):
            for y in range(ny):
                positions[x, y, 0] = np.array([(x + 0.5) * voxel_size, (y + 0.5) * voxel_size, flat_z])

        tail = make_legacy_shape_positions("triangle_wave", remaining, ny, nz, voxel_size)
        # Shift the old triangle-wave point cloud so it starts after the flat
        # clamped prefix. Keep z continuous at the transition.
        tail = tail.copy()
        tail[:, :, :, 0] += flat_count * voxel_size
        tail[:, :, :, 2] += flat_z - tail[0, 0, 0, 2]
        positions[flat_count:] = tail
        return positions

    # Match the original triangleWave target: a polyline is scaled to the
    # original beam arc length, then re-sampled at one point per x voxel.
    control = np.array([[0.0, 0.0], [1.0, -1.0], [3.0, 1.0], [4.0, 0.0]], dtype=float)
    dense = []
    for start, end in zip(control[:-1], control[1:]):
        dense.append(np.linspace(start, end, 20))
    dense = np.vstack(dense)
    edge_lengths = np.linalg.norm(np.diff(dense, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(edge_lengths)))
    scaled = dense * (nx * voxel_size / arc[-1])
    arc = arc * (nx * voxel_size / arc[-1])
    samples = np.linspace(0.0, arc[-1], nx)
    center_x = np.interp(samples, arc, scaled[:, 0]) + 0.5 * voxel_size
    center_z = np.interp(samples, arc, scaled[:, 1]) + 0.5 * voxel_size

    positions = np.zeros((nx, ny, nz, 3), dtype=float)
    for x in range(nx):
        for y in range(ny):
            positions[x, y, 0] = np.array([center_x[x], (y + 0.5) * voxel_size, center_z[x]])
    return positions


def _flat_prefix_count(nx: int, flat_prefix_fraction: float) -> int:
    return int(round(nx * float(np.clip(flat_prefix_fraction, 0.0, 0.8))))

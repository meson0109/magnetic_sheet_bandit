from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def build_sheet_geometry(nx: int = 15, ny: int = 5, nz: int = 1) -> np.ndarray:
    """Return an occupancy grid for a solid rectangular voxel sheet."""
    return np.ones((nx, ny, nz), dtype=np.int8)


def voxel_positions(occupancy: np.ndarray, voxel_size: float = 1.0) -> np.ndarray:
    """Return initial voxel center positions with shape (nx, ny, nz, 3)."""
    nx, ny, nz = occupancy.shape
    positions = np.zeros((nx, ny, nz, 3), dtype=float)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                positions[i, j, k] = np.array([i, j, k], dtype=float) * voxel_size
    return positions


def fixed_edge_voxels(nx: int, ny: int, nz: int, fixed_x_index: int = 0) -> list[tuple[int, int, int]]:
    """Return the clamped short edge, x = fixed_x_index."""
    return [(fixed_x_index, j, k) for j in range(ny) for k in range(nz)]


def extract_target_edge(positions: np.ndarray, edge_y_index: int) -> np.ndarray:
    """Return target long-edge points sorted by x index, shape (nx, 3)."""
    return positions[:, edge_y_index, 0, :]


def write_initial_positions_csv(path: str | Path, occupancy: np.ndarray, positions: np.ndarray) -> None:
    """Write voxel metadata for step-1 geometry checks."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["voxel_id", "i", "j", "k", "x0", "y0", "z0", "material_id"])
        voxel_id = 0
        nx, ny, nz = occupancy.shape
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    if occupancy[i, j, k] <= 0:
                        continue
                    x0, y0, z0 = positions[i, j, k]
                    writer.writerow([voxel_id, i, j, k, x0, y0, z0, 1])
                    voxel_id += 1


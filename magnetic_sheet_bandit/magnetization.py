from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


def spherical_to_unit(theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    """Convert polar/azimuth angles to unit vectors."""
    return np.stack(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta),
        ],
        axis=-1,
    )


def legacy_angles_to_unit(Mtheta: np.ndarray, Mphi: np.ndarray) -> np.ndarray:
    """Match the original Voxelyze Mtheta/Mphi convention."""
    return np.stack(
        [
            np.cos(Mtheta) * np.sin(Mphi),
            np.sin(Mtheta) * np.sin(Mphi),
            np.cos(Mphi),
        ],
        axis=-1,
    )


def planar_xz_angle_to_unit(alpha: np.ndarray) -> np.ndarray:
    """Return unit vectors constrained to the x-z plane.

    alpha=0 points along +z, positive alpha rotates toward +x. This matches
    the current 2D sheet experiments better than free 3D magnetization because
    Voxelyze is run with magnetization_direction="2D".
    """
    return np.stack([np.sin(alpha), np.zeros_like(alpha), np.cos(alpha)], axis=-1)


def fourier_10_to_angles(params: np.ndarray, nx: int, ny: int, nz: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Decode 10 Fourier coefficients into theta/phi angle fields."""
    params = np.asarray(params, dtype=float)
    if params.shape != (10,):
        raise ValueError(f"fourier_10 expects 10 params, got shape {params.shape}.")

    a0, a1, a2, a3, a4, b0, b1, b2, b3, b4 = params
    s = np.linspace(0.0, 1.0, nx)
    if ny == 1:
        r = np.zeros(1)
    else:
        r = (np.arange(ny) - (ny - 1) / 2.0) / ((ny - 1) / 2.0)

    sin_s = np.sin(2.0 * np.pi * s)[:, None]
    cos_s = np.cos(2.0 * np.pi * s)[:, None]
    r_grid = r[None, :]

    theta_2d = a0 + a1 * sin_s + a2 * cos_s + a3 * r_grid * sin_s + a4 * r_grid * cos_s
    phi_2d = b0 + b1 * sin_s + b2 * cos_s + b3 * r_grid * sin_s + b4 * r_grid * cos_s

    theta = np.repeat(theta_2d[:, :, None], nz, axis=2)
    phi = np.repeat(phi_2d[:, :, None], nz, axis=2)
    return theta, phi


def decode_fourier_10(params: np.ndarray, nx: int, ny: int, nz: int = 1) -> np.ndarray:
    """Return M_dirs with shape (nx, ny, nz, 3)."""
    theta, phi = fourier_10_to_angles(params, nx, ny, nz)
    M_dirs = spherical_to_unit(theta, phi)
    norms = np.linalg.norm(M_dirs, axis=-1)
    if not np.allclose(norms, 1.0, atol=1e-8):
        raise ValueError("Decoded magnetization contains non-unit vectors.")
    return M_dirs


def cppn_param_count(hidden_nodes: int = 8) -> int:
    return (5 + 1) * hidden_nodes + (hidden_nodes + 1) * 3


def morphology_cppn_param_count(hidden_nodes: int = 8) -> int:
    return (5 + 1) * hidden_nodes + (hidden_nodes + 1)


def decode_cppn(
    params: np.ndarray,
    nx: int,
    ny: int,
    nz: int = 1,
    hidden_nodes: int = 8,
    material_threshold: float = 0.0,
    min_volume_ratio: float = 0.6,
    fixed_x_index: int = 0,
    target_edge_y: int | None = None,
    preserve_sheet_frame: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode a small CPPN into material occupancy and magnetization vectors."""
    params = np.asarray(params, dtype=float)
    expected = cppn_param_count(hidden_nodes)
    if params.shape != (expected,):
        raise ValueError(f"cppn expects {expected} params, got shape {params.shape}.")

    cursor = 0
    w1 = params[cursor : cursor + 5 * hidden_nodes].reshape(5, hidden_nodes)
    cursor += 5 * hidden_nodes
    b1 = params[cursor : cursor + hidden_nodes]
    cursor += hidden_nodes
    w2 = params[cursor : cursor + hidden_nodes * 3].reshape(hidden_nodes, 3)
    cursor += hidden_nodes * 3
    b2 = params[cursor : cursor + 3]

    coords = _cppn_inputs(nx, ny, nz)
    hidden = np.tanh(coords @ w1 + b1)
    outputs = hidden @ w2 + b2
    outputs = outputs.reshape(nx, ny, nz, 3)

    material_logits = outputs[..., 0]
    material = (material_logits > material_threshold).astype(int)
    material = _apply_sheet_topology_guard(
        material,
        fixed_x_index,
        target_edge_y,
        preserve_sheet_frame,
    )

    theta = np.pi * np.tanh(outputs[..., 1])
    phi = np.pi / (1.0 + np.exp(-outputs[..., 2]))
    M_dirs = spherical_to_unit(theta, phi)
    return material, M_dirs


def decode_design(params: np.ndarray, config) -> tuple[np.ndarray, np.ndarray]:
    material, M_dirs, _strength = decode_design_with_strength(params, config)
    return material, M_dirs


def decode_design_with_strength(params: np.ndarray, config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if config.optimization.parameterization == "fourier_10":
        material = np.ones((config.nx, config.ny, config.nz), dtype=int)
        M_dirs = decode_fourier_10(params, config.nx, config.ny, config.nz)
        return material, M_dirs, np.ones_like(material, dtype=float)

    if config.optimization.parameterization == "cppn":
        material, M_dirs = decode_cppn(
            params,
            config.nx,
            config.ny,
            config.nz,
            hidden_nodes=config.optimization.cppn_hidden_nodes,
            material_threshold=config.optimization.material_threshold,
            min_volume_ratio=config.optimization.min_volume_ratio,
            fixed_x_index=config.boundary.fixed_x_index,
            target_edge_y=config.target.edge_y_index,
            preserve_sheet_frame=config.optimization.preserve_sheet_frame,
        )
        return material, M_dirs, np.ones_like(material, dtype=float)

    if config.optimization.parameterization == "morph_cppn_segmented_2d":
        material, M_dirs = decode_morph_cppn_segmented_2d(params, config)
        return material, M_dirs, np.ones_like(material, dtype=float)

    if config.optimization.parameterization == "segmented_2d":
        material = np.ones((config.nx, config.ny, config.nz), dtype=int)
        M_dirs = decode_segmented_2d(params, config)
        return material, M_dirs, np.ones_like(material, dtype=float)

    if config.optimization.parameterization in ("segmented_2d_hinge", "segmented_2d_hinge_guided"):
        material, M_dirs = decode_segmented_2d_hinge(params, config)
        return material, M_dirs, np.ones_like(material, dtype=float)

    if config.optimization.parameterization == "fact_hinge_panel":
        material, M_dirs = decode_fact_hinge_panel(params, config)
        return material, M_dirs, np.ones_like(material, dtype=float)

    if config.optimization.parameterization == "fact_smooth_hinge_panel":
        material, M_dirs = decode_fact_smooth_hinge_panel(params, config)
        return material, M_dirs, np.ones_like(material, dtype=float)

    if config.optimization.parameterization == "fact_planar_passive_hinge_panel":
        return decode_fact_planar_passive_hinge_panel(params, config)

    if config.optimization.parameterization in (
        "articulated_planar_hinge_panel",
        "articulated_width_hinge_panel",
        "articulated_width_mode_hinge_panel",
    ):
        return decode_articulated_planar_hinge_panel(params, config)

    if config.optimization.parameterization == "mechanism_chain_2d":
        from .mechanism_chain import decode_mechanism_chain_2d

        return decode_mechanism_chain_2d(params, config)

    raise ValueError(f"Unknown parameterization: {config.optimization.parameterization}")


def decode_segmented_2d(params: np.ndarray, config) -> np.ndarray:
    """Decode original-style direct 2D magnetization segments on a full sheet."""
    params = np.asarray(params, dtype=float)
    segment_shape = _segment_shape((config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    segment_count = int(np.prod(segment_shape))
    if params.shape != (2 * segment_count,):
        raise ValueError(f"segmented_2d expects {2 * segment_count} params, got {params.shape}.")

    theta_sign = params[:segment_count].reshape(segment_shape)
    phi_segments = params[segment_count:].reshape(segment_shape)
    theta_segments = np.where(theta_sign >= 0.0, 0.0, np.pi)
    theta = _expand_segments(theta_segments, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    phi = _expand_segments(phi_segments, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    return legacy_angles_to_unit(theta, phi)


def decode_segmented_2d_hinge(params: np.ndarray, config) -> tuple[np.ndarray, np.ndarray]:
    """Decode segmented magnetization plus controlled hinge-like thinning.

    The thinning removes rows from the side opposite the target edge. This keeps
    a continuous material strip along the measured target edge while making
    selected x segments softer.
    """
    params = np.asarray(params, dtype=float)
    segment_shape = _segment_shape((config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    segment_count = int(np.prod(segment_shape))
    if params.shape != (3 * segment_count,):
        raise ValueError(f"segmented_2d_hinge expects {3 * segment_count} params, got {params.shape}.")

    M_dirs = decode_segmented_2d(params[: 2 * segment_count], config)
    hole_ratio_segments = params[2 * segment_count :].reshape(segment_shape)
    material = _decode_hinge_material(
        hole_ratio_segments,
        (config.nx, config.ny, config.nz),
        config.optimization.material_segment_size,
        target_edge_y=config.target.edge_y_index,
    )
    return material, M_dirs


def decode_fact_hinge_panel(params: np.ndarray, config) -> tuple[np.ndarray, np.ndarray]:
    """Decode a mechanism-guided panel/hinge design.

    This keeps the same segmented magnetization variables as the old hinge
    representation, but gives the morphology a FACT-like interpretation:
    low-curvature target regions act as panels, while curvature peaks are
    allowed to become compliant hinges through bounded notches.
    """
    params = np.asarray(params, dtype=float)
    segment_shape = _segment_shape((config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    segment_count = int(np.prod(segment_shape))
    if params.shape != (3 * segment_count,):
        raise ValueError(f"fact_hinge_panel expects {3 * segment_count} params, got {params.shape}.")

    M_dirs = decode_segmented_2d(params[: 2 * segment_count], config)
    raw_hinge_strength = params[2 * segment_count :].reshape(segment_shape)
    roles, allowed = fact_segment_roles(config, segment_shape)
    hinge_strength = np.minimum(raw_hinge_strength, allowed)
    if config.optimization.parameterization == "articulated_width_hinge_panel":
        material = _decode_width_aware_hinge_material(
            hinge_strength,
            roles,
            role_probs,
            (config.nx, config.ny, config.nz),
            config.optimization.material_segment_size,
        )
    elif config.optimization.parameterization == "articulated_width_mode_hinge_panel":
        material = _decode_width_mode_hinge_material(
            hinge_strength,
            roles,
            role_probs,
            hinge_raw,
            (config.nx, config.ny, config.nz),
            config.optimization.material_segment_size,
        )
    else:
        material = _decode_fact_hinge_material(
            hinge_strength,
            roles,
            (config.nx, config.ny, config.nz),
            config.optimization.material_segment_size,
            target_edge_y=config.target.edge_y_index,
        )
    return material, M_dirs


def decode_fact_smooth_hinge_panel(params: np.ndarray, config) -> tuple[np.ndarray, np.ndarray]:
    """Decode a mechanism-guided design with smooth magnetization fields.

    Compared with ``fact_hinge_panel``, this parameterization keeps the same
    panel/transition/hinge interpretation for morphology, but treats the
    magnetic code as a manufacturable field rather than independent per-column
    decisions. Raw Mtheta/Mphi/hole values are filtered along x before being
    expanded to voxels. The flat prefix is kept magnetically coherent, while
    hinge neighborhoods are still allowed to vary enough to generate bends.
    """
    params = np.asarray(params, dtype=float)
    segment_shape = _segment_shape((config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    segment_count = int(np.prod(segment_shape))
    if params.shape != (3 * segment_count,):
        raise ValueError(f"fact_smooth_hinge_panel expects {3 * segment_count} params, got {params.shape}.")

    mtheta_raw = params[:segment_count].reshape(segment_shape)
    mphi_raw = params[segment_count : 2 * segment_count].reshape(segment_shape)
    hinge_raw = params[2 * segment_count :].reshape(segment_shape)

    roles, allowed = fact_segment_roles(config, segment_shape)
    mtheta_segments = _smooth_segment_field(mtheta_raw, roles, config, is_angle=True)
    mphi_segments = _smooth_segment_field(mphi_raw, roles, config, is_angle=False)

    hinge_strength = _smooth_segment_field(hinge_raw, roles, config, is_angle=False)
    hinge_strength = np.clip(hinge_strength, 0.0, 1.0) * allowed

    theta = _expand_segments(mtheta_segments, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    phi = _expand_segments(mphi_segments, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    M_dirs = legacy_angles_to_unit(theta, phi)
    material = _decode_fact_hinge_material(
        hinge_strength,
        roles,
        (config.nx, config.ny, config.nz),
        config.optimization.material_segment_size,
        target_edge_y=config.target.edge_y_index,
    )
    return material, M_dirs


def decode_fact_planar_passive_hinge_panel(params: np.ndarray, config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode planar magnetization, passive material, and FACT hinge bands.

    Parameter blocks:
      1. planar x-z magnetization angle alpha per segment
      2. hinge/notch strength per segment
      3. magnetic activity per segment, where 0 means passive material

    This separates three physical concepts that were previously tied together:
    material existence, magnetic actuation, and voids for compliant bending.
    """
    params = np.asarray(params, dtype=float)
    segment_shape = _segment_shape((config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    segment_count = int(np.prod(segment_shape))
    if params.shape != (3 * segment_count,):
        raise ValueError(f"fact_planar_passive_hinge_panel expects {3 * segment_count} params, got {params.shape}.")

    alpha_raw = params[:segment_count].reshape(segment_shape)
    hinge_raw = params[segment_count : 2 * segment_count].reshape(segment_shape)
    activity_raw = params[2 * segment_count :].reshape(segment_shape)

    roles, allowed = fact_segment_roles(config, segment_shape)
    alpha = _smooth_segment_field(alpha_raw, roles, config, is_angle=True, lock_prefix=False)
    hinge_strength = _smooth_segment_field(hinge_raw, roles, config, is_angle=False)
    hinge_strength = np.clip(hinge_strength, 0.0, 1.0) * allowed

    activity = _smooth_segment_field(activity_raw, roles, config, is_angle=False, lock_prefix=False)
    activity = np.clip(activity / np.pi, 0.0, 1.0)
    # Panels should not be forced to actuate. Hinge/transition zones may need
    # higher magnetic activity to create bending moments.
    activity = np.where(roles == 0, 0.35 * activity, activity)
    activity = np.where(roles == 1, 0.65 * activity, activity)
    activity = np.where(roles >= 2, np.maximum(activity, 0.20), activity)
    # Keep material and magnetic actuation distinct: weakly active voxels are
    # treated as passive support material instead of tiny actuators.
    activity = np.where(activity < 0.08, 0.0, activity)

    theta = _expand_segments(alpha, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    strength = _expand_segments(activity, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    M_dirs = planar_xz_angle_to_unit(theta)
    material = _decode_fact_hinge_material(
        hinge_strength,
        roles,
        (config.nx, config.ny, config.nz),
        config.optimization.material_segment_size,
        target_edge_y=config.target.edge_y_index,
    )
    strength = strength * material
    return material, M_dirs, strength


def decode_articulated_planar_hinge_panel(params: np.ndarray, config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode a target-aware articulated panel/hinge design.

    This parameterization is intentionally stricter than
    ``fact_planar_passive_hinge_panel``. It first reads the target curve through
    ``fact_segment_roles``:

      role 1 = straight panel
      role 2 = transition around a slope change
      role 3 = hinge candidate at high curvature

    Target curvature gives only a prior over panel/transition/hinge roles.
    The search variables can move segments between these roles through the
    hinge block. This turns "where should the hinge be?" into a learnable
    mechanism variable instead of a fixed label or a reward penalty.
    """
    params = np.asarray(params, dtype=float)
    segment_shape = _segment_shape((config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    segment_count = int(np.prod(segment_shape))
    if params.shape != (3 * segment_count,):
        raise ValueError(f"articulated_planar_hinge_panel expects {3 * segment_count} params, got {params.shape}.")

    alpha_raw = params[:segment_count].reshape(segment_shape)
    hinge_raw = params[segment_count : 2 * segment_count].reshape(segment_shape)
    activity_raw = params[2 * segment_count :].reshape(segment_shape)

    roles, allowed, role_probs = learned_articulated_segment_roles(params, config, segment_shape)
    hinge_zone = role_probs[..., 1] + role_probs[..., 2] > 0.45
    core_hinge = role_probs[..., 2] > 0.45

    # Magnetization is planar and interpreted as panel actuation. Hinges are
    # primarily compliant joints: they may contain notches, but their magnetic
    # activity is kept weak so the joint does not fight the neighboring panels.
    alpha = _smooth_segment_field(alpha_raw, roles, config, is_angle=True, lock_prefix=False)
    if np.any(hinge_zone):
        raw_alpha = np.unwrap(alpha_raw, axis=0)
        transition_weight = role_probs[..., 1]
        panel_weight = role_probs[..., 0]
        local_weight = np.clip(0.35 * transition_weight + 0.18 * panel_weight, 0.0, 0.55)
        alpha = (1.0 - local_weight) * alpha + local_weight * raw_alpha
        alpha = (alpha + np.pi) % (2.0 * np.pi) - np.pi

    hinge_strength = _smooth_segment_field(hinge_raw, roles, config, is_angle=False, lock_prefix=False)
    hinge_strength = np.clip(hinge_strength, 0.0, 1.0) * allowed
    hinge_strength = hinge_strength * np.clip(role_probs[..., 1] + role_probs[..., 2], 0.0, 1.0)

    activity = _smooth_segment_field(activity_raw, roles, config, is_angle=False, lock_prefix=False)
    activity = np.clip(activity, 0.0, 1.0)
    panel_weight = role_probs[..., 0]
    transition_weight = role_probs[..., 1]
    hinge_weight = role_probs[..., 2]
    actuator_weight = 0.90 * panel_weight + 0.70 * transition_weight + 0.08 * hinge_weight
    activity = activity * actuator_weight
    activity = np.where(core_hinge, np.minimum(activity, 0.06 * hinge_weight), activity)
    activity = np.where(activity < 0.08, 0.0, activity)
    alpha, activity = _cohere_articulated_panel_blocks(alpha, activity, roles, role_probs)

    theta = _expand_segments(alpha, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    strength = _expand_segments(activity, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    M_dirs = planar_xz_angle_to_unit(theta)
    if config.optimization.parameterization == "articulated_width_hinge_panel":
        material = _decode_width_aware_hinge_material(
            hinge_strength,
            roles,
            role_probs,
            (config.nx, config.ny, config.nz),
            config.optimization.material_segment_size,
        )
    elif config.optimization.parameterization == "articulated_width_mode_hinge_panel":
        material = _decode_width_mode_hinge_material(
            hinge_strength,
            roles,
            role_probs,
            hinge_raw,
            (config.nx, config.ny, config.nz),
            config.optimization.material_segment_size,
        )
    else:
        material = _decode_fact_hinge_material(
            hinge_strength,
            roles,
            (config.nx, config.ny, config.nz),
            config.optimization.material_segment_size,
            target_edge_y=config.target.edge_y_index,
        )
    strength = strength * material
    return material, M_dirs, strength


def _cohere_articulated_panel_blocks(
    alpha: np.ndarray,
    activity: np.ndarray,
    roles: np.ndarray,
    role_probs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Make each articulated panel act as a coherent magnetic block.

    The target-aware roles still decide where hinges may occur, but columns
    between hinge cores should not behave like many independent actuators.
    This encodes the panel-hinge mechanism directly: hinges separate panels,
    while each panel carries a mostly uniform magnetic moment.
    """
    alpha_out = np.asarray(alpha, dtype=float).copy()
    activity_out = np.asarray(activity, dtype=float).copy()
    if alpha_out.shape[0] == 0:
        return alpha_out, activity_out

    hinge_core = (roles >= 3) | (role_probs[..., 2] > 0.48)
    sx, sy, sz = alpha_out.shape
    for z in range(sz):
        y_indices = range(sy)
        # Segment roles are usually constant across y, but this remains valid
        # if a later parameterization allows width-wise variation.
        separators = np.any(hinge_core[:, :, z], axis=1)
        start = 0
        while start < sx:
            while start < sx and separators[start]:
                start += 1
            end = start
            while end < sx and not separators[end]:
                end += 1
            if end <= start:
                continue
            block = slice(start, end)
            for y in y_indices:
                weights = np.clip(
                    role_probs[block, y, z, 0] + 0.7 * role_probs[block, y, z, 1],
                    0.0,
                    1.0,
                )
                if float(np.sum(weights)) <= 1e-12:
                    continue
                angles = alpha_out[block, y, z]
                mean_sin = float(np.sum(np.sin(angles) * weights))
                mean_cos = float(np.sum(np.cos(angles) * weights))
                block_angle = np.arctan2(mean_sin, mean_cos)
                block_activity = float(np.mean(activity_out[block, y, z]))
                alpha_out[block, y, z] = 0.85 * block_angle + 0.15 * alpha_out[block, y, z]
                activity_out[block, y, z] = 0.90 * block_activity + 0.10 * activity_out[block, y, z]
            start = end

    alpha_out = (alpha_out + np.pi) % (2.0 * np.pi) - np.pi
    activity_out = np.where(hinge_core, np.minimum(activity_out, 0.04 * role_probs[..., 2]), activity_out)
    activity_out = np.where(activity_out < 0.08, 0.0, activity_out)
    return alpha_out, activity_out


def learned_articulated_segment_roles(
    params: np.ndarray,
    config,
    segment_shape: tuple[int, int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return learned roles, notch limits, and role probabilities.

    The target geometry initializes a role prior through curvature. The hinge
    parameter block then shifts each segment toward or away from hinge-like
    behavior. This keeps the target-aware prior but lets simulation feedback
    move a region from panel to hinge/transition, or back again.
    """
    params = np.asarray(params, dtype=float)
    segment_count = int(np.prod(segment_shape))
    if params.size < 3 * segment_count:
        roles, allowed = fact_segment_roles(config, segment_shape)
        probs = np.zeros(segment_shape + (3,), dtype=float)
        probs[..., 0] = roles <= 1
        probs[..., 1] = roles == 2
        probs[..., 2] = roles >= 3
        return roles, allowed, probs

    hinge_raw = params[segment_count : 2 * segment_count].reshape(segment_shape)
    prior = _target_curvature_segments(config, segment_shape)
    learned = _smooth_along_x(np.clip(hinge_raw, 0.0, 1.0), passes=2)

    role_score = np.clip(0.55 * prior + 0.45 * learned, 0.0, 1.0)
    p_hinge = _sigmoid(8.0 * (role_score - 0.58))
    p_not_panel = _sigmoid(8.0 * (role_score - 0.24))
    p_transition = np.clip(p_not_panel - p_hinge, 0.0, 1.0)
    p_panel = np.clip(1.0 - p_transition - p_hinge, 0.0, 1.0)
    probs = np.stack([p_panel, p_transition, p_hinge], axis=-1)
    probs = probs / np.maximum(np.sum(probs, axis=-1, keepdims=True), 1e-12)

    roles = np.argmax(probs, axis=-1) + 1
    allowed = 0.02 * probs[..., 0] + 0.25 * probs[..., 1] + 0.65 * probs[..., 2]
    return roles.astype(int), allowed, probs


def fact_segment_roles(config, segment_shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return semantic segment roles and maximum hinge strength.

    Roles:
      0 = protected/prefix panel
      1 = regular panel
      2 = transition panel
      3 = hinge candidate
    """
    target_z = _target_z_for_fact(config)
    curvature = np.zeros_like(target_z, dtype=float)
    if target_z.size >= 3:
        curvature[1:-1] = np.abs(target_z[:-2] - 2.0 * target_z[1:-1] + target_z[2:])
        curvature[0] = curvature[1]
        curvature[-1] = curvature[-2]
    curvature = _smooth_1d(curvature, passes=2)
    max_curv = float(np.max(curvature)) if curvature.size else 0.0
    if max_curv > 1e-12:
        curvature = curvature / max_curv

    sx, _sy, _sz = config.optimization.material_segment_size
    flat_limit = int(round(config.nx * min(max(config.target.flat_prefix_fraction, 0.0), 0.8)))
    roles = np.ones(segment_shape, dtype=int)
    allowed = np.full(segment_shape, 0.04, dtype=float)
    for seg_x in range(segment_shape[0]):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, config.nx)
        score = float(np.max(curvature[x0:x1])) if x1 > x0 else 0.0
        x_center = x0 + 0.5 * (x1 - x0)
        if x_center < flat_limit:
            role, upper = 0, 0.0
        elif score >= 0.45:
            role, upper = 3, 0.6
        elif score >= 0.15:
            role, upper = 2, 0.25
        else:
            role, upper = 1, 0.06
        roles[seg_x, :, :] = role
        allowed[seg_x, :, :] = upper
    return roles, allowed


def _target_curvature_segments(config, segment_shape: tuple[int, int, int]) -> np.ndarray:
    target_z = _target_z_for_fact(config)
    curvature = np.zeros_like(target_z, dtype=float)
    if target_z.size >= 3:
        curvature[1:-1] = np.abs(target_z[:-2] - 2.0 * target_z[1:-1] + target_z[2:])
        curvature[0] = curvature[1]
        curvature[-1] = curvature[-2]
    curvature = _smooth_1d(curvature, passes=2)
    max_curv = float(np.max(curvature)) if curvature.size else 0.0
    if max_curv > 1e-12:
        curvature = curvature / max_curv

    sx, _sy, _sz = config.optimization.material_segment_size
    prior = np.zeros(segment_shape, dtype=float)
    for seg_x in range(segment_shape[0]):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, config.nx)
        prior[seg_x, :, :] = float(np.max(curvature[x0:x1])) if x1 > x0 else 0.0
    return prior


def _smooth_segment_field(
    values: np.ndarray,
    roles: np.ndarray,
    config,
    is_angle: bool,
    lock_prefix: bool = True,
) -> np.ndarray:
    """Smooth segment fields along x while preserving hinge expressiveness."""
    out = np.asarray(values, dtype=float).copy()
    if is_angle:
        out = np.unwrap(out, axis=0)

    flat_limit = int(round(config.nx * min(max(config.target.flat_prefix_fraction, 0.0), 0.8)))
    sx, _sy, _sz = config.optimization.material_segment_size
    flat_segments = min(out.shape[0], max(0, (flat_limit + sx - 1) // sx))

    # Panels should behave like coherent bodies; hinges/transition zones may
    # change faster, but still through a filtered field rather than hard flips.
    out = _smooth_along_x(out, passes=4)
    if lock_prefix and flat_segments > 0:
        prefix_mean = np.mean(out[:flat_segments, :, :], axis=0, keepdims=True)
        out[:flat_segments, :, :] = prefix_mean

    hinge_mask = roles >= 2
    if np.any(hinge_mask):
        # Blend some original local variation back only in hinge/transition
        # zones. This is the "sharp where physically needed" part.
        raw = np.unwrap(values, axis=0) if is_angle else np.asarray(values, dtype=float)
        out = np.where(hinge_mask, 0.90 * out + 0.10 * raw, out)

    if is_angle:
        out = _limit_adjacent_delta(out, max_delta=0.85)
        out = (out + np.pi) % (2.0 * np.pi) - np.pi
    else:
        out = _limit_adjacent_delta(out, max_delta=0.55)
        out = np.clip(out, 0.0, np.pi)
    return out


def _limit_adjacent_delta(values: np.ndarray, max_delta: float) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    if out.shape[0] < 2:
        return out
    max_delta = float(max_delta)
    for x in range(1, out.shape[0]):
        delta = np.clip(out[x, :, :] - out[x - 1, :, :], -max_delta, max_delta)
        out[x, :, :] = out[x - 1, :, :] + delta
    for x in range(out.shape[0] - 2, -1, -1):
        delta = np.clip(out[x, :, :] - out[x + 1, :, :], -max_delta, max_delta)
        out[x, :, :] = out[x + 1, :, :] + delta
    return out


def _target_z_for_fact(config) -> np.ndarray:
    from .target import make_target

    return np.asarray(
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


def _smooth_1d(values: np.ndarray, passes: int = 1) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    if out.size < 3:
        return out
    for _ in range(max(int(passes), 0)):
        padded = np.pad(out, (1, 1), mode="edge")
        out = 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]
    return out


def _sigmoid(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))


def _smooth_along_x(values: np.ndarray, passes: int = 1) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    if out.shape[0] < 3:
        return out
    for _ in range(max(int(passes), 0)):
        padded = np.pad(out, ((1, 1), (0, 0), (0, 0)), mode="edge")
        out = 0.25 * padded[:-2, :, :] + 0.5 * padded[1:-1, :, :] + 0.25 * padded[2:, :, :]
    return out


def _decode_width_aware_hinge_material(
    hinge_strength_segments: np.ndarray,
    roles: np.ndarray,
    role_probs: np.ndarray,
    size_xyz: tuple[int, int, int],
    segment_size_xyz: tuple[int, int, int],
) -> np.ndarray:
    """Decode local notches across sheet width instead of full-row hinges.

    The articulated row-wise grammar treats an entire width column as panel,
    transition, or hinge. That is too coarse for a five-voxel-wide sheet: the
    physically useful compliant feature is often a local center notch while
    both side rails remain connected. This decoder keeps panel segments intact,
    keeps the two width rails intact, and only lets transition/hinge segments
    remove interior width voxels requested by the learned hinge field.
    """
    material = np.ones(size_xyz, dtype=int)
    nx, ny, nz = size_xyz
    sx, sy, sz = segment_size_xyz
    if ny <= 2:
        return material

    interior_y = list(range(1, ny - 1))
    center = 0.5 * (ny - 1)
    # Prefer center notches but allow the optimizer to choose an off-center
    # local hinge when the learned hinge field is confident.
    center_prior = np.asarray([1.0 - min(abs(y - center) / max(center, 1.0), 1.0) for y in interior_y])

    for seg_x in range(hinge_strength_segments.shape[0]):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, nx)
        cut_x0, cut_x1 = _interior_cut_span(x0, x1)
        for seg_z in range(hinge_strength_segments.shape[2]):
            z0 = seg_z * sz
            z1 = min((seg_z + 1) * sz, nz)
            local_scores: list[tuple[float, int]] = []
            for y in interior_y:
                seg_y = min(y // sy, hinge_strength_segments.shape[1] - 1)
                role = int(roles[seg_x, seg_y, seg_z])
                if role < 2:
                    continue
                hinge_prob = float(role_probs[seg_x, seg_y, seg_z, 2])
                transition_prob = float(role_probs[seg_x, seg_y, seg_z, 1])
                request = float(np.clip(hinge_strength_segments[seg_x, seg_y, seg_z], 0.0, 1.0))
                width_bias = 0.55 + 0.45 * float(center_prior[interior_y.index(y)])
                score = request * (0.45 * transition_prob + 1.0 * hinge_prob) * width_bias
                local_scores.append((score, y))

            if not local_scores:
                continue
            local_scores.sort(reverse=True)
            # A five-voxel-wide sheet can survive one or two interior notches,
            # but not a full-width deletion. This is a topology grammar rule,
            # not a reward penalty.
            max_remove = min(2, len(interior_y))
            selected = [y for score, y in local_scores[:max_remove] if score >= 0.16]
            if not selected:
                continue
            for y in selected:
                material[cut_x0:cut_x1, y, z0:z1] = 0

    _fill_panel_boundaries(material)
    return _keep_largest_component(material)


def _decode_width_mode_hinge_material(
    hinge_strength_segments: np.ndarray,
    roles: np.ndarray,
    role_probs: np.ndarray,
    hinge_raw_segments: np.ndarray,
    size_xyz: tuple[int, int, int],
    segment_size_xyz: tuple[int, int, int],
) -> np.ndarray:
    """Decode local hinge mechanisms from a small width-mode vocabulary.

    This keeps the search low-dimensional: one segment across width still owns
    only a few variables, but it can express center notches, side relief,
    side-rail hinges, or a center-neck hinge. It avoids both extremes:
    whole-row deletion and independent per-voxel morphology.
    """
    material = np.ones(size_xyz, dtype=int)
    nx, ny, nz = size_xyz
    sx, _sy, sz = segment_size_xyz
    if ny <= 2:
        return material

    interior_y = list(range(1, ny - 1))
    center_y = int(round(0.5 * (ny - 1)))
    center_y = min(max(center_y, 1), ny - 2)

    for seg_x in range(hinge_strength_segments.shape[0]):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, nx)
        cut_x0, cut_x1 = _interior_cut_span(x0, x1)
        for seg_z in range(hinge_strength_segments.shape[2]):
            z0 = seg_z * sz
            z1 = min((seg_z + 1) * sz, nz)
            role = int(np.max(roles[seg_x, :, seg_z]))
            hinge_prob = float(np.max(role_probs[seg_x, :, seg_z, 2]))
            transition_prob = float(np.max(role_probs[seg_x, :, seg_z, 1]))
            request = float(np.max(np.clip(hinge_strength_segments[seg_x, :, seg_z], 0.0, 1.0)))
            if role < 2 and request < 0.72:
                continue
            # A strong learned hinge request is allowed to override the target
            # curvature prior. The target only proposes where hinges may live;
            # simulation feedback must be able to move that boundary.
            learned_override = 0.35 if request >= 0.72 else 0.0
            gate = request * (hinge_prob + 0.45 * transition_prob + learned_override)
            if gate < 0.14:
                continue

            raw = float(np.mean(hinge_raw_segments[seg_x, :, seg_z]))
            if raw < 0.22:
                # Light center notch: keeps side rails and creates a weak hinge.
                selected = [center_y]
            elif raw < 0.44:
                # Off-center relief. Useful for asymmetric bending.
                selected = [1]
            elif raw < 0.66:
                selected = [ny - 2]
            elif raw < 0.84:
                # Side-rail hinge: more compliant than two tiny notches, still
                # mechanically connected along the outer rails.
                selected = interior_y
            else:
                # Center-neck hinge: keep a narrow central ligament. This is
                # the stronger mechanism shown by the minimal clamped demo.
                selected = [y for y in range(ny) if y != center_y]

            for y in selected:
                if 0 <= y < ny:
                    material[cut_x0:cut_x1, y, z0:z1] = 0

    _fill_panel_boundaries(material)
    # Boundary rails are normally preserved to prevent fractures, but center
    # neck hinges intentionally remove the rails inside the hinge span. Reapply
    # requested cuts after boundary filling so the mechanism vocabulary is
    # actually represented in the material passed to Voxelyze.
    for seg_x in range(hinge_strength_segments.shape[0]):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, nx)
        cut_x0, cut_x1 = _interior_cut_span(x0, x1)
        for seg_z in range(hinge_strength_segments.shape[2]):
            z0 = seg_z * sz
            z1 = min((seg_z + 1) * sz, nz)
            role = int(np.max(roles[seg_x, :, seg_z]))
            hinge_prob = float(np.max(role_probs[seg_x, :, seg_z, 2]))
            transition_prob = float(np.max(role_probs[seg_x, :, seg_z, 1]))
            request = float(np.max(np.clip(hinge_strength_segments[seg_x, :, seg_z], 0.0, 1.0)))
            if role < 2 and request < 0.72:
                continue
            learned_override = 0.35 if request >= 0.72 else 0.0
            gate = request * (hinge_prob + 0.45 * transition_prob + learned_override)
            raw = float(np.mean(hinge_raw_segments[seg_x, :, seg_z]))
            if gate >= 0.14 and raw >= 0.84:
                for y in range(ny):
                    if y != center_y:
                        material[cut_x0:cut_x1, y, z0:z1] = 0
    return _keep_largest_component(material)


def _decode_fact_hinge_material(
    hinge_strength_segments: np.ndarray,
    roles: np.ndarray,
    size_xyz: tuple[int, int, int],
    segment_size_xyz: tuple[int, int, int],
    target_edge_y: int,
) -> np.ndarray:
    material = np.ones(size_xyz, dtype=int)
    nx, ny, nz = size_xyz
    sx, _sy, sz = segment_size_xyz
    protected_side_high = target_edge_y >= (ny - 1) / 2.0

    for seg_x in range(hinge_strength_segments.shape[0]):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, nx)
        for seg_z in range(hinge_strength_segments.shape[2]):
            z0 = seg_z * sz
            z1 = min((seg_z + 1) * sz, nz)
            role = int(np.max(roles[seg_x, :, seg_z]))
            ratio = float(np.max(hinge_strength_segments[seg_x, :, seg_z]))
            if role < 2 or ratio <= 0.0:
                continue

            removable_rows = max(ny - 2, 0)
            remove_count = int(np.floor(np.clip(ratio, 0.0, 0.6) * ny + 1e-9))
            remove_count = min(remove_count, removable_rows)
            if remove_count <= 0:
                continue

            if protected_side_high:
                rows_to_remove = range(1, 1 + remove_count)
            else:
                rows_to_remove = range(ny - 1 - remove_count, ny - 1)
            cut_x0, cut_x1 = _interior_cut_span(x0, x1)
            for y in rows_to_remove:
                material[cut_x0:cut_x1, y, z0:z1] = 0

    _fill_panel_boundaries(material)
    return _keep_largest_component(material)


def _fill_panel_boundaries(material: np.ndarray) -> None:
    # Keep rails and end caps intact so notches behave like hinges, not fractures.
    material[0, :, :] = 1
    material[-1, :, :] = 1
    material[:, 0, :] = 1
    material[:, -1, :] = 1


def _decode_hinge_material(
    hole_ratio_segments: np.ndarray,
    size_xyz: tuple[int, int, int],
    segment_size_xyz: tuple[int, int, int],
    target_edge_y: int,
) -> np.ndarray:
    material = np.ones(size_xyz, dtype=int)
    nx, ny, nz = size_xyz
    sx, sy, sz = segment_size_xyz
    protected_side_high = target_edge_y >= (ny - 1) / 2.0

    for seg_x in range(hole_ratio_segments.shape[0]):
        x0 = seg_x * sx
        x1 = min((seg_x + 1) * sx, nx)
        for seg_z in range(hole_ratio_segments.shape[2]):
            z0 = seg_z * sz
            z1 = min((seg_z + 1) * sz, nz)
            # Use the strongest requested thinning across y-segments. For the
            # current 30x5x1 setup there is only one y segment.
            ratio = float(np.max(hole_ratio_segments[seg_x, :, seg_z]))
            removable_rows = max(ny - 2, 0)
            remove_count = int(np.floor(np.clip(ratio, 0.0, 0.6) * ny + 1e-9))
            remove_count = min(remove_count, removable_rows)
            if remove_count <= 0:
                continue

            # Keep both y-boundary rails intact. Earlier versions removed
            # y=0 or y=ny-1 directly, which made the sheet look split into two
            # strips along a line parallel to y after strong bending.
            if protected_side_high:
                rows_to_remove = range(1, 1 + remove_count)
            else:
                rows_to_remove = range(ny - 1 - remove_count, ny - 1)
            cut_x0, cut_x1 = _interior_cut_span(x0, x1)
            for y in rows_to_remove:
                material[cut_x0:cut_x1, y, z0:z1] = 0

    return _keep_largest_component(material)


def _interior_cut_span(x0: int, x1: int) -> tuple[int, int]:
    """Keep bridge voxels at segment ends so a notch reconnects after the cut."""
    if x1 - x0 >= 3:
        return x0 + 1, x1 - 1
    if x1 - x0 == 2:
        return x0, x0 + 1
    return x0, x1


def decode_morph_cppn_segmented_2d(params: np.ndarray, config) -> tuple[np.ndarray, np.ndarray]:
    params = np.asarray(params, dtype=float)
    morph_count = morphology_cppn_param_count(config.optimization.cppn_hidden_nodes)
    material = decode_morphology_cppn(
        params[:morph_count],
        config.nx,
        config.ny,
        config.nz,
        hidden_nodes=config.optimization.cppn_hidden_nodes,
        material_threshold=config.optimization.material_threshold,
        preserve_sheet_frame=config.optimization.preserve_sheet_frame,
    )

    segment_shape = _segment_shape((config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    segment_count = int(np.prod(segment_shape))
    if params.shape != (morph_count + 2 * segment_count,):
        raise ValueError(f"morph_cppn_segmented_2d expects {morph_count + 2 * segment_count} params, got {params.shape}.")

    theta_sign = params[morph_count : morph_count + segment_count].reshape(segment_shape)
    phi_segments = params[morph_count + segment_count :].reshape(segment_shape)
    theta_segments = np.where(theta_sign >= 0.0, 0.0, np.pi)
    theta = _expand_segments(theta_segments, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    phi = _expand_segments(phi_segments, (config.nx, config.ny, config.nz), config.optimization.material_segment_size)
    return material, legacy_angles_to_unit(theta, phi)


def decode_morphology_cppn(
    params: np.ndarray,
    nx: int,
    ny: int,
    nz: int,
    hidden_nodes: int,
    material_threshold: float,
    preserve_sheet_frame: bool,
) -> np.ndarray:
    expected = morphology_cppn_param_count(hidden_nodes)
    if params.shape != (expected,):
        raise ValueError(f"morphology cppn expects {expected} params, got shape {params.shape}.")

    cursor = 0
    w1 = params[cursor : cursor + 5 * hidden_nodes].reshape(5, hidden_nodes)
    cursor += 5 * hidden_nodes
    b1 = params[cursor : cursor + hidden_nodes]
    cursor += hidden_nodes
    w2 = params[cursor : cursor + hidden_nodes].reshape(hidden_nodes, 1)
    cursor += hidden_nodes
    b2 = params[cursor]
    logits = (np.tanh(_cppn_inputs(nx, ny, nz) @ w1 + b1) @ w2 + b2).reshape(nx, ny, nz)
    material = (logits > material_threshold).astype(int)
    return _apply_sheet_topology_guard(material, 0, None, preserve_sheet_frame)


def _segment_shape(size_xyz: tuple[int, int, int], segment_size_xyz: tuple[int, int, int]) -> tuple[int, int, int]:
    return tuple((size + step - 1) // step for size, step in zip(size_xyz, segment_size_xyz))


def _expand_segments(values: np.ndarray, size_xyz: tuple[int, int, int], segment_size_xyz: tuple[int, int, int]) -> np.ndarray:
    expanded = np.zeros(size_xyz, dtype=float)
    sx, sy, sz = segment_size_xyz
    for x in range(size_xyz[0]):
        for y in range(size_xyz[1]):
            for z in range(size_xyz[2]):
                expanded[x, y, z] = values[x // sx, y // sy, z // sz]
    return expanded


def _cppn_inputs(nx: int, ny: int, nz: int) -> np.ndarray:
    xs = np.linspace(-1.0, 1.0, nx)
    ys = np.linspace(-1.0, 1.0, ny)
    zs = np.linspace(-1.0, 1.0, nz) if nz > 1 else np.array([0.0])
    rows = []
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for k, z in enumerate(zs):
                distance = np.sqrt(x * x + y * y + z * z)
                rows.append([x, y, z, distance, 1.0])
    return np.asarray(rows, dtype=float)


def _apply_sheet_topology_guard(
    material: np.ndarray,
    fixed_x_index: int,
    target_edge_y: int | None,
    preserve_sheet_frame: bool,
) -> np.ndarray:
    """Match the legacy pipeline by keeping one connected morphology."""
    material = material.copy()
    if preserve_sheet_frame:
        _fill_sheet_frame(material)

    material = _keep_largest_component(material)
    if preserve_sheet_frame:
        _fill_sheet_frame(material)
    return material


def _fill_sheet_frame(material: np.ndarray) -> None:
    material[0, :, :] = 1
    material[-1, :, :] = 1
    material[:, 0, :] = 1
    material[:, -1, :] = 1


def _keep_largest_component(material: np.ndarray) -> np.ndarray:
    kept = np.zeros_like(material)
    visited = np.zeros_like(material, dtype=bool)
    best: list[tuple[int, int, int]] = []
    nx, ny, nz = material.shape
    for seed in np.argwhere(material > 0):
        x, y, z = (int(value) for value in seed)
        if visited[x, y, z]:
            continue
        component = []
        stack = [(x, y, z)]
        while stack:
            cx, cy, cz = stack.pop()
            if visited[cx, cy, cz]:
                continue
            visited[cx, cy, cz] = True
            if material[cx, cy, cz] <= 0:
                continue
            component.append((cx, cy, cz))
            for nx_i, ny_i, nz_i in (
                (cx + 1, cy, cz),
                (cx - 1, cy, cz),
                (cx, cy + 1, cz),
                (cx, cy - 1, cz),
                (cx, cy, cz + 1),
                (cx, cy, cz - 1),
            ):
                if 0 <= nx_i < nx and 0 <= ny_i < ny and 0 <= nz_i < nz:
                    if not visited[nx_i, ny_i, nz_i] and material[nx_i, ny_i, nz_i] > 0:
                        stack.append((nx_i, ny_i, nz_i))
        if len(component) > len(best):
            best = component
    for loc in best:
        kept[loc] = 1
    return kept


def compute_magnetization_roughness(M_dirs: np.ndarray) -> float:
    rough = 0.0
    count = 0
    nx, ny, nz, _ = M_dirs.shape
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                for di, dj, dk in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    ni, nj, nk = i + di, j + dj, k + dk
                    if ni < nx and nj < ny and nk < nz:
                        rough += float(np.sum((M_dirs[i, j, k] - M_dirs[ni, nj, nk]) ** 2))
                        count += 1
    return rough / max(count, 1)


def write_magnetization_csv(path: str | Path, M_dirs: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["voxel_id", "i", "j", "k", "mx", "my", "mz"])
        voxel_id = 0
        nx, ny, nz, _ = M_dirs.shape
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    mx, my, mz = M_dirs[i, j, k]
                    writer.writerow([voxel_id, i, j, k, mx, my, mz])
                    voxel_id += 1

from __future__ import annotations

from pathlib import Path
from collections.abc import Iterable
import json

import numpy as np


ACTIVE_MAGNETIZATION_THRESHOLD = 0.08


VIEW_SPECS = {
    "sideXZ": (0, -90),
    "side2XZ": (0, 90),
    "topXY": (90, -90),
    "topYZ": (0, 0),
    "isometric": (28, -55),
    "isometric2": (28, 125),
}


def make_target_positions(initial_positions: np.ndarray, target_z: np.ndarray) -> np.ndarray:
    target_positions = initial_positions.copy()
    for i in range(initial_positions.shape[0]):
        target_positions[i, :, :, 2] = target_z[i]
    return target_positions


def render_views(
    points: np.ndarray,
    output_dir: str | Path,
    prefix: str,
    target_points: np.ndarray | None = None,
    initial_points: np.ndarray | None = None,
    title: str | None = None,
    view_names: Iterable[str] | None = None,
) -> None:
    """Render point-cloud images matching the old project view names."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(points, dtype=float).reshape((-1, 3))
    init = None if initial_points is None else np.asarray(initial_points, dtype=float).reshape((-1, 3))
    target = None if target_points is None else np.asarray(target_points, dtype=float).reshape((-1, 3))
    all_pts = [pts]
    if init is not None:
        all_pts.append(init)
    if target is not None:
        all_pts.append(target)
    limits_pts = np.vstack(all_pts)

    selected_views = VIEW_SPECS if view_names is None else {name: VIEW_SPECS[name] for name in view_names}

    for view_name, (elev, azim) in selected_views.items():
        fig = plt.figure(figsize=(6.4, 5.2))
        ax = fig.add_subplot(111, projection="3d")

        if init is not None:
            ax.scatter(init[:, 0], init[:, 1], init[:, 2], color="lightgray", s=12, alpha=0.35, label="initial")

        if target is not None:
            ax.scatter(
                target[:, 0],
                target[:, 1],
                target[:, 2],
                color="crimson",
                s=24,
                alpha=0.72,
                depthshade=True,
                label="desired",
            )

        scatter = ax.scatter(
            pts[:, 0],
            pts[:, 1],
            pts[:, 2],
            c=pts[:, 2],
            cmap="viridis",
            s=34,
            depthshade=True,
            label="simulated" if init is not None else "target",
        )

        ax.view_init(elev=elev, azim=azim)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        if title:
            ax.set_title(title)
        _set_axes_equal(ax, limits_pts)
        ax.legend(loc="upper left")
        fig.colorbar(scatter, ax=ax, shrink=0.62, pad=0.08, label="z")
        fig.tight_layout()
        fig.savefig(output_dir / f"{prefix}_{view_name}.png", dpi=220)
        plt.close(fig)


def render_interactive_viewer(result: dict, output_path: str | Path, title: str = "Magnetic sheet viewer") -> None:
    """Write a self-contained browser viewer for the best design.

    The viewer intentionally uses plain JavaScript/canvas so it can be opened
    again later without a Python server or external CDN.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = _viewer_payload(result, title)
    html = _viewer_html(json.dumps(payload, ensure_ascii=False))
    output_path.write_text(html, encoding="utf-8")


def _viewer_payload(result: dict, title: str) -> dict:
    material = np.asarray(result["material"], dtype=int)
    initial = np.asarray(result["initial_positions"], dtype=float)
    final = np.asarray(result["final_positions"], dtype=float)
    target = np.asarray(result.get("target_positions"), dtype=float)
    M_dirs = np.asarray(result["magnetization_vectors"], dtype=float)
    M_strength = np.asarray(result.get("magnetization_strength", np.ones_like(material, dtype=float)), dtype=float)
    config = result["config"]
    b_vec = np.asarray(config["magnetics"].get("B", [0.0, 0.0, result.get("B_magnitude", 0.0)]), dtype=float)
    if np.linalg.norm(b_vec) <= 1e-12:
        b_vec = np.asarray([0.0, 0.0, result.get("B_magnitude", 0.0)], dtype=float)
    b_unit = b_vec / max(float(np.linalg.norm(b_vec)), 1e-12)
    segment_size = tuple(config["optimization"].get("material_segment_size", [material.shape[0], material.shape[1], material.shape[2]]))
    segment_shape = tuple((size + step - 1) // step for size, step in zip(material.shape, segment_size))

    roles, role_names = _fact_roles_for_viewer(result, segment_shape)
    voxels = []
    arrow_acc: dict[int, dict[str, np.ndarray | int]] = {}
    for x in range(material.shape[0]):
        for y in range(material.shape[1]):
            for z in range(material.shape[2]):
                seg_xyz = tuple(
                    min(index // step, segment_shape[axis] - 1)
                    for axis, (index, step) in enumerate(zip((x, y, z), segment_size))
                )
                segment_id = int(np.ravel_multi_index(seg_xyz, segment_shape))
                role = int(roles[seg_xyz])
                is_material = int(material[x, y, z]) > 0
                point = final[x, y, z] if is_material else initial[x, y, z]
                mx, my, mz = M_dirs[x, y, z]
                strength = float(M_strength[x, y, z]) if is_material else 0.0
                torque = np.cross(np.asarray([mx, my, mz], dtype=float) * strength, b_vec)
                voxels.append(
                    {
                        "x": float(point[0]),
                        "y": float(point[1]),
                        "z": float(point[2]),
                        "ix": int(x),
                        "iy": int(y),
                        "iz": int(z),
                        "material": bool(is_material),
                        "segment": segment_id,
                        "role": role,
                        "mx": float(mx),
                        "my": float(my),
                        "mz": float(mz),
                        "m_strength": strength,
                        "tx": float(torque[0]),
                        "ty": float(torque[1]),
                        "tz": float(torque[2]),
                    }
                )
                if is_material and strength >= ACTIVE_MAGNETIZATION_THRESHOLD:
                    acc = arrow_acc.setdefault(
                        segment_id,
                        {
                            "count": 0,
                            "pos": np.zeros(3, dtype=float),
                            "vec": np.zeros(3, dtype=float),
                            "torque": np.zeros(3, dtype=float),
                            "role": role,
                            "strength": 0.0,
                        },
                    )
                    acc["count"] = int(acc["count"]) + 1
                    acc["pos"] = np.asarray(acc["pos"]) + final[x, y, z]
                    acc["vec"] = np.asarray(acc["vec"]) + M_dirs[x, y, z] * strength
                    acc["torque"] = np.asarray(acc["torque"]) + torque
                    acc["strength"] = float(acc["strength"]) + strength

    arrows = []
    torque_arrows = []
    for segment_id, acc in arrow_acc.items():
        count = int(acc["count"])
        if count <= 0:
            continue
        pos = np.asarray(acc["pos"], dtype=float) / count
        vec = np.asarray(acc["vec"], dtype=float) / count
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-12:
            continue
        vec = vec / norm
        arrows.append(
            {
                "x": float(pos[0]),
                "y": float(pos[1]),
                "z": float(pos[2]),
                "mx": float(vec[0]),
                "my": float(vec[1]),
                "mz": float(vec[2]),
                "segment": int(segment_id),
                "role": int(acc["role"]),
                "count": count,
                "strength": float(acc["strength"]) / count,
            }
        )
        torque = np.asarray(acc["torque"], dtype=float) / count
        torque_norm = float(np.linalg.norm(torque))
        if torque_norm > 1e-12:
            torque = torque / torque_norm
            torque_arrows.append(
                {
                    "x": float(pos[0]),
                    "y": float(pos[1]),
                    "z": float(pos[2]),
                    "mx": float(torque[0]),
                    "my": float(torque[1]),
                    "mz": float(torque[2]),
                    "segment": int(segment_id),
                    "role": int(acc["role"]),
                    "count": count,
                }
            )

    active_target = target[material > 0] if target.size else np.zeros((0, 3))
    return {
        "title": title,
        "reward": float(result["reward"]),
        "shape_error": float(result["shape_error"]),
        "B_magnitude": float(result.get("B_magnitude", result["config"]["magnetics"]["B"][2])),
        "parameterization": config["optimization"]["parameterization"],
        "B_vector": [float(v) for v in b_vec],
        "B_unit": [float(v) for v in b_unit],
        "role_names": role_names,
        "voxels": voxels,
        "arrows": arrows,
        "torque_arrows": torque_arrows,
        "target": [[float(v) for v in row] for row in active_target.reshape((-1, 3))],
    }


def _fact_roles_for_viewer(result: dict, segment_shape: tuple[int, int, int]) -> tuple[np.ndarray, dict[str, str]]:
    config = result["config"]
    parameterization = str(config["optimization"].get("parameterization", ""))
    if parameterization.startswith("fact_") or parameterization in (
        "articulated_planar_hinge_panel",
        "articulated_width_hinge_panel",
        "articulated_width_mode_hinge_panel",
    ):
        from .config import ExperimentConfig, GeometryConfig, BoundaryConfig, MaterialConfig, MagneticsConfig, TargetConfig, RewardConfig, OptimizationConfig
        from .magnetization import fact_segment_roles, learned_articulated_segment_roles

        cfg = ExperimentConfig(
            geometry=GeometryConfig(**config["geometry"]),
            boundary=BoundaryConfig(**config["boundary"]),
            material=MaterialConfig(**config["material"]),
            magnetics=MagneticsConfig(**config["magnetics"]),
            target=TargetConfig(**config["target"]),
            reward=RewardConfig(**config["reward"]),
            optimization=OptimizationConfig(**config["optimization"]),
        )
        params = np.asarray(result.get("design_params", result.get("params", [])), dtype=float)
        if parameterization in (
            "articulated_planar_hinge_panel",
            "articulated_width_hinge_panel",
            "articulated_width_mode_hinge_panel",
        ) and params.size >= 3 * int(np.prod(segment_shape)):
            roles, _allowed, _probs = learned_articulated_segment_roles(params, cfg, segment_shape)
        else:
            roles, _allowed = fact_segment_roles(cfg, segment_shape)
    else:
        roles = np.ones(segment_shape, dtype=int)
        params = np.asarray(result.get("design_params", result.get("params", [])), dtype=float)
        segment_count = int(np.prod(segment_shape))
        if params.size >= 3 * segment_count:
            holes = params[2 * segment_count : 3 * segment_count].reshape(segment_shape)
            roles = np.where(holes > 0.12, 3, 1)
    return roles, {"0": "protected panel", "1": "panel", "2": "transition", "3": "hinge"}


def _viewer_html(payload_json: str) -> str:
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Magnetic Sheet Viewer</title>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; background: #f7f7f4; color: #202124; }}
    header {{ padding: 14px 18px; border-bottom: 1px solid #ddd; background: white; }}
    h1 {{ margin: 0 0 6px; font-size: 18px; }}
    .meta {{ font-size: 13px; color: #555; display: flex; gap: 18px; flex-wrap: wrap; }}
    #toolbar {{ padding: 10px 18px; display: flex; gap: 14px; align-items: center; flex-wrap: wrap; background: #fff; border-bottom: 1px solid #ddd; }}
    button {{ padding: 7px 10px; border: 1px solid #bbb; background: #fff; border-radius: 6px; cursor: pointer; }}
    button.active {{ background: #174ea6; color: white; border-color: #174ea6; }}
    label {{ font-size: 13px; }}
    canvas {{ display: block; width: 100vw; height: calc(100vh - 116px); background: #fbfbf8; }}
    .legend {{ display: flex; gap: 10px; align-items: center; font-size: 13px; flex-wrap: wrap; }}
    .chip {{ display: inline-flex; gap: 5px; align-items: center; }}
    .swatch {{ width: 11px; height: 11px; border-radius: 2px; display: inline-block; border: 1px solid rgba(0,0,0,.18); }}
  </style>
</head>
<body>
  <header>
    <h1 id="title"></h1>
    <div class="meta" id="meta"></div>
  </header>
  <div id="toolbar">
    <button id="toggleArrows" class="active">显示磁化箭头</button>
    <button id="toggleTorque" class="active">显示力矩 M×B</button>
    <button id="toggleB" class="active">显示外磁场 B</button>
    <button id="toggleTarget" class="active">显示目标点</button>
    <button id="resetView">重置视角</button>
    <label>绕 z 轴旋转 <input id="yaw" type="range" min="-180" max="180" value="-45"></label>
    <label>俯仰 <input id="pitch" type="range" min="-80" max="80" value="25"></label>
    <div class="legend" id="legend"></div>
  </div>
  <canvas id="view"></canvas>
  <script>
    const DATA = {payload_json};
    const colors = {{0:"#3b5bdb",1:"#4f9d69",2:"#f2a93b",3:"#d9480f",hole:"#b9b9b9",target:"#c7254e",arrow:"#111827",torque:"#7b2cbf",bfield:"#0b7285"}};
    const canvas = document.getElementById("view");
    const ctx = canvas.getContext("2d");
    let showArrows = true, showTorque = true, showB = true, showTarget = true;
    let yaw = -45 * Math.PI / 180, pitch = 25 * Math.PI / 180;
    let dragging = false, lastX = 0, lastY = 0;

    document.getElementById("title").textContent = DATA.title;
    document.getElementById("meta").innerHTML =
      `<span>parameterization: ${{DATA.parameterization}}</span><span>shape_error: ${{DATA.shape_error.toFixed(6)}}</span><span>B: ${{DATA.B_magnitude.toFixed(5)}} T</span><span>arrows: ${{DATA.arrows.length}}</span>`;
    document.getElementById("legend").innerHTML =
      `<span class="chip"><span class="swatch" style="background:${{colors[0]}}"></span>protected</span>
       <span class="chip"><span class="swatch" style="background:${{colors[1]}}"></span>panel</span>
       <span class="chip"><span class="swatch" style="background:${{colors[2]}}"></span>transition</span>
       <span class="chip"><span class="swatch" style="background:${{colors[3]}}"></span>hinge</span>
       <span class="chip"><span class="swatch" style="background:${{colors.hole}}"></span>hole</span>
       <span class="chip"><span class="swatch" style="background:${{colors.arrow}}"></span>M</span>
       <span class="chip"><span class="swatch" style="background:${{colors.torque}}"></span>M×B</span>
       <span class="chip"><span class="swatch" style="background:${{colors.bfield}}"></span>B</span>`;

    function resize() {{
      const dpr = window.devicePixelRatio || 1;
      canvas.width = Math.floor(canvas.clientWidth * dpr);
      canvas.height = Math.floor(canvas.clientHeight * dpr);
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw();
    }}
    window.addEventListener("resize", resize);

    function rotate(p) {{
      const cy = Math.cos(yaw), sy = Math.sin(yaw);
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      let x = p.x * cy - p.y * sy;
      let y = p.x * sy + p.y * cy;
      let z = p.z;
      let yy = y * cp - z * sp;
      let zz = y * sp + z * cp;
      return {{x, y: yy, z: zz}};
    }}

    const allPoints = DATA.voxels.map(v => ({{x:v.x,y:v.y,z:v.z}})).concat(DATA.target.map(p => ({{x:p[0],y:p[1],z:p[2]}})));
    const center = allPoints.reduce((a,p)=>({{x:a.x+p.x,y:a.y+p.y,z:a.z+p.z}}), {{x:0,y:0,z:0}});
    center.x /= allPoints.length; center.y /= allPoints.length; center.z /= allPoints.length;
    const radius = Math.max(...allPoints.map(p => Math.hypot(p.x-center.x,p.y-center.y,p.z-center.z)), 1e-9);

    function project(p) {{
      const q = rotate({{x:p.x-center.x, y:p.y-center.y, z:p.z-center.z}});
      const scale = 0.42 * Math.min(canvas.clientWidth, canvas.clientHeight) / radius;
      return {{x: canvas.clientWidth/2 + q.x*scale, y: canvas.clientHeight/2 - q.y*scale, z:q.z, scale}};
    }}

    function drawArrow(from, vec, len, color, width=1.7) {{
      const a = project(from);
      const to = {{x: from.x + vec.mx*len, y: from.y + vec.my*len, z: from.z + vec.mz*len}};
      const b = project(to);
      ctx.strokeStyle = color; ctx.fillStyle = color; ctx.lineWidth = width;
      ctx.beginPath(); ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
      const ang = Math.atan2(b.y-a.y,b.x-a.x);
      ctx.beginPath();
      ctx.moveTo(b.x,b.y);
      ctx.lineTo(b.x-8*Math.cos(ang-0.45), b.y-8*Math.sin(ang-0.45));
      ctx.lineTo(b.x-8*Math.cos(ang+0.45), b.y-8*Math.sin(ang+0.45));
      ctx.closePath(); ctx.fill();
    }}

    function draw() {{
      ctx.clearRect(0,0,canvas.clientWidth,canvas.clientHeight);
      const items = DATA.voxels.map(v => ({{kind:"voxel", data:v, p:project(v)}}));
      if (showTarget) DATA.target.forEach(p => items.push({{kind:"target", data:p, p:project({{x:p[0],y:p[1],z:p[2]}})}}));
      items.sort((a,b)=>a.p.z-b.p.z);
      for (const item of items) {{
        if (item.kind === "target") {{
          ctx.fillStyle = colors.target; ctx.globalAlpha = 0.38;
          ctx.beginPath(); ctx.arc(item.p.x,item.p.y,4,0,Math.PI*2); ctx.fill(); ctx.globalAlpha = 1;
          continue;
        }}
        const v = item.data;
        ctx.fillStyle = v.material ? colors[v.role] : colors.hole;
        ctx.globalAlpha = v.material ? 0.92 : 0.28;
        ctx.beginPath(); ctx.arc(item.p.x,item.p.y,v.material?5:3,0,Math.PI*2); ctx.fill();
        ctx.globalAlpha = 1;
      }}
      if (showArrows) {{
        const len = radius * 0.095;
        DATA.arrows.forEach(a => drawArrow({{x:a.x,y:a.y,z:a.z}}, a, len, colors.arrow, 1.7));
      }}
      if (showTorque) {{
        const len = radius * 0.085;
        DATA.torque_arrows.forEach(a => drawArrow({{x:a.x,y:a.y,z:a.z}}, a, len, colors.torque, 1.5));
      }}
      if (showB) {{
        const len = radius * 0.24;
        const b = DATA.B_unit || [0,0,1];
        const from = {{x:center.x - b[0]*len*0.55, y:center.y - b[1]*len*0.55, z:center.z - b[2]*len*0.55}};
        drawArrow(from, {{mx:b[0], my:b[1], mz:b[2]}}, len, colors.bfield, 3.0);
      }}
    }}

    document.getElementById("toggleArrows").onclick = (e) => {{ showArrows = !showArrows; e.target.classList.toggle("active", showArrows); draw(); }};
    document.getElementById("toggleTorque").onclick = (e) => {{ showTorque = !showTorque; e.target.classList.toggle("active", showTorque); draw(); }};
    document.getElementById("toggleB").onclick = (e) => {{ showB = !showB; e.target.classList.toggle("active", showB); draw(); }};
    document.getElementById("toggleTarget").onclick = (e) => {{ showTarget = !showTarget; e.target.classList.toggle("active", showTarget); draw(); }};
    document.getElementById("resetView").onclick = () => {{ yaw=-45*Math.PI/180; pitch=25*Math.PI/180; document.getElementById("yaw").value=-45; document.getElementById("pitch").value=25; draw(); }};
    document.getElementById("yaw").oninput = (e) => {{ yaw = Number(e.target.value)*Math.PI/180; draw(); }};
    document.getElementById("pitch").oninput = (e) => {{ pitch = Number(e.target.value)*Math.PI/180; draw(); }};
    canvas.onmousedown = (e) => {{ dragging=true; lastX=e.clientX; lastY=e.clientY; }};
    window.onmouseup = () => dragging=false;
    window.onmousemove = (e) => {{
      if (!dragging) return;
      yaw += (e.clientX-lastX)*0.01; pitch += (e.clientY-lastY)*0.01;
      pitch = Math.max(-1.35, Math.min(1.35, pitch));
      lastX=e.clientX; lastY=e.clientY;
      document.getElementById("yaw").value = Math.round(yaw*180/Math.PI);
      document.getElementById("pitch").value = Math.round(pitch*180/Math.PI);
      draw();
    }};
    resize();
  </script>
</body>
</html>"""


def _set_axes_equal(ax, points: np.ndarray) -> None:
    mins = points.min(axis=0)
    maxs = points.max(axis=0)
    centers = (mins + maxs) / 2.0
    radius = max(float(np.max(maxs - mins)) / 2.0, 1e-9)
    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)

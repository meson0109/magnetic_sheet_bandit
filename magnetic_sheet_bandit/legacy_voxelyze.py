from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import math
import os
import re
import signal
import subprocess
import sys
import time

import numpy as np

from .config import ExperimentConfig


def _legacy_repo_root() -> Path:
    return Path(__file__).resolve().parents[2] / "data_driven_magnetic_soft_material_design-main"


def _import_legacy_modules():
    legacy_root = _legacy_repo_root()
    if str(legacy_root) not in sys.path:
        sys.path.insert(0, str(legacy_root))
    from src.base import Env, Sim
    from tools.read_write_voxelyze import write_magnetic_profile, write_voxelyze_file

    return Env, Sim, write_voxelyze_file, write_magnetic_profile


class _FakeGenotype:
    def __init__(self, size_xyz: tuple[int, int, int]) -> None:
        self.orig_size_xyz = size_xyz
        self.to_phenotype_mapping = {
            "material": {"tag": "<Data>", "env_kws": None, "params": None, "param_tags": None},
            "Mtheta": {"tag": "<Mtheta>", "env_kws": None, "params": None, "param_tags": None},
            "Mphi": {"tag": "<Mphi>", "env_kws": None, "params": None, "param_tags": None},
        }


class _FakeIndividual:
    def __init__(
        self,
        individual_id: int,
        material: np.ndarray,
        Mtheta: np.ndarray,
        Mphi: np.ndarray,
        Mpervol_scale: np.ndarray | None = None,
    ) -> None:
        self.id = individual_id
        self.genotype = _FakeGenotype(tuple(material.shape))
        if Mpervol_scale is None:
            Mpervol_scale = np.ones_like(material, dtype=float)
        self.designParameters = {
            "material": material,
            "Mtheta": Mtheta,
            "Mphi": Mphi,
            "Mpervol_scale": np.asarray(Mpervol_scale, dtype=float),
        }
        num_voxels = int(np.prod(material.shape))
        mapping = np.full(num_voxels, -1, dtype=int)
        vox_idx = 0
        flat_idx = 0
        for z in range(material.shape[2]):
            for y in range(material.shape[1]):
                for x in range(material.shape[0]):
                    if material[x, y, z] > 0:
                        mapping[flat_idx] = vox_idx
                        vox_idx += 1
                    flat_idx += 1
        self.mappingGlobal2Voxelyze = mapping
        self.isVoxelMap = (mapping >= 0).astype(int)


def magnetization_vectors_to_legacy_angles(M_dirs: np.ndarray, direction: str = "2D") -> tuple[np.ndarray, np.ndarray]:
    """Convert unit vectors to the original code's Mtheta/Mphi convention."""
    mx = M_dirs[..., 0]
    my = M_dirs[..., 1]
    mz = M_dirs[..., 2]

    if direction == "2D":
        mxz_norm = np.maximum(np.sqrt(mx**2 + mz**2), 1e-12)
        mx_p = mx / mxz_norm
        mz_p = mz / mxz_norm
        Mtheta = np.where(mx_p >= 0.0, 0.0, math.pi)
        Mphi = np.arccos(np.clip(mz_p, -1.0, 1.0))
        return Mtheta, Mphi

    Mtheta = np.arctan2(my, mx)
    Mphi = np.arccos(np.clip(mz, -1.0, 1.0))
    return Mtheta, Mphi


def make_legacy_args(config: ExperimentConfig, run_directory: Path, run_name: str) -> SimpleNamespace:
    return SimpleNamespace(
        desired_shape="triangleWave",
        fitness_calc_type="positionMSE",
        run_directory=str(run_directory),
        run_name=run_name,
        ind_size=(config.nx, config.ny, config.nz),
        max_ind_1ex=7,
        isFixedFromOneEnd=1,
        isFixedFromBothEnd=0,
        isFixedFromTop=0,
        isFixedFromBottom=0,
        isFixedFromBothTopBottom=0,
        isFloorEnabled=0,
        FloorSlope=0.0,
        encoding_type="morph_CPPN_mag_direct",
        magnetization_direction="2D",
        controller_type="quasi-static",
        quasi_static_B_magnitude=float(config.magnetics.B[2]),
        IsMagForceOn=1,
        M_pervol=20e3,
        CaseMaxMinPosZ=0,
        KinEThreshold=1e-15,
        save_position=1,
        save_orientation=0,
        save_velocity=0,
        save_angular_velocity=0,
        save_strain_energy=1,
        save_kinetic_energy=0,
        save_pressure=0,
        save_force=0,
        record_video=0,
        create_history=0,
        history_bandwidth=1,
        video_bandwidth=1,
        lattice_dim=config.geometry.voxel_size,
        voxel_color=(0.0, 0.0, 0.0, 1.0),
        modulus=config.material.young_modulus,
        density=config.material.density,
        poissons=config.material.poisson_ratio,
        FrictionStatic=1.0,
        FrictionDynamic=0.5,
        dt_frac=0.9,
        DampingBondZ=1.0,
        ColBondZ=0.8,
        SlowBondZ=0.01,
        sim_time=1.0,
    )


def prepare_run_dirs(run_directory: Path) -> None:
    for name in ("voxelyzeFiles", "fitnessFiles", "tempFiles"):
        (run_directory / name).mkdir(parents=True, exist_ok=True)


def read_positions_xml(path: Path) -> dict[int, np.ndarray]:
    positions: dict[int, np.ndarray] = {}
    current_voxel = None
    patterns = {
        "num": re.compile(r"<Voxel num: >(.+)</Voxel num: >"),
        "x": re.compile(r"<Voxel x: >(.+)</Voxel x: >"),
        "y": re.compile(r"<Voxel y: >(.+)</Voxel y: >"),
        "z": re.compile(r"<Voxel z: >(.+)</Voxel z: >"),
    }
    for line in path.read_text(encoding="ISO-8859-1", errors="ignore").splitlines():
        if match := patterns["num"].search(line):
            current_voxel = int(match.group(1))
            positions[current_voxel] = np.full(3, np.nan, dtype=float)
        elif current_voxel is not None and (match := patterns["x"].search(line)):
            positions[current_voxel][0] = float(match.group(1))
        elif current_voxel is not None and (match := patterns["y"].search(line)):
            positions[current_voxel][1] = float(match.group(1))
        elif current_voxel is not None and (match := patterns["z"].search(line)):
            positions[current_voxel][2] = float(match.group(1))
    if any(np.isnan(pos).any() for pos in positions.values()):
        raise ValueError(f"Could not parse all voxel positions from {path}")
    return positions


def parsed_positions_to_grid(
    parsed_positions: dict[int, np.ndarray],
    mapping_global_to_voxelyze: np.ndarray,
    size_xyz: tuple[int, int, int],
    fallback_positions: np.ndarray,
) -> np.ndarray:
    positions = fallback_positions.copy()
    nx, ny, nz = size_xyz
    for global_idx, vox_idx in enumerate(mapping_global_to_voxelyze):
        if vox_idx >= 0 and int(vox_idx) in parsed_positions:
            # The legacy code counts global voxels with x changing fastest:
            # for z, for y, for x. Do not use NumPy's default flatten order
            # here, otherwise Voxelyze positions get written back to the
            # wrong (x, y, z) cell and the rendered sheet looks torn apart.
            x = global_idx % nx
            y = (global_idx // nx) % ny
            z = global_idx // (nx * ny)
            if z < nz:
                positions[x, y, z] = parsed_positions[int(vox_idx)]
    return positions


class LegacyVoxelyzeEvaluator:
    """Bridge from the new bandit code to the original Voxelyze file format."""

    def __init__(self, config: ExperimentConfig, workdir: str | Path, executable: str | Path, run_name: str = "banditTriangle") -> None:
        Env, Sim, write_voxelyze_file, write_magnetic_profile = _import_legacy_modules()
        self.config = config
        self.workdir = Path(workdir).resolve()
        self.run_name = run_name
        self.executable = Path(executable)
        self.args = make_legacy_args(config, self.workdir, run_name)
        self.sim = Sim(
            self_collisions_enabled=True,
            simulation_time=self.args.sim_time,
            dt_frac=self.args.dt_frac,
            stop_condition=2,
            fitness_eval_init_time=5e-3,
            equilibrium_mode=1,
        )
        self.env = Env(
            gravity_enabled=1,
            temp_enabled=1,
            floor_enabled=0,
            lattice_dimension=config.geometry.voxel_size,
            time_between_traces=0,
        )
        self.write_voxelyze_file = write_voxelyze_file
        self.write_magnetic_profile = write_magnetic_profile
        prepare_run_dirs(self.workdir)

        if not self.executable.is_file():
            raise FileNotFoundError(f"Voxelyze executable not found: {self.executable}")

    def simulate(
        self,
        individual_id: int,
        M_dirs: np.ndarray,
        material: np.ndarray,
        M_strength: np.ndarray | None = None,
        timeout_s: int = 120,
    ) -> np.ndarray:
        Mtheta, Mphi = magnetization_vectors_to_legacy_angles(M_dirs, self.args.magnetization_direction)
        if M_strength is None:
            M_strength = np.ones_like(material, dtype=float)
        individual = _FakeIndividual(individual_id, material, Mtheta, Mphi, M_strength)

        self.write_voxelyze_file(self.args, self.sim, self.env, individual, str(self.workdir), self.run_name)
        write_magnetic_profile_with_strength(self.args, individual, str(self.workdir), self.run_name)

        vxa_path = self.workdir / "voxelyzeFiles" / f"{self.run_name}--id_{individual_id:0{self.args.max_ind_1ex}d}.vxa"
        command = [str(self.executable), "-f", str(vxa_path), "-B_ext", str(self.args.quasi_static_B_magnitude)]
        process = subprocess.Popen(
            command,
            cwd=self.executable.parent,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = process.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            stdout, stderr = process.communicate()
            raise subprocess.TimeoutExpired(command, timeout_s, output=stdout, stderr=stderr)
        completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)

        output_candidates = [
            self.workdir / "fitnessFiles" / f"{self.run_name}--id_{individual_id:0{self.args.max_ind_1ex}d}.xml",
            self.workdir / "fitnessFiles" / f"softbotsOutput--id_{individual_id:05d}.xml",
        ]
        try:
            output_path = self._wait_for_output(output_candidates)
        except TimeoutError:
            raise RuntimeError(
                "Voxelyze failed with code "
                f"{completed.returncode}\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
            )
        parsed_positions = read_positions_xml(output_path)
        fallback = np.zeros((self.config.nx, self.config.ny, self.config.nz, 3), dtype=float)
        for x in range(self.config.nx):
            for y in range(self.config.ny):
                for z in range(self.config.nz):
                    fallback[x, y, z] = np.array([x, y, z], dtype=float) * self.config.geometry.voxel_size
        return parsed_positions_to_grid(
            parsed_positions,
            individual.mappingGlobal2Voxelyze,
            (self.config.nx, self.config.ny, self.config.nz),
            fallback,
        )

    @staticmethod
    def _wait_for_output(candidates: list[Path], timeout_s: int = 30) -> Path:
        start = time.time()
        while time.time() - start < timeout_s:
            for path in candidates:
                if path.is_file() and path.stat().st_size > 0:
                    return path
            time.sleep(0.2)
        names = "\n".join(str(path) for path in candidates)
        raise TimeoutError(f"Voxelyze did not produce an output XML. Tried:\n{names}")


def write_magnetic_profile_with_strength(args, individual, run_directory: str, run_name: str) -> None:
    """Write magnetic profile with per-voxel magnetization strength.

    The legacy helper supports per-voxel MperVol only through material types.
    Here we keep structural material IDs unchanged and write VoxelMpervol
    directly from an additional Mpervol_scale field. This lets a voxel contain
    material but contribute no magnetic actuation.
    """
    is_3d = 0 if args.magnetization_direction == "2D" else 1
    path = Path(run_directory) / "voxelyzeFiles" / f"{run_name}--id_{str(individual.id).zfill(args.max_ind_1ex)}_M.xml"
    Mtheta = individual.designParameters["Mtheta"]
    Mphi = individual.designParameters["Mphi"]
    scale = np.asarray(individual.designParameters.get("Mpervol_scale", np.ones_like(Mtheta)), dtype=float)

    with path.open("w", encoding="ISO-8859-1") as f:
        f.write(
            "<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?>\n"
            "<VoxelMProfile Version=\"1.0\">\n"
            f"<ControllerType>{args.controller_type}</ControllerType>\n"
            f"<StaticBMag>{args.quasi_static_B_magnitude}</StaticBMag>\n"
            f"<MperVol>{args.M_pervol}</MperVol>\n"
            f"<KinEThreshold>{args.KinEThreshold}</KinEThreshold>\n"
            f"<IsMagForceOn>{args.IsMagForceOn}</IsMagForceOn>\n"
            f"<SavePosition>{args.save_position}</SavePosition>\n"
            f"<SaveOrientation>{args.save_orientation}</SaveOrientation>\n"
            f"<SaveVelocity>{args.save_velocity}</SaveVelocity>\n"
            f"<SaveAngVel>{args.save_angular_velocity}</SaveAngVel>\n"
            f"<SaveStrainEnergy>{args.save_strain_energy}</SaveStrainEnergy>\n"
            f"<SaveKineticEnergy>{args.save_kinetic_energy}</SaveKineticEnergy>\n"
            f"<SavePressure>{args.save_pressure}</SavePressure>\n"
            f"<SaveForce>{args.save_force}</SaveForce>\n"
            "<CaseMaxCOMZPos>0</CaseMaxCOMZPos>\n"
            f"<CaseMaxMinPosZ>{args.CaseMaxMinPosZ}</CaseMaxMinPosZ>\n"
            f"<Is3D>{is_3d}</Is3D>\n"
            f"<IsRecordVideo>{args.record_video}</IsRecordVideo>\n"
            f"<IsCreateHistory>{args.create_history}</IsCreateHistory>\n"
            f"<HistoryBW>{args.history_bandwidth}</HistoryBW>\n"
            f"<VideoBW>{args.video_bandwidth}</VideoBW>\n"
            "<VoxelMagnetizations>\n"
        )
        vox_counter = 0
        for z in range(individual.genotype.orig_size_xyz[2]):
            for y in range(individual.genotype.orig_size_xyz[1]):
                for x in range(individual.genotype.orig_size_xyz[0]):
                    theta = Mtheta[x, y, z]
                    phi = Mphi[x, y, z]
                    M = np.array([math.cos(theta) * math.sin(phi), math.sin(theta) * math.sin(phi), math.cos(phi)])
                    vox_idx = individual.mappingGlobal2Voxelyze[vox_counter]
                    if vox_idx != -1:
                        m_pervol = float(args.M_pervol) * float(np.clip(scale[x, y, z], 0.0, 1.0))
                        f.write(
                            f"<VoxelNum{vox_idx}>\n"
                            f"<VoxelMpervol>{m_pervol}</VoxelMpervol>\n"
                            f"<VoxelMx>{M[0]}</VoxelMx>\n"
                            f"<VoxelMy>{M[1]}</VoxelMy>\n"
                            f"<VoxelMz>{M[2]}</VoxelMz>\n"
                            f"</VoxelNum{vox_idx}>\n"
                        )
                    vox_counter += 1
        f.write("</VoxelMagnetizations>\n</VoxelMProfile>\n")

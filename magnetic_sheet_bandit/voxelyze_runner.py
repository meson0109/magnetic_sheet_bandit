from __future__ import annotations

from pathlib import Path
import subprocess


class VoxelyzeRunner:
    """Thin wrapper around the copied Voxelyze executable."""

    def __init__(self, executable: str | Path | None = None) -> None:
        if executable is None:
            executable = Path(__file__).resolve().parents[1] / "bin" / "voxelyze"
        self.executable = Path(executable)

    def check_available(self) -> bool:
        return self.executable.is_file()

    def run_vxa(self, vxa_path: str | Path, timeout_s: int = 120) -> subprocess.CompletedProcess[str]:
        if not self.check_available():
            raise FileNotFoundError(f"Voxelyze executable not found: {self.executable}")

        return subprocess.run(
            [str(self.executable), "-f", str(vxa_path)],
            text=True,
            capture_output=True,
            timeout=timeout_s,
            check=False,
        )


def explain_voxelyze_status() -> str:
    runner = VoxelyzeRunner()
    if runner.check_available():
        return f"Voxelyze binary is available at {runner.executable}"
    return f"Voxelyze binary is missing at {runner.executable}"


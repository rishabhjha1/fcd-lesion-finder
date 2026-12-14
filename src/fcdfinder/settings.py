"""Where the tools, the models and the jobs live.

Defaults match the Docker image. Each can be changed with an environment variable or on the
command line.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _env_path(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


@dataclass
class Settings:
    freesurfer_home: Path = field(default_factory=lambda: _env_path("FREESURFER_HOME", "/opt/freesurfer"))
    fastsurfer_home: Path = field(default_factory=lambda: _env_path("FASTSURFER_HOME", "/opt/FastSurfer"))
    fastsurfer_python: str = field(default_factory=lambda: os.environ.get("FCDF_FASTSURFER_PYTHON", "python3"))
    fs_license: Path = field(default_factory=lambda: _env_path("FS_LICENSE", "/license/license.txt"))
    models: Path = field(default_factory=lambda: _env_path("FCDF_MODELS", "/models"))
    jobs: Path = field(default_factory=lambda: _env_path("FCDF_JOBS", "/data/jobs"))
    threads: int = field(default_factory=lambda: int(os.environ.get("FCDF_THREADS", "8")))
    device: str = field(default_factory=lambda: os.environ.get("FCDF_DEVICE", "auto"))   # auto | cuda | cpu
    # FastSurfer runs in its own Python; set to "cpu" if that environment has CPU-only PyTorch
    fastsurfer_device: str = field(default_factory=lambda: os.environ.get("FCDF_FASTSURFER_DEVICE", ""))
    keep_intermediate: bool = field(default_factory=lambda: os.environ.get("FCDF_KEEP", "1") == "1")

    def resolved_device(self) -> str:
        if self.device != "auto":
            return self.device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def problems(self, need_tools: bool = True) -> List[str]:
        """Anything that would stop a run. Empty list means ready."""
        out: List[str] = []
        if need_tools:
            if not (self.freesurfer_home / "SetUpFreeSurfer.sh").exists():
                out.append(f"FreeSurfer not found at {self.freesurfer_home} (set FREESURFER_HOME)")
            if not (self.fastsurfer_home / "run_fastsurfer.sh").exists():
                out.append(f"FastSurfer not found at {self.fastsurfer_home} (set FASTSURFER_HOME)")
            if not self.fs_license.exists():
                out.append(f"FreeSurfer licence not found at {self.fs_license}. It is free: "
                           "https://surfer.nmr.mgh.harvard.edu/registration.html (set FS_LICENSE)")
            if shutil.which("nnUNetv2_predict_from_modelfolder") is None:
                out.append("nnU-Net v2 is not installed (pip install nnunetv2)")
        if not (self.models / "manifest.json").exists():
            out.append(f"Models not found at {self.models}. Get them with: fcdfinder models download <url>")
        return out


def load(**overrides) -> Settings:
    s = Settings()
    for k, v in overrides.items():
        if v is None:
            continue
        cur = getattr(s, k)
        setattr(s, k, Path(v).expanduser() if isinstance(cur, Path) else type(cur)(v))
    return s


def dcm2niix() -> Optional[str]:
    return shutil.which("dcm2niix")

"""Synthetic case run through the real combining and report code, without FreeSurfer or models.

Use it to see the report and the app before the model bundle is installed:
    fcdfinder demo --jobs ./jobs            or    fcdfinder app --demo
The images are made up: a smooth 'brain' with three planted findings, one per tier.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Optional

import nibabel as nib
import numpy as np

from . import pipeline
from .jobs import STEPS, Job, new_job

SHAPE = (176, 208, 176)


def _brain(rng: np.random.Generator):
    x, y, z = np.meshgrid(*[np.arange(n) - n / 2 for n in SHAPE], indexing="ij")
    r = np.sqrt((x / 66) ** 2 + (y / 84) ** 2 + (z / 62) ** 2)
    wiggle = 0.035 * np.sin(x / 4.0) * np.sin(y / 5.0) + 0.03 * np.sin(z / 3.5)     # 'gyri'
    brain = r + wiggle < 1.0
    wm = r + wiggle < 0.82
    gm = brain & ~wm
    t1 = np.where(wm, 110, 0) + np.where(gm, 70, 0) + rng.normal(0, 4, SHAPE) * brain
    fl = np.where(wm, 60, 0) + np.where(gm, 85, 0) + rng.normal(0, 4, SHAPE) * brain
    return x, y, z, brain, wm, gm, t1.astype(np.float32), fl.astype(np.float32)


def _parcellation(x, y, z, brain, wm, gm):
    P = np.zeros(SHAPE, np.int16)
    P[wm & (x < 0)], P[wm & (x >= 0)] = 2, 41
    lab = np.full(SHAPE, 24, np.int16)                                     # precentral by default
    lab[y > 25] = 28                                                       # superior frontal
    lab[(y > 25) & (z < 0)] = 27                                           # rostral middle frontal
    lab[(z < -15) & (y <= 25)] = 15                                        # middle temporal
    lab[(y < -20) & (z > 5)] = 29                                          # superior parietal
    lab[(y < -55)] = 11                                                    # lateral occipital
    P[gm] = np.where(x[gm] < 0, 1000, 2000) + lab[gm]
    return P


def _on_shell(dx: float, dy: float, dz: float, r: float = 0.9):
    """A point in the cortical ribbon, in direction (dx, dy, dz) from the centre."""
    d = np.array([dx / 66, dy / 84, dz / 62])
    k = r / np.linalg.norm(d)
    return (dx * k, dy * k, dz * k)


def _blob(x, y, z, c, radius):
    return ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2) <= radius ** 2


def make_case(job: Job, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    x, y, z, brain, wm, gm, t1, fl = _brain(rng)
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    affine[:3, 3] = [-SHAPE[0] / 2, -SHAPE[1] / 2, -SHAPE[2] / 2]
    vol = job.work / "volumes"
    vol.mkdir(parents=True, exist_ok=True)

    # three planted lesions: left frontal (all models agree), right temporal (main model only),
    # right parietal (surface detector only, small)
    ca, cb, cc, cd = _on_shell(-1, 1, 0.4), _on_shell(1, 0.1, -0.6), _on_shell(0.6, -0.6, 0.6), _on_shell(-0.4, -1, -0.1)
    a = _blob(x, y, z, ca, 7) & brain
    b = _blob(x, y, z, cb, 6) & brain
    c = _blob(x, y, z, cc, 5) & brain
    fl = fl + 35 * a + 25 * b + 15 * c
    p_e3 = np.clip(0.9 * a + 0.75 * b + rng.normal(0, 0.02, SHAPE), 0, 1).astype(np.float32)
    p_e2 = np.clip(0.8 * _blob(x, y, z, ca, 6) + rng.normal(0, 0.02, SHAPE), 0, 1).astype(np.float32)
    surface = np.zeros(SHAPE, np.uint8)
    surface[_blob(x, y, z, (ca[0] + 2, ca[1] + 2, ca[2] + 2), 6) & gm] = 1
    surface[c & gm] = 3
    surface[_blob(x, y, z, cd, 5) & gm] = 4                    # a fourth, unconfirmed surface region

    for name, arr, dt in (("T1", t1 * brain, np.float32), ("FLAIR", fl * brain, np.float32),
                          ("surface_rank", surface, np.uint8), ("parcellation", _parcellation(x, y, z, brain, wm, gm), np.int16)):
        nib.save(nib.Nifti1Image(arr.astype(dt), affine), str(vol / f"{name}.nii.gz"))
    job.update(scans=[{"name": "T1", "shape": list(SHAPE), "voxel_mm": [1.0, 1.0, 1.0], "warnings": []},
                      {"name": "FLAIR", "shape": list(SHAPE), "voxel_mm": [1.0, 1.0, 1.0], "warnings": []}])
    pipeline.combine_and_save(job, vol, p_e3, p_e2)


def run_demo(job: Job, step_seconds: float = 0.0, progress: Optional[Callable[[str], None]] = None) -> Job:
    job.update(status="running", demo=True)
    try:
        for key, text, _ in STEPS:
            job.update(message=text, current_step=key)
            if progress:
                progress(text)
            time.sleep(step_seconds)
            if key == "combine":
                make_case(job)
            if key == "outputs":
                pipeline.finish(job, {"created": "demo", "training_data": {"dataset": "none (demo)"}})
            job.step_done(key, step_seconds / 60)
        job.update(status="done", message="Finished (demo)")
    except Exception as e:
        job.update(status="failed", message=str(e))
        raise
    return job


def demo(jobs_root: Path, label: str = "demo case") -> Job:
    return run_demo(new_job(jobs_root, label=label, demo=True))

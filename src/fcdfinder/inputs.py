"""Bring the two scans into the job folder as plain NIfTI, and check they are usable.

Accepted for each of T1 and FLAIR: .nii / .nii.gz / .mgz, a .zip of one DICOM series, or a folder of
one DICOM series. File names and DICOM headers are not kept: the job folder only holds T1.nii.gz and
FLAIR.nii.gz (dcm2niix is told not to write a sidecar with header fields).
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import nibabel as nib
import numpy as np

from .settings import dcm2niix

NIFTI = (".nii", ".nii.gz", ".mgz")


class InputError(ValueError):
    """A problem the user can fix (wrong file, wrong kind of scan)."""


@dataclass
class ScanCheck:
    name: str
    shape: tuple
    voxel_mm: tuple
    warnings: List[str] = field(default_factory=list)


def _is_nifti(p: Path) -> bool:
    return p.name.lower().endswith(NIFTI)


def _dicom_to_nifti(folder: Path, out: Path) -> List[str]:
    exe = dcm2niix()
    if exe is None:
        raise InputError("DICOM input needs dcm2niix, which is not installed. Convert to NIfTI first, "
                         "or use the Docker image (it includes dcm2niix).")
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([exe, "-z", "y", "-b", "n", "-f", "series_%s", "-o", tmp, str(folder)],
                           capture_output=True, text=True)
        made = sorted(Path(tmp).glob("*.nii.gz"))
        if r.returncode or not made:
            raise InputError(f"Could not read the DICOM files ({r.stdout[-300:]}{r.stderr[-300:]})")
        notes = []
        if len(made) > 1:
            made.sort(key=lambda p: int(np.prod(nib.load(str(p)).shape[:3])), reverse=True)
            notes.append(f"{len(made)} series found in the DICOM upload; used the largest. "
                         "Upload one series per scan to be sure.")
        shutil.move(str(made[0]), out)
    return notes


def import_scan(src: Path, out: Path) -> List[str]:
    """Copy or convert one scan to `out` (.nii.gz). Returns notes for the user."""
    src = Path(src)
    if not src.exists():
        raise InputError(f"{src.name}: file not found")
    if src.is_dir():
        return _dicom_to_nifti(src, out)
    if src.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(src) as z:
            for m in z.infolist():                       # refuse paths that escape the folder
                if m.filename.startswith(("/", "\\")) or ".." in Path(m.filename).parts:
                    raise InputError("The zip contains unsafe paths")
            z.extractall(tmp)
            inner = [p for p in Path(tmp).rglob("*") if p.is_file() and _is_nifti(p)]
            if len(inner) == 1:                          # a zipped NIfTI
                return import_scan(inner[0], out)
            return _dicom_to_nifti(Path(tmp), out)
    if not _is_nifti(src):
        raise InputError(f"{src.name}: expected NIfTI (.nii, .nii.gz), .mgz, or a .zip of DICOM files")
    img = nib.load(str(src))
    nib.save(nib.Nifti1Image(np.asanyarray(img.dataobj), img.affine), str(out))
    return []


def check_scan(path: Path, name: str) -> ScanCheck:
    img = nib.load(str(path))
    shape = img.shape
    if len(shape) == 4 and shape[3] == 1:
        nib.save(nib.Nifti1Image(np.asanyarray(img.dataobj)[..., 0], img.affine), str(path))
        img = nib.load(str(path))
        shape = img.shape
    if len(shape) != 3:
        raise InputError(f"{name}: expected one 3D volume, got shape {shape}")
    vox = tuple(float(v) for v in img.header.get_zooms()[:3])
    c = ScanCheck(name, tuple(int(s) for s in shape), tuple(round(v, 2) for v in vox))
    if min(shape) < 64:
        raise InputError(f"{name}: only {min(shape)} slices in one direction - is this a localiser or a 2D scan?")
    if max(vox) > 2.5:
        c.warnings.append(f"{name}: voxels up to {max(vox):.1f} mm. The models were trained on 3D scans "
                          "with ~1 mm voxels; thick-slice scans will give poor results.")
    elif max(vox) > 1.3:
        c.warnings.append(f"{name}: voxels up to {max(vox):.1f} mm (training scans were ~1 mm).")
    data = np.asanyarray(img.dataobj)
    if not np.isfinite(data).all() or float(np.nanmax(data)) <= 0:
        raise InputError(f"{name}: the image is empty or contains invalid values")
    return c


def prepare(t1: Path, flair: Path, job_input: Path) -> List[ScanCheck]:
    job_input.mkdir(parents=True, exist_ok=True)
    checks = []
    for name, src in (("T1", t1), ("FLAIR", flair)):
        out = job_input / f"{name}.nii.gz"
        notes = import_scan(Path(src), out)
        c = check_scan(out, name)
        c.warnings = notes + c.warnings
        checks.append(c)
    return checks

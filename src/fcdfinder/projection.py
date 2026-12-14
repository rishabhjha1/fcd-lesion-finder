"""Move surface maps into the volume, so a volumetric network can use them.

The classifier works on the fsaverage_sym left hemisphere; right-hemisphere values arrive there
through the xhemi mirror. To bring a map back into the subject's 1 mm conformed space:

  1. template -> subject surface: each subject vertex takes the value of the nearest template
     vertex on the registered sphere;
  2. surface -> volume: values are written along the line from the white to the pial surface,
     and a little way into white matter, since FCD type II often extends below the cortex.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import nibabel as nib
import numpy as np
from nibabel.freesurfer import read_geometry, read_label
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

HEMIS = ("lh", "rh")


def load_overlay(path) -> np.ndarray:
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float64).ravel()


def template_cortex(fsavg_sym: Path) -> np.ndarray:
    return np.sort(read_label(str(fsavg_sym / "label" / "lh.cortex.label")))


def rank_normalise(template_maps: Dict[str, np.ndarray], cortex: np.ndarray) -> Dict[str, np.ndarray]:
    """Within-subject percentile (0-1) over the cortex of both hemispheres.
    Classifier probabilities are poorly calibrated between subjects, and the detector itself
    thresholds by rank (top 5%), so the segmentation model is given the rank, not the raw value."""
    pooled = np.concatenate([template_maps[h][cortex] for h in HEMIS])
    order = np.sort(pooled)
    out = {}
    for h in HEMIS:
        r = np.zeros_like(template_maps[h], dtype=np.float32)
        r[cortex] = np.searchsorted(order, template_maps[h][cortex], side="right") / len(order)
        out[h] = r
    return out


def template_to_subject(values: np.ndarray, sub_dir: Path, hemi: str, fsavg_sym: Path) -> np.ndarray:
    """Values on the fsaverage_sym left hemisphere -> one value per vertex of the subject's `hemi`."""
    template_sphere = read_geometry(str(fsavg_sym / "surf" / "lh.sphere.reg"))[0]
    reg = (sub_dir / "surf" / "lh.fsaverage_sym.sphere.reg" if hemi == "lh"
           else sub_dir / "xhemi" / "surf" / "lh.fsaverage_sym.sphere.reg")
    subject_sphere = read_geometry(str(reg))[0]
    n_white = len(read_geometry(str(sub_dir / "surf" / f"{hemi}.white"))[0])
    if len(subject_sphere) != n_white:
        raise ValueError(f"{sub_dir.name} {hemi}: registered sphere has {len(subject_sphere)} vertices, "
                         f"white surface has {n_white}")
    _, nearest = cKDTree(template_sphere).query(subject_sphere)
    return np.asarray(values)[nearest]


def surface_to_volume(sub_dir: Path, per_hemi: Dict[str, np.ndarray], fractions: Sequence[float],
                      wm_depths_mm: Sequence[float], fill_voxels: int = 1) -> nib.Nifti1Image:
    """Write per-vertex values into the conformed volume. Where samples overlap, the maximum wins."""
    ref = nib.load(str(sub_dir / "mri" / "orig.mgz"))
    shape = ref.shape[:3]
    to_voxel = np.linalg.inv(ref.header.get_vox2ras_tkr())     # surface coordinates are 'tkr' RAS
    vol = np.zeros(shape, dtype=np.float32)
    for hemi, values in per_hemi.items():
        white = read_geometry(str(sub_dir / "surf" / f"{hemi}.white"))[0]
        pial = read_geometry(str(sub_dir / "surf" / f"{hemi}.pial"))[0]
        if len(values) != len(white):
            raise ValueError(f"{sub_dir.name} {hemi}: {len(values)} values for {len(white)} vertices")
        span = pial - white
        length = np.linalg.norm(span, axis=1, keepdims=True)
        inward = np.divide(-span, length, out=np.zeros_like(span), where=length > 1e-6)
        samples = [white + f * span for f in fractions] + [white + d * inward for d in wm_depths_mm]
        v = np.asarray(values, dtype=np.float32)
        for pts in samples:
            ijk = np.rint(np.c_[pts, np.ones(len(pts))] @ to_voxel.T)[:, :3].astype(int)
            ok = np.all((ijk >= 0) & (ijk < np.array(shape)), axis=1)
            np.maximum.at(vol, tuple(ijk[ok].T), v[ok])
    if fill_voxels > 0:
        vol = maximum_filter(vol, size=fill_voxels + 1)
    return nib.Nifti1Image(vol, ref.affine)


def project_template_maps(sub_dir: Path, template_maps: Dict[str, np.ndarray], fsavg_sym: Path,
                          projection: dict) -> nib.Nifti1Image:
    """Both hemispheres' template maps -> one conformed volume."""
    per_hemi = {h: template_to_subject(template_maps[h], sub_dir, h, fsavg_sym) for h in HEMIS}
    return surface_to_volume(sub_dir, per_hemi, projection["cortex_fractions"], projection["wm_depths_mm"],
                             int(projection.get("fill_voxels", 1)))

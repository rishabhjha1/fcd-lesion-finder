"""Turn the three models' outputs into one ranked list of findings.

Inputs, all in the same 1 mm conformed space:
    p_e3        nnU-Net + surface prior, lesion probability
    p_e2        nnU-Net alone, lesion probability
    surface     the surface detector's top-5 clusters, value = rank 1..5 (0 = none)

Rules (thresholds were fixed before testing):
    E3 outline     voxels with p_e3 >= 0.5, clusters of >= 20 voxels
    E5 confirm     an E2 cluster that overlaps a surface cluster        (93% of healthy scans had none)
    E5 union       every E2 cluster and every surface cluster            (finds the most lesions)

A finding is a connected region of the union of all three. It records which models flagged it, and
its outline comes from the best model that did (E3, else E2, else the surface region).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
from scipy import ndimage

from .anatomy import locate

STRUCT = np.ones((3, 3, 3), dtype=bool)          # 26-connectivity

TIERS = {
    1: "Confirmed: nnU-Net and the surface detector agree",
    2: "Outlined by the main model (nnU-Net + surface prior)",
    3: "Screening only: one model, check visually",
}


def clusters_of(mask: np.ndarray, min_voxels: int) -> np.ndarray:
    """Label 26-connected clusters, dropping those smaller than min_voxels."""
    lab, n = ndimage.label(mask, structure=STRUCT)
    if n == 0:
        return lab
    sizes = ndimage.sum_labels(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = np.flatnonzero(sizes >= min_voxels) + 1
    return np.where(np.isin(lab, keep), np.searchsorted(keep, lab) + 1, 0) * (lab > 0)


def confirm(base: np.ndarray, surface: np.ndarray, min_voxels: int) -> np.ndarray:
    """E5 confirm: keep a cluster of `base` only if it overlaps the surface detector's clusters."""
    lab = clusters_of(base, min_voxels)
    keep = np.unique(lab[(surface > 0) & (lab > 0)])
    return np.isin(lab, keep[keep > 0])


@dataclass
class Finding:
    id: int
    tier: int
    tier_text: str
    hemisphere: str
    region: str
    lobe: str
    volume_ml: float
    e3_outline: bool
    e2_flagged: bool
    surface_rank: Optional[int]          # 1 = the surface detector's most suspicious cluster
    confirmed: bool                      # E5 confirm rule
    e3_peak: float
    e2_peak: float
    centroid_voxel: List[int] = field(default_factory=list)
    centroid_ras: List[float] = field(default_factory=list)
    outline_from: str = ""

    def row(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    findings: List[Finding]
    label_map: np.ndarray                # finding id per voxel (the outline used for each finding)
    outline_e3: np.ndarray               # E3 at its operating point
    confirmed_e2: np.ndarray             # E5 confirm mask
    union: np.ndarray                    # E5 union mask (E2 | surface)


def build(p_e3: np.ndarray, p_e2: np.ndarray, surface: np.ndarray, affine: np.ndarray,
          parcellation: Optional[np.ndarray] = None, threshold: float = 0.5, min_voxels: int = 20,
          voxel_ml: float = 0.001) -> Result:
    e3 = clusters_of(p_e3 >= threshold, min_voxels) > 0
    e2 = clusters_of(p_e2 >= threshold, min_voxels) > 0
    surf = surface > 0
    conf = confirm(e2, surf, min_voxels)
    everything = clusters_of(e3 | e2 | surf, 1)

    findings: List[Finding] = []
    label_map = np.zeros(p_e3.shape, dtype=np.int16)
    for comp in range(1, int(everything.max()) + 1):
        region = everything == comp
        in_e3, in_e2, in_s = region & e3, region & e2, region & surf
        if in_e3.sum() >= min_voxels:
            outline, source = in_e3, "E3 nnU-Net + surface prior"
        elif in_e2.sum() >= min_voxels:
            outline, source = in_e2, "E2 nnU-Net"
        elif in_s.any():
            outline, source = in_s, "surface detector"
        else:
            continue                      # only specks below the size limit
        ranks = surface[in_s & (surface > 0)]
        is_conf = bool((region & conf).any())
        has_e3 = bool(in_e3.sum() >= min_voxels)
        tier = 1 if is_conf else 2 if has_e3 else 3
        idx = np.argwhere(outline)
        c_vox = idx.mean(axis=0)
        c_ras = (affine @ np.r_[c_vox, 1.0])[:3]
        hemi, name, lobe = locate(outline, parcellation, float(c_ras[0]))
        findings.append(Finding(
            id=0, tier=tier, tier_text=TIERS[tier], hemisphere=hemi, region=name, lobe=lobe,
            volume_ml=round(float(outline.sum()) * voxel_ml, 2),
            e3_outline=has_e3, e2_flagged=bool(in_e2.sum() >= min_voxels),
            surface_rank=int(ranks.min()) if ranks.size else None, confirmed=is_conf,
            e3_peak=round(float(p_e3[region].max()), 3), e2_peak=round(float(p_e2[region].max()), 3),
            centroid_voxel=[int(round(v)) for v in c_vox], centroid_ras=[round(float(v), 1) for v in c_ras],
            outline_from=source))
        label_map[outline] = -len(findings)              # temporary: -(index + 1), renumbered below

    # rank: tier first, then the main model's confidence, then the surface detector's rank
    order = sorted(range(len(findings)), key=lambda i: (findings[i].tier, -findings[i].e3_peak,
                                                        findings[i].surface_rank or 99, -findings[i].e2_peak))
    final = np.zeros_like(label_map)
    ranked = []
    for new_id, i in enumerate(order, 1):
        f = findings[i]
        f.id = new_id
        final[label_map == -(i + 1)] = new_id
        ranked.append(f)
    return Result(ranked, final, e3, conf, e2 | surf)


def summary(findings: List[Finding]) -> Dict[str, object]:
    return {"n_findings": len(findings),
            "n_confirmed": sum(f.tier == 1 for f in findings),
            "n_outlined": sum(f.e3_outline for f in findings),
            "n_screening_only": sum(f.tier == 3 for f in findings)}

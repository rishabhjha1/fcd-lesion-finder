"""Name where a finding is, from FastSurfer's own parcellation of the same scan (DKT atlas)."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import ndimage

# DKT cortical labels (FreeSurfer colour table, left = 1000 + n, right = 2000 + n): name, lobe
DKT = {
    2: ("caudal anterior cingulate", "cingulate"), 3: ("caudal middle frontal gyrus", "frontal"),
    5: ("cuneus", "occipital"), 6: ("entorhinal cortex", "temporal"), 7: ("fusiform gyrus", "temporal"),
    8: ("inferior parietal lobule", "parietal"), 9: ("inferior temporal gyrus", "temporal"),
    10: ("isthmus of cingulate", "cingulate"), 11: ("lateral occipital cortex", "occipital"),
    12: ("lateral orbitofrontal cortex", "frontal"), 13: ("lingual gyrus", "occipital"),
    14: ("medial orbitofrontal cortex", "frontal"), 15: ("middle temporal gyrus", "temporal"),
    16: ("parahippocampal gyrus", "temporal"), 17: ("paracentral lobule", "frontal"),
    18: ("pars opercularis", "frontal"), 19: ("pars orbitalis", "frontal"),
    20: ("pars triangularis", "frontal"), 21: ("pericalcarine cortex", "occipital"),
    22: ("postcentral gyrus", "parietal"), 23: ("posterior cingulate", "cingulate"),
    24: ("precentral gyrus", "frontal"), 25: ("precuneus", "parietal"),
    26: ("rostral anterior cingulate", "cingulate"), 27: ("rostral middle frontal gyrus", "frontal"),
    28: ("superior frontal gyrus", "frontal"), 29: ("superior parietal lobule", "parietal"),
    30: ("superior temporal gyrus", "temporal"), 31: ("supramarginal gyrus", "parietal"),
    34: ("transverse temporal gyrus", "temporal"), 35: ("insula", "insula"),
}
WHITE_MATTER = {2: "left", 41: "right"}          # aseg cerebral white matter


def hemisphere_from_x(ras_x: float) -> str:
    return "left" if ras_x < 0 else "right"


def locate(cluster: np.ndarray, parcellation: np.ndarray | None, centroid_ras_x: float) -> Tuple[str, str, str]:
    """(hemisphere, region, lobe) for a binary cluster. Uses the most common cortical label in and
    within 2 mm of the cluster (FCD II often sits at the grey-white junction or in white matter)."""
    hemi = hemisphere_from_x(centroid_ras_x)
    if parcellation is None:
        return hemi, "", ""
    near = ndimage.binary_dilation(cluster, iterations=2)
    labels = parcellation[near].astype(int)
    ctx = labels[(labels >= 1000) & (labels < 3000)]
    if ctx.size:
        values, counts = np.unique(ctx, return_counts=True)
        lab = int(values[np.argmax(counts)])
        hemi = "left" if lab < 2000 else "right"
        name, lobe = DKT.get(lab % 1000, (f"cortical label {lab}", ""))
        return hemi, name, lobe
    wm = labels[np.isin(labels, list(WHITE_MATTER))]
    if wm.size:
        return WHITE_MATTER[int(np.bincount(wm).argmax())], "cerebral white matter", ""
    return hemi, "", ""

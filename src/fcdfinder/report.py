"""The report: one self-contained HTML page with embedded images, plus CSV/JSON tables.

Images use the radiological convention (patient's right on the viewer's left), and every panel is
labelled R/L.
"""
from __future__ import annotations

import base64
import csv
import datetime as dt
import html
import io
import json
from pathlib import Path
from typing import List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import nibabel as nib  # noqa: E402
import numpy as np  # noqa: E402

from . import __version__  # noqa: E402
from .fusion import TIERS, Finding  # noqa: E402

TIER_COLOUR = {1: "#d62728", 2: "#ff7f0e", 3: "#e8c547"}

# Cross-validated results on the Bonn dataset (76 patients, 84 controls), from the study.
STUDY = {
    1: "In the study, this rule found 70% of lesions (95% CI 59-79%), and 93% of healthy scans "
       "had no such finding.",
    2: "In the study, this model found 78% of lesions (67-87%) with the closest outlines (mean Dice 0.46), "
       "but 42% of healthy scans also had at least one finding of this kind.",
    3: "Together with the tiers above, this screening rule found 89% of lesions (82-96%), "
       "at the cost of about 5 false regions in every healthy scan. Treat these only as places to look.",
}


# ----------------------------------------------------------------------------------------------
# tables
# ----------------------------------------------------------------------------------------------
def write_tables(results: Path, findings: List[Finding]) -> None:
    results.mkdir(parents=True, exist_ok=True)
    rows = [f.row() for f in findings]
    (results / "findings.json").write_text(json.dumps(rows, indent=2))
    cols = ["id", "tier", "hemisphere", "region", "lobe", "volume_ml", "e3_outline", "e2_flagged",
            "surface_rank", "confirmed", "e3_peak", "e2_peak", "centroid_ras", "outline_from"]
    with open(results / "findings.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "centroid_ras": " ".join(map(str, r["centroid_ras"]))})


def read_findings(results: Path) -> List[Finding]:
    p = results / "findings.json"
    return [Finding(**r) for r in json.loads(p.read_text())] if p.exists() else []


# ----------------------------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------------------------
class Volumes:
    """The scans and the finding labels, reoriented to RAS so slicing is predictable."""

    def __init__(self, conformed: Path):
        def canon(name: str) -> Optional[nib.Nifti1Image]:
            p = conformed / f"{name}.nii.gz"
            return nib.as_closest_canonical(nib.load(str(p))) if p.exists() else None
        self.t1, self.flair, self.labels = canon("T1"), canon("FLAIR"), canon("findings_labels")
        self.affine = self.t1.affine
        self.T1 = np.asarray(self.t1.dataobj, dtype=np.float32)
        self.FLAIR = np.asarray(self.flair.dataobj, dtype=np.float32)
        self.L = np.asarray(self.labels.dataobj).astype(np.int16)

    def voxel(self, ras) -> np.ndarray:
        v = np.linalg.inv(self.affine) @ np.r_[np.asarray(ras, float), 1.0]
        return np.clip(np.rint(v[:3]).astype(int), 0, np.array(self.T1.shape) - 1)


def _window(img: np.ndarray):
    vals = img[img > 0]
    if vals.size == 0:
        return 0, 1
    lo, hi = np.percentile(vals, [1, 99.5])
    return lo, hi


def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


def _slice(vol: np.ndarray, view: str, idx: np.ndarray) -> np.ndarray:
    """2-D slice in display orientation: superior/anterior up, radiological left-right."""
    i, j, k = idx
    if view == "axial":
        s = vol[:, :, k].T[::-1, ::-1]       # rows: anterior at top; cols: patient right on the left
    elif view == "coronal":
        s = vol[:, j, :].T[::-1, ::-1]       # rows: superior at top
    else:                                    # sagittal, anterior on the left
        s = vol[i, :, :].T[::-1, ::-1]
    return s


def _letters(ax, view: str) -> None:
    kw = dict(color="white", fontsize=8, transform=ax.transAxes, fontweight="bold",
              bbox=dict(facecolor="black", edgecolor="none", pad=1.5, alpha=0.8))
    if view in ("axial", "coronal"):
        ax.text(0.02, 0.5, "R", va="center", **kw)
        ax.text(0.95, 0.5, "L", va="center", **kw)
    else:
        ax.text(0.02, 0.5, "A", va="center", **kw)
        ax.text(0.95, 0.5, "P", va="center", **kw)


def finding_figure(V: Volumes, f: Finding, half_mm: int = 35) -> str:
    idx = V.voxel(f.centroid_ras)
    mask = V.L == f.id
    panels = [("FLAIR", V.FLAIR, "axial"), ("FLAIR", V.FLAIR, "coronal"), ("FLAIR", V.FLAIR, "sagittal"),
              ("T1", V.T1, "axial")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for ax, (name, vol, view) in zip(axes, panels):
        img, m = _slice(vol, view, idx), _slice(mask, view, idx)
        rows, cols = img.shape
        # centre of the crop = the centroid, in display coordinates
        c = {"axial": (idx[1], idx[0]), "coronal": (idx[2], idx[0]), "sagittal": (idx[2], idx[1])}[view]
        r0, c0 = rows - 1 - c[0], cols - 1 - c[1]
        lo, hi = _window(vol)
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=[TIER_COLOUR[f.tier]], linewidths=1.6)
        ax.set_xlim(max(c0 - half_mm, 0), min(c0 + half_mm, cols - 1))
        ax.set_ylim(min(r0 + half_mm, rows - 1), max(r0 - half_mm, 0))
        ax.set_title(f"{name} {view}", color="white", fontsize=9)
        _letters(ax, view)
        ax.axis("off")
    return _png(fig)


def overview_figure(V: Volumes, findings: List[Finding]) -> str:
    """Axial FLAIR slices through every finding (or 6 evenly spaced slices if there are none)."""
    ks = sorted({int(V.voxel(f.centroid_ras)[2]) for f in findings})[:8]
    if not ks:
        brain = np.flatnonzero(V.FLAIR.sum(axis=(0, 1)) > 0)
        ks = list(np.linspace(brain[len(brain) // 5], brain[-len(brain) // 6], 6).astype(int)) if brain.size else [0]
    n = len(ks)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.0))
    axes = np.atleast_1d(axes)
    lo, hi = _window(V.FLAIR)
    for ax, k in zip(axes, ks):
        idx = np.array([0, 0, k])
        ax.imshow(_slice(V.FLAIR, "axial", idx), cmap="gray", vmin=lo, vmax=hi)
        lab = _slice(V.L, "axial", idx)
        for f in findings:
            m = lab == f.id
            if m.any():
                ax.contour(m.astype(float), levels=[0.5], colors=[TIER_COLOUR[f.tier]], linewidths=1.4)
                rr, cc = np.argwhere(m).mean(axis=0)
                ax.text(cc + 6, rr - 6, str(f.id), color=TIER_COLOUR[f.tier], fontsize=10, fontweight="bold")
        _letters(ax, "axial")
        ax.axis("off")
    return _png(fig)


def qc_figure(conformed: Path, V: Volumes) -> Optional[str]:
    """T1 with the FastSurfer parcellation's borders: if these follow the brain, processing worked."""
    p = conformed / "parcellation.nii.gz"
    if not p.exists():
        return None
    P = np.asarray(nib.as_closest_canonical(nib.load(str(p))).dataobj).astype(int)
    edges = np.zeros_like(P, dtype=bool)
    for ax in range(3):
        edges |= np.diff(P, axis=ax, prepend=P.take([0], axis=ax)) != 0
    centre = np.array(P.shape) // 2
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2))
    lo, hi = _window(V.T1)
    for ax, view in zip(axes, ("axial", "coronal", "sagittal")):
        ax.imshow(_slice(V.T1, view, centre), cmap="gray", vmin=lo, vmax=hi)
        e = _slice(edges, view, centre)
        ax.imshow(np.ma.masked_where(~e, e), cmap="autumn", alpha=0.6, interpolation="nearest")
        _letters(ax, view)
        ax.axis("off")
    return _png(fig)


# ----------------------------------------------------------------------------------------------
# the page
# ----------------------------------------------------------------------------------------------
CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1d1d1f;line-height:1.45}
h1{font-size:24px;margin-bottom:4px}h2{font-size:19px;margin-top:32px;border-bottom:1px solid #ddd;padding-bottom:4px}
h3{font-size:16px;margin-bottom:4px}.muted{color:#666;font-size:13px}
.banner{background:#fdecea;border:1px solid #f5c2c0;padding:10px 14px;border-radius:6px;margin:14px 0}
.demo{background:#fff4ce;border:1px solid #f0d77a}
.summary{font-size:17px;margin:14px 0}
table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0}th,td{border:1px solid #ddd;padding:5px 8px;text-align:left}
th{background:#f5f5f7}.tier{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:6px;vertical-align:middle}
img{max-width:100%;border-radius:4px;background:#000}.finding{margin:18px 0 28px}
code{background:#f5f5f7;padding:1px 4px;border-radius:3px}
"""


def _keep(b64: str, path: Path) -> str:
    """Also save an embedded image as a PNG file (for slides, and for the app's gallery)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(b64))
    return b64


def _tier_badge(t: int) -> str:
    return f'<span class="tier" style="background:{TIER_COLOUR[t]}"></span>'


def _models(f: Finding) -> str:
    parts = []
    if f.e3_outline:
        parts.append(f"nnU-Net + prior (peak {f.e3_peak:.2f})")
    if f.e2_flagged:
        parts.append(f"nnU-Net alone (peak {f.e2_peak:.2f})")
    if f.surface_rank:
        parts.append(f"surface detector (rank {f.surface_rank} of 5)")
    return "; ".join(parts)


def _where(f: Finding) -> str:
    return f"{f.hemisphere} {f.region}".strip() + (f" ({f.lobe} lobe)" if f.lobe and f.lobe not in f.region else "")


def write_report(job, manifest: dict) -> Path:
    info = job.read()
    results = job.results
    findings = read_findings(results)
    V = Volumes(results / "conformed")
    e = html.escape
    n1 = sum(f.tier == 1 for f in findings)
    n2 = sum(f.tier == 2 for f in findings)
    n3 = sum(f.tier == 3 for f in findings)
    if findings:
        summary = (f"<b>{len(findings)} finding{'s' if len(findings) != 1 else ''}</b>: {n1} confirmed, "
                   f"{n2} outlined by the main model only, {n3} screening-only.")
    else:
        summary = ("<b>No findings</b> from any of the three models. This does not rule out FCD: "
                   "in the study, even the most sensitive rule missed 11% of lesions.")

    out = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>FCD Lesion Finder - {e(job.id)}</title>"
           f"<style>{CSS}</style></head><body>",
           "<h1>FCD Lesion Finder - research report</h1>",
           f"<div class='muted'>Analysis {e(job.id)}" + (f" &middot; {e(info.get('label', ''))}" if info.get("label") else "")
           + f" &middot; {dt.datetime.now():%d %b %Y %H:%M} &middot; software {__version__}</div>"]
    if info.get("demo"):
        out.append("<div class='banner demo'><b>DEMONSTRATION.</b> Synthetic images and made-up model outputs, "
                   "to show what a report looks like. Nothing here comes from a real scan.</div>")
    out.append("<div class='banner'><b>Research use only.</b> Not a medical device and not validated for clinical "
               "decisions. The models were trained and tested on one public dataset (Bonn, 76 patients with FCD "
               "type II, 84 healthy controls) and have not been tested on scans from other sites, scanners or "
               "age groups. Every finding must be checked against the images by an expert.</div>")
    out.append(f"<div class='summary'>{summary}</div>")
    figs = results / "figures"
    for old in figs.glob("*.png") if figs.exists() else []:
        old.unlink()
    out.append(f"<img src='data:image/png;base64,{_keep(overview_figure(V, findings), figs / '00_overview.png')}' "
               "alt='Axial FLAIR slices with findings'>")

    if findings:
        out.append("<h2>Findings</h2><table><tr><th>#</th><th>Tier</th><th>Location</th><th>Volume</th>"
                   "<th>Flagged by</th><th>Centre (scanner RAS, mm)</th></tr>")
        for f in findings:
            out.append(f"<tr><td>{f.id}</td><td>{_tier_badge(f.tier)}{f.tier}</td><td>{e(_where(f))}</td>"
                       f"<td>{f.volume_ml:.2f} mL</td><td>{e(_models(f))}</td>"
                       f"<td>{' / '.join(f'{v:.0f}' for v in f.centroid_ras)}</td></tr>")
        out.append("</table>")
        for f in findings:
            out.append(f"<div class='finding'><h3>{_tier_badge(f.tier)}Finding {f.id}: {e(_where(f))}</h3>"
                       f"<div class='muted'>{e(TIERS[f.tier])}. Outline from: {e(f.outline_from)}. "
                       f"{e(STUDY[f.tier])}</div>"
                       f"<img src='data:image/png;base64,{_keep(finding_figure(V, f), figs / f'finding_{f.id:02d}.png')}' "
                       f"alt='Finding {f.id}'></div>")

    out.append("<h2>How to read this report</h2><table><tr><th>Tier</th><th>Meaning</th><th>How it did in the study</th></tr>")
    for t in (1, 2, 3):
        out.append(f"<tr><td>{_tier_badge(t)}{t}</td><td>{e(TIERS[t])}</td><td>{e(STUDY[t])}</td></tr>")
    out.append("</table><p class='muted'>Three models look at the scan. The <b>surface detector</b> compares cortical "
               "thickness, grey-white blurring and FLAIR signal with 84 healthy controls and ranks its 5 most "
               "unusual regions. <b>nnU-Net alone</b> outlines lesions from T1 and FLAIR. The <b>main model</b> is "
               "nnU-Net given the surface detector's map as an extra input; it drew the closest outlines in the "
               "study. The outline shown for each finding comes from the best model that flagged it. Probabilities "
               "are model scores, not calibrated chances of disease.</p>")

    qc = qc_figure(results / "conformed", V)
    out.append("<h2>Processing check</h2>")
    if qc:
        out.append("<p class='muted'>The coloured borders are FastSurfer's brain parcellation of this scan. "
                   "If they do not follow the brain's anatomy, segmentation failed and the findings are unreliable.</p>"
                   f"<img src='data:image/png;base64,{qc}' alt='Segmentation check'>")
    scans = info.get("scans", [])
    if scans:
        out.append("<table><tr><th>Scan</th><th>Matrix</th><th>Voxel size (mm)</th></tr>" + "".join(
            f"<tr><td>{e(c['name'])}</td><td>{' x '.join(map(str, c['shape']))}</td>"
            f"<td>{' x '.join(map(str, c['voxel_mm']))}</td></tr>" for c in scans) + "</table>")
    for w in info.get("warnings", []):
        out.append(f"<div class='banner demo'>{e(w)}</div>")

    out.append("<h2>Files</h2><ul>"
               "<li><code>native_FLAIR/</code> and <code>native_T1/</code>: masks on the original scans, with a copy "
               "of each scan. Open the scan and add the mask as a label/overlay in ITK-SNAP, 3D Slicer, FSLeyes "
               "or MRIcroGL.</li>"
               "<li><code>lesion_outline</code>: the main model's outline (tier 1-2 outlines). "
               "<code>findings_labels</code>: every finding, numbered as in this report. "
               "<code>high_confidence</code>: the confirm rule. <code>screening_candidates</code>: everything any "
               "model flagged. <code>probability_E3/E2</code>: the models' scores (0-1).</li>"
               "<li><code>findings.csv</code>, <code>findings.json</code>: the table above.</li>"
               "<li><code>conformed/</code>: the same in the 1 mm space the models work in.</li></ul>")
    models = "; ".join(f"{k}: {v}" for k, v in manifest.get("models", {}).items()) or "none (demo)"
    trained = ", ".join(f"{k} {v}" for k, v in manifest.get("training_data", {}).items())
    out.append(f"<p class='muted'>Models: {e(models)}. Training data: {e(trained)}. "
               f"Model bundle created {e(str(manifest.get('created', '-')))}. "
               "Method: Jha R. Surface-informed volumetric segmentation of focal cortical dysplasia type II (2026), "
               "building on MELD (Adler et al. 2017), nnU-Net v2 (Isensee et al. 2021) and FastSurfer "
               "(Henschel et al. 2020).</p></body></html>")
    path = results / "report.html"
    path.write_text("\n".join(out))
    return path

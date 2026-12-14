"""Surface features and the vertex classifier, following MELD (Adler et al., 2017).

Inference only: FLAIR and morphology sampled on the cortical surface, local cortical
deformation, doughnut contrast, within-subject z-scores, registration to fsaverage_sym,
then the trained classifier, clustering and ranking. The step names follow the original
MATLAB/bash scripts (https://github.com/kwagstyl/FCDdetection) so the two can be compared.

Needs FreeSurfer 7 on PATH for the steps that call its tools. GPL-3.0, like the original.
"""
import itertools
import json
import os
import shutil
import subprocess
import threading
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import nibabel as nib
import numpy as np
from nibabel.freesurfer import read_geometry, read_label, read_morph_data
from scipy import sparse, stats
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


HEMIS = ("lh", "rh")
OTHER = {"lh": "rh", "rh": "lh"}
GM_DEPTHS = ("0", "0.25", "0.5", "0.75")   # FLAIR sampled at fraction of cortical thickness
WM_DEPTHS = ("0.5", "1")                   # FLAIR sampled at mm below the grey-white boundary
Z_MEASURES = (["thickness", "w-g.pct", "LCD"]
              + [f"gm_FLAIR_{d}" for d in GM_DEPTHS]
              + [f"wm_FLAIR_{d}" for d in WM_DEPTHS])


def doughnut_names(radius: float = 6.0) -> List[str]:
    """Names of the 8 doughnut maps written by script3_doughnut."""
    r = f"{radius:g}"
    return ([f"Doughnut_FLAIR_{d}_{r}" for d in GM_DEPTHS]
            + [f"Doughnut_wm_FLAIR_{d}_{r}" for d in WM_DEPTHS]
            + [f"Doughnut_thickness_{r}", f"Doughnut_intensity_contrast_{r}"])


def z_by_controls_measures() -> List[str]:
    """The 20 template-space measures that are z-scored against healthy controls."""
    out: List[str] = []
    for m in Z_MEASURES:
        out += [f"{m}_z_on_lh.sm10", f"lh-rh.{m}_z.sm10"]
    return out + ["curv_on_lh", "sulc_on_lh"]


@dataclass
class Config:
    subjects_dir: str                          # FreeSurfer SUBJECTS_DIR holding the case
    fsaverage_sym_dir: Optional[str] = None    # default: <subjects_dir>/fsaverage_sym
    # features
    fwhm: float = 10.0                         # smoothing kernel in mm (files keep the '.sm10' tag)
    lcd_radius: float = 25.0                   # local cortical deformation disc, mm
    doughnut_radius: float = 6.0               # inner radius r; the ring goes out to sqrt(2) r
    chunk: int = 1000                          # vertices per neighbourhood batch
    # clustering and ranking
    top_fraction: float = 0.05                 # keep the top 5% of cortical vertices
    min_cluster_area_mm2: float = 1.0
    min_cluster_vertices: int = 0
    max_clusters: int = 25                     # per hemisphere
    rank_by: str = "max"                       # rank clusters by peak ('max') or mean probability
    verbose: bool = True


def _log(cfg: Config, *msg):
    if cfg.verbose:
        print(*msg, flush=True)


def subject_parent(cfg: Config, sub: str) -> Path:
    return Path(cfg.subjects_dir).expanduser()


def subject_dir(cfg: Config, sub: str) -> Path:
    return subject_parent(cfg, sub) / sub


def fsavg_dir(cfg: Config) -> Path:
    if cfg.fsaverage_sym_dir:
        return Path(cfg.fsaverage_sym_dir).expanduser()
    return subject_parent(cfg, "") / "fsaverage_sym"


def _out(cfg: Config, sub: str, rel: str) -> Path:
    p = subject_dir(cfg, sub) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _in(cfg: Config, sub: str, rel: str) -> Path:
    return subject_dir(cfg, sub) / rel


def load_overlay(path) -> np.ndarray:
    """Read a per-vertex map (.mgh/.mgz/.nii or FreeSurfer curv format) as a 1-D float64 array."""
    path = str(path)
    if path.endswith((".mgh", ".mgz", ".nii", ".nii.gz")):
        return np.asarray(nib.load(path).get_fdata(), dtype=np.float64).ravel()
    return np.asarray(read_morph_data(path), dtype=np.float64)


def save_overlay(path, values) -> None:
    """Write a per-vertex map as .mgh (equivalent of MRIwrite for surface overlays)."""
    data = np.asarray(values, dtype=np.float32).reshape(-1, 1, 1)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.MGHImage(data, np.eye(4)), str(path))


def cortex_vertices(subject_path, hemi: str) -> np.ndarray:
    """0-based vertex indices of <subject>/label/<hemi>.cortex.label (medial wall excluded)."""
    return np.unique(read_label(str(Path(subject_path) / "label" / f"{hemi}.cortex.label")))


def surface_adjacency(faces: np.ndarray, n: int) -> sparse.csr_matrix:
    """Vertex neighbour graph from triangle faces (replaces fs_find_neighbors)."""
    f = np.asarray(faces, dtype=np.int64)
    i = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    j = np.concatenate([f[:, 1], f[:, 2], f[:, 0]])
    a = sparse.coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(n, n)).tocsr()
    return ((a + a.T) > 0).tocsr()


@lru_cache(maxsize=4)
def _template(fsavg: str) -> dict:
    """fsaverage_sym left hemisphere: vertex count, neighbours, cortex mask, vertex areas."""
    d = Path(fsavg)
    coords, faces = read_geometry(str(d / "surf" / "lh.pial"))
    n = len(coords)
    return {
        "n": n,
        "adj": surface_adjacency(faces, n),
        "cortex": cortex_vertices(d, "lh"),
        "area": np.asarray(read_morph_data(str(d / "surf" / "lh.area")), dtype=np.float64),
    }


def _require_freesurfer(cfg: Config) -> None:
    if shutil.which("mri_vol2surf") is None:
        raise RuntimeError("FreeSurfer tools not found on PATH (source $FREESURFER_HOME/SetUpFreeSurfer.sh)")


_COMMAND_LOG = threading.local()


def set_command_log(path) -> None:
    """Send output of FreeSurfer commands run by this thread to a log file (None = console)."""
    _COMMAND_LOG.path = str(path) if path else None


def _fs(cmd: Sequence, subjects_dir: Path) -> None:
    cmd = [str(c) for c in cmd]
    log = getattr(_COMMAND_LOG, "path", None)
    env = dict(os.environ, SUBJECTS_DIR=str(subjects_dir))
    if log is None:
        print("$", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=str(subjects_dir), env=env)
    else:
        with open(log, "a") as f:
            f.write("\n$ " + " ".join(cmd) + "\n")
            f.flush()
            r = subprocess.run(cmd, cwd=str(subjects_dir), env=env, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        where = f", see {log}" if log else ""
        raise RuntimeError(f"{Path(cmd[0]).name} failed (exit {r.returncode}){where}")


def _fwhm(cfg: Config, sub: str, hemi: str, src: Path, dst: Path, fwhm: Optional[float] = None) -> None:
    k = cfg.fwhm if fwhm is None else fwhm
    _fs(["mris_fwhm", "--s", sub, "--hemi", hemi, "--cortex", "--smooth-only",
         "--fwhm", f"{k:g}", "--i", src, "--o", dst], subject_parent(cfg, sub))


def supp1_register_flair(cfg: Config, flair_files: Dict[str, str]) -> None:
    """flair_files = {subject: path to FLAIR}. Run after the surfaces exist."""
    _require_freesurfer(cfg)
    for s, flair in flair_files.items():
        sd, d = subject_parent(cfg, s), subject_dir(cfg, s)
        (d / "mri" / "orig").mkdir(parents=True, exist_ok=True)
        _fs(["mri_convert", "--no_scale", "1", flair, d / "mri/orig/FLAIR.mgz"], sd)
        _fs(["bbregister", "--s", s, "--mov", d / "mri/orig/FLAIR.mgz",
             "--lta", d / "mri/transforms/FLAIR.lta", "--init-coreg", "--T2"], sd)
        _fs(["mri_convert", "-odt", "short", "-at", d / "mri/transforms/FLAIR.lta", "-rt", "cubic",
             "-ns", "1", "-rl", d / "mri/orig.mgz", d / "mri/orig/FLAIR.mgz", d / "mri/FLAIR.prenorm.mgz"], sd)
        if not (d / "mri/aseg.presurf.mgz").exists():
            shutil.copy(d / "mri/aseg.auto.mgz", d / "mri/aseg.presurf.mgz")
        _fs(["mri_normalize", "-sigma", "0.5", "-nonmax_suppress", "0", "-min_dist", "1",
             "-aseg", d / "mri/aseg.presurf.mgz",
             "-surface", d / "surf/rh.white", "identity.nofile",
             "-surface", d / "surf/lh.white", "identity.nofile",
             d / "mri/FLAIR.prenorm.mgz", d / "mri/FLAIR.mgz"], sd)


def script1_sample_flair_and_smooth(cfg: Config, subjects: Sequence[str]) -> None:
    _require_freesurfer(cfg)
    for s in subjects:
        sd, d = subject_parent(cfg, s), subject_dir(cfg, s)
        surf = d / "surf"
        # FLAIR.mgz is already in the subject's conformed T1 space, so the registration is the identity
        # (the original built Identity.dat with bbregister --init-fsl, which needs FSL)
        for h in HEMIS:
            for dep in GM_DEPTHS:      # fraction of cortical thickness
                raw = surf / f"{h}.gm_FLAIR_{dep}.mgh"
                _fs(["mri_vol2surf", "--src", d / "mri/FLAIR.mgz", "--out", raw, "--hemi", h,
                     "--projfrac", dep, "--regheader", s, "--trgsubject", s, "--surf", "white"], sd)
                _fwhm(cfg, s, h, raw, surf / f"{h}.gm_FLAIR_{dep}.sm10.mgh")
            for dep in WM_DEPTHS:      # mm into white matter
                raw = surf / f"{h}.wm_FLAIR_{dep}.mgh"
                _fs(["mri_vol2surf", "--src", d / "mri/FLAIR.mgz", "--out", raw, "--hemi", h,
                     "--projdist", f"-{dep}", "--regheader", s, "--trgsubject", s, "--surf", "white"], sd)
                _fwhm(cfg, s, h, raw, surf / f"{h}.wm_FLAIR_{dep}.sm10.mgh")
            _fwhm(cfg, s, h, surf / f"{h}.thickness", surf / f"{h}.thickness.sm10.mgh")
            _fwhm(cfg, s, h, surf / f"{h}.w-g.pct.mgh", surf / f"{h}.w-g.pct.sm10.mgh")
            _fwhm(cfg, s, h, surf / f"{h}.w-g.pct.mgh", surf / f"{h}.w-g.pct.sm5.mgh", fwhm=5)
            for sf in ("white", "pial"):   # writes <h>.<sf>.K.crv (intrinsic curvature)
                _fs(["mris_curvature_stats", "-f", sf, "-g", "--writeCurvatureFiles", s, h, "curv"], sd)
            for m in ("curv", "sulc"):
                _fs(["mris_convert", "-c", surf / f"{h}.{m}", surf / f"{h}.white", surf / f"{h}.{m}.mgh"], sd)


def _neighbourhoods(coords: np.ndarray, radius: float, chunk: int = 1000):
    """Yield (start, stop, rows, cols, dist) for all vertex pairs with distance < radius.
    rows are local indices (0..stop-start-1) of the centre vertices, cols are global indices."""
    tree = cKDTree(coords)
    n = len(coords)
    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        lists = tree.query_ball_point(coords[start:stop], r=radius, workers=-1)
        lengths = np.fromiter((len(x) for x in lists), dtype=np.int64, count=stop - start)
        cols = np.fromiter(itertools.chain.from_iterable(lists), dtype=np.int64, count=int(lengths.sum()))
        rows = np.repeat(np.arange(stop - start), lengths)
        dist = np.linalg.norm(coords[cols] - coords[start + rows], axis=1)
        keep = dist < radius                       # original used a strict '<'
        yield start, stop, rows[keep], cols[keep], dist[keep]


def script2_local_cortical_deformation(cfg: Config, subjects: Sequence[str]) -> None:
    """Sum of |intrinsic curvature| of the pial surface within 25 mm (on the inflated surface)."""
    for s in subjects:
        d = subject_dir(cfg, s)
        for h in HEMIS:
            k = np.abs(load_overlay(d / "surf" / f"{h}.pial.K.crv"))
            k[k > 2] = 0                                   # values above 2 are probably noise
            coords = read_geometry(str(d / "surf" / f"{h}.inflated"))[0].astype(np.float64)
            ctx = cortex_vertices(d, h)
            w = np.zeros_like(k)
            w[ctx] = k[ctx]                                # only cortical vertices contribute
            lcd = np.zeros(len(k))
            for start, stop, rows, cols, _ in _neighbourhoods(coords, cfg.lcd_radius, cfg.chunk):
                lcd[start:stop] = np.bincount(rows, weights=w[cols], minlength=stop - start)
            out = np.zeros(len(k))
            out[ctx] = lcd[ctx]
            save_overlay(_out(cfg, s, f"surf/{h}.LCD.mgh"), out)
            _log(cfg, f"[script2] {s} {h}: LCD done")


def _pooled_ttest_p(n1, s1, q1, n2, s2, q2) -> np.ndarray:
    """Two-sample t-test with pooled variance (MATLAB ttest2 default) from counts, sums, sums of squares."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m1, m2 = s1 / n1, s2 / n2
        ss = np.clip(q1 - n1 * m1 ** 2, 0, None) + np.clip(q2 - n2 * m2 ** 2, 0, None)
        df = n1 + n2 - 2
        t = (m1 - m2) / np.sqrt(ss / df * (1.0 / n1 + 1.0 / n2))
        p = 2.0 * stats.t.sf(np.abs(t), df)
    p[(n1 < 1) | (n2 < 1) | (df < 1)] = np.nan
    return p


def _doughnut_abs_log_p(coords: np.ndarray, X: np.ndarray, r: float, chunk: int) -> np.ndarray:
    """For each vertex and feature: |log p| of a t-test between the disc d < r and the ring
    r <= d < sqrt(2) r on the inflated surface. NaN values are ignored, as in ttest2."""
    n, k = X.shape
    finite = np.isfinite(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        centre = np.nanmean(X, axis=0)
    Xc = np.where(finite, X - centre, 0.0)          # centring: t is shift-invariant, improves precision
    W = finite.astype(np.float64)
    p = np.full((n, k), np.nan)
    for start, stop, rows, cols, dist in _neighbourhoods(coords, np.sqrt(2) * r, chunk):
        m = stop - start
        groups = []
        for sel in (dist < r, dist >= r):          # disc, doughnut ring
            rr, cc = rows[sel], cols[sel]
            cnt = np.stack([np.bincount(rr, W[cc, j], m) for j in range(k)], axis=1)
            s1 = np.stack([np.bincount(rr, Xc[cc, j], m) for j in range(k)], axis=1)
            s2 = np.stack([np.bincount(rr, Xc[cc, j] ** 2, m) for j in range(k)], axis=1)
            groups.append((cnt, s1, s2))
        p[start:stop] = _pooled_ttest_p(*groups[0], *groups[1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(np.log(p))


def script3_doughnut(cfg: Config, subjects: Sequence[str]) -> None:
    r = cfg.doughnut_radius
    for s in subjects:
        surf = subject_dir(cfg, s) / "surf"
        for h in HEMIS:
            coords = read_geometry(str(surf / f"{h}.inflated"))[0].astype(np.float64)
            names = doughnut_names(r)
            sources = ([surf / f"{h}.gm_FLAIR_{d}.mgh" for d in GM_DEPTHS]
                       + [surf / f"{h}.wm_FLAIR_{d}.mgh" for d in WM_DEPTHS]
                       + [surf / f"{h}.thickness", surf / f"{h}.w-g.pct.sm5.mgh"])
            X = np.stack([load_overlay(p) for p in sources], axis=1)
            logp = _doughnut_abs_log_p(coords, X, r, cfg.chunk)
            for j, name in enumerate(names):
                save_overlay(_out(cfg, s, f"surf/{h}.{name}.mgh"), logp[:, j])
            _log(cfg, f"[script3] {s} {h}: doughnut done")


def script4_smooth_lcd_doughnut(cfg: Config, subjects: Sequence[str]) -> None:
    _require_freesurfer(cfg)
    for s in subjects:
        surf = subject_dir(cfg, s) / "surf"
        for h in HEMIS:
            for name in ["LCD"] + doughnut_names(cfg.doughnut_radius):
                src = surf / f"{h}.{name}.mgh"
                if src.exists():                   # doughnut maps are optional
                    _fwhm(cfg, s, h, src, surf / f"{h}.{name}.sm10.mgh")


def script5_intrasubject_z(cfg: Config, subjects: Sequence[str]) -> None:
    """z = (x - mean) / std, with mean/std over the cortex of both hemispheres of the same subject."""
    for s in subjects:
        d = subject_dir(cfg, s)
        ctx = {h: cortex_vertices(d, h) for h in HEMIS}
        for m in Z_MEASURES:
            v = {h: load_overlay(_in(cfg, s, f"surf/{h}.{m}.sm10.mgh")) for h in HEMIS}
            pooled = np.concatenate([v[h][ctx[h]] for h in HEMIS])
            mu, sd = np.nanmean(pooled), np.nanstd(pooled, ddof=1)
            for h in HEMIS:
                save_overlay(_out(cfg, s, f"surf/{h}.{m}_z.sm10.mgh"), (v[h] - mu) / sd)
        _log(cfg, f"[script5] {s}: done")


def script6_move_to_xhemi(cfg: Config, subjects: Sequence[str], register: bool = True) -> None:
    """Both hemispheres are mapped onto the LEFT hemisphere of fsaverage_sym, so vertex i means the
    same location in lh, rh and every subject. Note: fsaverage_sym must also be in the SUBJECTS_DIR
    of each subject (a symlink is fine) because surfreg looks it up there."""
    _require_freesurfer(cfg)
    target = fsavg_dir(cfg) / "surf" / "lh.sphere.reg"
    for s in subjects:
        sd, d = subject_parent(cfg, s), subject_dir(cfg, s)
        if register and not (d / "xhemi/surf/lh.fsaverage_sym.sphere.reg").exists():
            # leftovers from an interrupted surfreg make the next run fail ("output already exists")
            for stale in (d / "surf/lh.fsaverage_sym.sphere.reg", d / "xhemi/surf/lh.fsaverage_sym.sphere.reg"):
                stale.unlink(missing_ok=True)
            _fs(["xhemireg", "--s", s], sd)
            _fs(["surfreg", "--s", s, "--t", "fsaverage_sym", "--lh", "--no-annot"], sd)
            _fs(["surfreg", "--s", s, "--t", "fsaverage_sym", "--lh", "--xhemi", "--no-annot"], sd)
        reg = {"lh": d / "surf/lh.fsaverage_sym.sphere.reg",
               "rh": d / "xhemi/surf/lh.fsaverage_sym.sphere.reg"}
        xs = d / "xhemi" / "surf"
        xs.mkdir(parents=True, exist_ok=True)

        def move(h: str, src: Path, dst: Path, required: bool = True) -> bool:
            if not src.exists():
                if required:
                    raise FileNotFoundError(src)
                return False
            _fs(["mris_apply_reg", "--src", src, "--trg", dst, "--streg", reg[h], target], sd)
            return True

        for m in Z_MEASURES:
            for h in HEMIS:
                move(h, d / "surf" / f"{h}.{m}_z.sm10.mgh", xs / f"{h}.{m}_z_on_lh.sm10.mgh")
            a = {h: load_overlay(xs / f"{h}.{m}_z_on_lh.sm10.mgh") for h in HEMIS}
            for h in HEMIS:                         # asymmetry: this hemisphere minus the other
                save_overlay(xs / f"{h}.lh-rh.{m}_z.sm10.mgh", a[h] - a[OTHER[h]])
        for m in ("curv", "sulc"):
            for h in HEMIS:
                move(h, d / "surf" / f"{h}.{m}.mgh", xs / f"{h}.{m}_on_lh.mgh")
        for name in doughnut_names(cfg.doughnut_radius):
            for h in HEMIS:
                move(h, d / "surf" / f"{h}.{name}.sm10.mgh", xs / f"{h}.{name}_on_lh.sm10.mgh", required=False)


@dataclass
class FittedNet:
    model: object            # torch.nn.Sequential
    lo: np.ndarray           # per-feature min of the training data
    hi: np.ndarray           # per-feature max of the training data
    keep: np.ndarray         # non-constant features ('removeconstantrows')
    n_hidden: int
    features: List[str]
    info: dict

    def transform(self, X: np.ndarray) -> np.ndarray:
        """mapminmax to [-1, 1]. NaN -> 0, +inf -> training max, -inf -> training min."""
        X = np.asarray(X, dtype=np.float64)
        X = np.where(np.isnan(X), 0.0, X)
        X = np.where(np.isposinf(X), self.hi, X)
        X = np.where(np.isneginf(X), self.lo, X)
        return _minmax_scale(X, self.lo, self.hi, self.keep)


def _minmax_scale(X, lo, hi, keep) -> np.ndarray:
    lo, hi = np.asarray(lo)[keep], np.asarray(hi)[keep]
    return (2.0 * (X[:, keep] - lo) / (hi - lo) - 1.0).astype(np.float32)


def _make_net(n_in: int, n_hidden: int):
    import torch
    # patternnet: tansig hidden layer, softmax output (softmax is applied in the loss / at prediction)
    return torch.nn.Sequential(torch.nn.Linear(n_in, n_hidden), torch.nn.Tanh(),
                               torch.nn.Linear(n_hidden, 2))


def predict_proba(net: FittedNet, X: np.ndarray, batch: int = 262144) -> np.ndarray:
    """Probability of 'lesional' for each row (= output column 2 of the MATLAB network)."""
    import torch
    device = next(net.model.parameters()).device
    Z = net.transform(X)
    out = []
    with torch.no_grad():
        for i in range(0, len(Z), batch):
            logits = net.model(torch.from_numpy(Z[i:i + batch]).to(device))
            out.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, np.float32)


def _feature_matrix(cfg: Config, sub: str, h: str, feats: Sequence[str]) -> np.ndarray:
    return np.stack([load_overlay(_in(cfg, sub, f"xhemi/surf/{h}.{f}.mgh")) for f in feats],
                    axis=1).astype(np.float32)


def _write_probability_maps(cfg: Config, net: FittedNet, sub: str, t: dict) -> None:
    for h in HEMIS:
        F = _feature_matrix(cfg, sub, h, net.features)[t["cortex"]]
        out = np.zeros(t["n"])
        out[t["cortex"]] = predict_proba(net, F)
        save_overlay(_out(cfg, sub, f"xhemi/classifier/{h}.nn_prob.mgh"), out)


def predict_subjects(cfg: Config, net: FittedNet, subjects: Sequence[str]) -> None:
    """Write nn_prob maps for new subjects (they need Scripts 1-7 outputs first)."""
    t = _template(str(fsavg_dir(cfg)))
    for s in subjects:
        _write_probability_maps(cfg, net, s, t)


def load_model(path: str, device: Optional[str] = None) -> FittedNet:
    import torch
    d = torch.load(path, map_location=device or "cpu", weights_only=False)
    model = _make_net(d["n_in"], d["n_hidden"])
    model.load_state_dict(d["state_dict"])
    model.to(device or "cpu").eval()
    return FittedNet(model, d["lo"], d["hi"], d["keep"], d["n_hidden"], d["features"], d["info"])


def cluster_hemisphere(prob: np.ndarray, thresh: float, t: dict, cfg: Config) -> np.ndarray:
    """Clusters = connected groups of cortical vertices with prob >= thresh, numbered 1, 2, ... by
    decreasing peak value; kept if area > min area (and >= min vertices); at most max_clusters.
    Gives the same clusters as the original region-growing loop."""
    adj, ctx, area = t["adj"], t["cortex"], t["area"]
    n = len(prob)
    high = np.zeros(n, dtype=bool)
    high[ctx] = prob[ctx] >= thresh
    idx = np.flatnonzero(high)
    labels = np.zeros(n, dtype=np.int32)
    if idx.size == 0:
        return labels
    ncomp, comp = connected_components(adj[idx][:, idx], directed=False)
    vals = prob[idx]
    peak = np.full(ncomp, -np.inf)
    np.maximum.at(peak, comp, vals)
    at_peak = vals == peak[comp]
    first = np.full(ncomp, np.iinfo(np.int64).max)        # tie-break: lowest vertex index at the peak
    np.minimum.at(first, comp[at_peak], idx[at_peak])
    order = np.lexsort((first, -peak))
    n_kept = 0
    for i, c in enumerate(order):
        if (i > 0 and peak[c] <= thresh) or n_kept == cfg.max_clusters:
            break
        members = idx[comp == c]
        if area[members].sum() > cfg.min_cluster_area_mm2 and len(members) >= cfg.min_cluster_vertices:
            n_kept += 1
            labels[members] = n_kept
    return labels


def script9_cluster(cfg: Config, subjects: Sequence[str]) -> None:
    t = _template(str(fsavg_dir(cfg)))
    for s in list(subjects):
        prob = {h: load_overlay(_in(cfg, s, f"xhemi/classifier/{h}.nn_prob.mgh")) for h in HEMIS}
        combined = np.sort(np.concatenate([prob[h][t["cortex"]] for h in HEMIS]))
        k = int(np.floor((1.0 - cfg.top_fraction) * len(combined) + 0.5))   # MATLAB round()
        thresh = combined[max(k, 1) - 1]                                   # threshold shared by lh and rh
        for h in HEMIS:
            save_overlay(_out(cfg, s, f"xhemi/classifier/{h}.nn_clusters.mgh"),
                         cluster_hemisphere(prob[h], thresh, t, cfg))
        _log(cfg, f"[script9] {s}: threshold={thresh:.4f}")


def script10_rank_clusters(cfg: Config, subjects: Sequence[str], top_k: int = 5) -> dict:
    """Writes {lh,rh}.nn_top1.mgh and {lh,rh}.nn_top5.mgh (values = rank 1..k) and ranking.json."""
    if cfg.rank_by not in ("max", "mean"):
        raise ValueError("cfg.rank_by must be 'max' or 'mean'")
    result = {}
    for s in list(subjects):
        prob = {h: load_overlay(_in(cfg, s, f"xhemi/classifier/{h}.nn_prob.mgh")) for h in HEMIS}
        clus = {h: np.rint(load_overlay(_in(cfg, s, f"xhemi/classifier/{h}.nn_clusters.mgh"))).astype(int)
                for h in HEMIS}
        ranked = []
        for h in HEMIS:
            for c in np.unique(clus[h]):
                if c == 0:
                    continue
                v = prob[h][clus[h] == c]
                score = v.max() if cfg.rank_by == "max" else v.mean()
                ranked.append((float(score), h, int(c)))
        ranked.sort(key=lambda e: -e[0])
        for name, k in (("nn_top1", 1), (f"nn_top{top_k}", top_k)):
            for h in HEMIS:
                out = np.zeros(len(clus[h]))
                for rank, (_, hh, c) in enumerate(ranked[:k], 1):
                    if hh == h:
                        out[clus[h] == c] = rank
                save_overlay(_out(cfg, s, f"xhemi/classifier/{h}.{name}.mgh"), out)
        with open(_out(cfg, s, "xhemi/classifier/ranking.json"), "w") as f:
            json.dump([{"rank": i, "score": sc, "hemi": h, "cluster": c}
                       for i, (sc, h, c) in enumerate(ranked, 1)], f, indent=2)
        result[s] = ranked
    return result

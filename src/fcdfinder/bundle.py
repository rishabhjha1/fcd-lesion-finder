"""Model bundle: the trained weights and the control statistics, in one folder.

    models/
      manifest.json                    contents, training data, settings, checksums
      meld/classifier.pt               vertex classifier
      meld/normative_controls.npz      per-vertex mean and SD of each surface feature in healthy controls
      nnunet/E2_T1FLAIR/               nnU-Net, T1 + FLAIR (fold_0 ... fold_4)
      nnunet/E3_T1FLAIR_MELDprior/     nnU-Net, T1 + FLAIR + surface prior (fold_0 ... fold_4)

Get the published bundle:
    fcdfinder models download <url of fcdfinder_models.tar>

Or build one from your own training run:
    fcdfinder models make --out models --e2 <nnU-Net model folder> --e3 <nnU-Net model folder> \\
        --classifier classifier.pt --controls-dir <SUBJECTS_DIR> --controls controls.txt
The bundle holds no images.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np

MODELS = {"E2": "nnunet/E2_T1FLAIR", "E3": "nnunet/E3_T1FLAIR_MELDprior"}
CHANNELS = {"E2": ["T1", "FLAIR"], "E3": ["T1", "FLAIR", "meld_prob_rank"]}

# How the training data were processed. New scans must be processed the same way.
DEFAULTS = {
    "fastsurfer_args": ["--3T", "--vox_size", "1", "--no_cereb", "--no_hypothal"],
    "projection": {"cortex_fractions": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                   "wm_depths_mm": [0.5, 1.0, 1.5, 2.0], "fill_voxels": 1},
    "threshold": 0.5,
    "min_cluster_voxels": 20,
    "meld_top_k": 5,
}


@dataclass
class Bundle:
    root: Path
    manifest: dict

    @property
    def classifier(self) -> Path:
        return self.root / "meld" / "classifier.pt"

    @property
    def normative(self) -> Path:
        return self.root / "meld" / "normative_controls.npz"

    def nnunet(self, key: str) -> Path:
        return self.root / MODELS[key]

    def folds(self, key: str) -> List[int]:
        return sorted(int(p.parent.name.split("_")[1]) for p in self.nnunet(key).glob("fold_*/checkpoint_final.pth"))

    def setting(self, name: str):
        return self.manifest.get("settings", {}).get(name, DEFAULTS[name])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load(root: Path, verify: bool = False) -> Bundle:
    root = Path(root)
    mf = root / "manifest.json"
    if not mf.exists():
        raise FileNotFoundError(f"No model bundle at {root} (manifest.json missing)")
    b = Bundle(root, json.loads(mf.read_text()))
    missing = [p for p in (b.classifier, b.normative) if not p.exists()]
    missing += [b.nnunet(k) for k in MODELS if not b.folds(k)]
    if missing:
        raise FileNotFoundError("Model bundle incomplete, missing: " + ", ".join(map(str, missing)))
    if verify:
        bad = [rel for rel, digest in b.manifest.get("files", {}).items() if _sha256(root / rel) != digest]
        if bad:
            raise ValueError("Model files changed or damaged: " + ", ".join(bad))
    return b


# ----------------------------------------------------------------------------------------------
# download
# ----------------------------------------------------------------------------------------------
def download(url: str, out: Path) -> Bundle:
    """Fetch a bundle .tar (or use a local one), unpack it into `out` and check every checksum."""
    out = Path(out).expanduser()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    with tempfile.TemporaryDirectory() as tmp:
        if Path(url).exists():
            archive = Path(url)
        else:
            archive = Path(tmp) / "bundle.tar"
            print(f"Downloading {url} ...", flush=True)
            urllib.request.urlretrieve(url, archive)
        unpacked = Path(tmp) / "unpacked"
        with tarfile.open(archive) as t:
            try:
                t.extractall(unpacked, filter="data")
            except TypeError:                                  # Python < 3.12
                t.extractall(unpacked)
        manifests = list(unpacked.rglob("manifest.json"))
        if len(manifests) != 1:
            raise ValueError("The archive does not contain exactly one manifest.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists():
            out.rmdir()
        shutil.move(str(manifests[0].parent), out)
    b = load(out, verify=True)
    print(f"Models ready in {out}")
    return b


# ----------------------------------------------------------------------------------------------
# make (from a training run)
# ----------------------------------------------------------------------------------------------
def normative_stats(core, subjects_dir: Path, controls: List[str], fsavg: Path) -> Dict[str, np.ndarray]:
    """Mean and SD (ddof=1) over the controls of every feature that gets z-scored. Stored once, so a
    new scan is normalised exactly as the training patients were, without the control scans."""
    t = core._template(str(fsavg))
    ctx = t["cortex"]
    out = {"cortex": ctx.astype(np.int32), "n_controls": np.array(len(controls))}
    for m in core.z_by_controls_measures():
        for h in core.HEMIS:
            C = np.stack([core.load_overlay(subjects_dir / c / "xhemi" / "surf" / f"{h}.{m}.mgh")[ctx]
                          for c in controls])
            out[f"{m}|{h}|mean"] = np.nanmean(C, axis=0).astype(np.float32)
            out[f"{m}|{h}|sd"] = np.nanstd(C, axis=0, ddof=1).astype(np.float32)
    return out


def make(out: Path, e2: Path, e3: Path, classifier: Path, controls_dir: Path, controls: List[str],
         fsavg: Path, note: str = "", settings: dict | None = None) -> Path:
    from . import surface
    out = Path(out).expanduser()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty")
    (out / "meld").mkdir(parents=True)
    for key, src in (("E2", Path(e2)), ("E3", Path(e3))):
        dst = out / MODELS[key]
        dst.mkdir(parents=True)
        for f in ("dataset.json", "plans.json", "dataset_fingerprint.json"):
            if (src / f).exists():
                shutil.copy2(src / f, dst / f)
        folds = sorted(src.glob("fold_*/checkpoint_final.pth"))
        if not folds:
            raise FileNotFoundError(f"no fold_*/checkpoint_final.pth in {src}")
        for ck in folds:
            (dst / ck.parent.name).mkdir()
            shutil.copy2(ck, dst / ck.parent.name / ck.name)
        print(f"{key}: {len(folds)} folds from {src}", flush=True)
    shutil.copy2(classifier, out / "meld" / "classifier.pt")
    print(f"control statistics from {len(controls)} controls ...", flush=True)
    np.savez_compressed(out / "meld" / "normative_controls.npz",
                        **normative_stats(surface, Path(controls_dir), controls, Path(fsavg)))
    files = {str(p.relative_to(out)): _sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    manifest = {
        "name": "FCD Lesion Finder models",
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "training_data": {"note": note, "controls": len(controls)},
        "models": {"E2": "nnU-Net v2 3d_fullres, T1 + FLAIR, 5-fold ensemble",
                   "E3": "nnU-Net v2 3d_fullres, T1 + FLAIR + surface prior, 5-fold ensemble",
                   "surface": "vertex classifier on z-scored surface features"},
        "settings": {**DEFAULTS, **(settings or {})},
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Bundle written to {out}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fcdfinder models", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download", help="download and unpack a bundle")
    d.add_argument("url", help="URL or local path of fcdfinder_models.tar")
    d.add_argument("--out", default=None, help="target folder (default: $FCDF_MODELS)")
    v = sub.add_parser("verify", help="check a bundle is complete and undamaged")
    v.add_argument("path", nargs="?")
    m = sub.add_parser("make", help="build a bundle from trained models")
    m.add_argument("--out", required=True)
    m.add_argument("--e2", required=True, help="nnU-Net model folder (T1 + FLAIR)")
    m.add_argument("--e3", required=True, help="nnU-Net model folder (T1 + FLAIR + prior)")
    m.add_argument("--classifier", required=True, help="vertex classifier .pt trained on all patients")
    m.add_argument("--controls-dir", required=True, help="SUBJECTS_DIR holding the processed controls")
    m.add_argument("--controls", required=True, help="text file, one control subject per line")
    m.add_argument("--fsaverage-sym", help="default: <controls-dir>/fsaverage_sym")
    m.add_argument("--note", default="", help="free text: where the training data came from")
    a = ap.parse_args(argv)

    from .settings import load as load_settings
    default = load_settings().models
    try:
        if a.cmd == "download":
            download(a.url, Path(a.out) if a.out else default)
        elif a.cmd == "make":
            names = [c.strip() for c in Path(a.controls).read_text().splitlines() if c.strip()]
            make(Path(a.out), Path(a.e2), Path(a.e3), Path(a.classifier), Path(a.controls_dir), names,
                 Path(a.fsaverage_sym or Path(a.controls_dir) / "fsaverage_sym"), a.note)
        else:
            b = load(Path(a.path) if a.path else default, verify=True)
            print(f"OK: {b.root} (E2 folds {b.folds('E2')}, E3 folds {b.folds('E3')})")
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        print(f"Problem: {e}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

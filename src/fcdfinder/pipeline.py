"""Run one T1 + FLAIR through the whole method.

    1  inputs      import and check the scans (NIfTI, MGZ or DICOM)
    2  fastsurfer  segmentation and surfaces in 1 mm conformed space (the slow step)
    3  flair       register FLAIR to T1 (bbregister)
    4  features    surface features, moved to fsaverage_sym
    5  surface     z-scores against the stored control statistics, classifier, top-5 clusters
    6  volumes     T1, FLAIR and the surface prior as volumes
    7  nnunet      E2 (T1 + FLAIR) and E3 (T1 + FLAIR + prior), 5-fold ensembles
    8  combine     findings and tiers
    9  outputs     masks in the original T1 and FLAIR spaces, report, zip

Each step is skipped if it already finished, so a stopped job can be resumed.
Settings that affect the result (FastSurfer flags, projection, thresholds) come from the model
bundle, so a scan is processed the same way as the training data.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import time
import traceback
import zipfile
from pathlib import Path
from typing import Callable, Optional

import nibabel as nib
import numpy as np

from . import bundle as bundle_mod
from . import fusion, inputs, report
from .jobs import STEPS, Job
from .settings import Settings

SUBJECT = "case"


# ----------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------
def _run(job: Job, cmd, cwd: Optional[Path] = None, env: Optional[dict] = None) -> None:
    cmd = [str(c) for c in cmd]
    job.log("$ " + " ".join(cmd))
    with open(job.log_file, "a") as f:
        r = subprocess.run(cmd, cwd=cwd, env=env or os.environ.copy(), stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed (exit {r.returncode}) - see log.txt")


def activate_freesurfer(s: Settings, subjects_dir: Path) -> None:
    """Load FreeSurfer's environment into this process (like `source SetUpFreeSurfer.sh`)."""
    env = subprocess.run(["bash", "-c", f"export FREESURFER_HOME='{s.freesurfer_home}'; "
                          "source $FREESURFER_HOME/SetUpFreeSurfer.sh >/dev/null 2>&1; env -0"],
                         capture_output=True).stdout.decode()
    for kv in env.split("\0"):
        k, _, v = kv.partition("=")
        if k and k not in ("PWD", "OLDPWD", "SHLVL", "_"):
            os.environ[k] = v
    os.environ["SUBJECTS_DIR"] = str(subjects_dir)
    os.environ["FS_LICENSE"] = str(s.fs_license)
    if shutil.which("mri_vol2vol") is None:
        raise RuntimeError(f"FreeSurfer could not be loaded from {s.freesurfer_home}")
    for t in ("fsaverage", "fsaverage_sym"):              # the subject folder must contain the templates
        link = subjects_dir / t
        if not link.exists():
            link.symlink_to(s.freesurfer_home / "subjects" / t)


def _save(arr, affine, path: Path, dtype=np.float32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(arr, dtype=dtype), affine), str(path))


def load_nnunet_probability(npz: Path, seg_nii: Path) -> np.ndarray:
    """nnU-Net saves probabilities in its reader's axis order, which can be the reverse of nibabel's.
    Use whichever orientation agrees with nnU-Net's own segmentation of the case."""
    p = np.load(npz)["probabilities"][1].astype(np.float32)
    seg = np.asarray(nib.load(str(seg_nii)).dataobj) > 0
    candidates = [c for c in (p, p.transpose(2, 1, 0)) if c.shape == seg.shape]
    if not candidates:
        raise ValueError(f"probability shape {p.shape} does not match segmentation {seg.shape}")
    return max(candidates, key=lambda c: ((c >= 0.5) == seg).mean())


# ----------------------------------------------------------------------------------------------
# the steps
# ----------------------------------------------------------------------------------------------
class Pipeline:
    def __init__(self, s: Settings, job: Job, progress: Optional[Callable[[str], None]] = None):
        self.s, self.job = s, job
        self.notify = progress or (lambda msg: None)
        self.sd = job.work / "subjects"
        self.d = self.sd / SUBJECT
        self.vol = job.work / "volumes"
        self._core = None
        self._bundle = None

    @property
    def core(self):
        if self._core is None:
            from . import surface
            surface.set_command_log(self.job.log_file)
            self._core = surface
        return self._core

    @property
    def bundle(self):
        if self._bundle is None:
            self._bundle = bundle_mod.load(self.s.models)
        return self._bundle

    def cfg(self):
        return self.core.Config(subjects_dir=str(self.sd))

    # 1 -------------------------------------------------------------------------------------
    def step_inputs(self, t1: Path, flair: Path) -> None:
        checks = inputs.prepare(t1, flair, self.job.input)
        warn = [w for c in checks for w in c.warnings]
        self.job.update(scans=[c.__dict__ for c in checks],
                        warnings=self.job.read().get("warnings", []) + warn)

    # 2 -------------------------------------------------------------------------------------
    def step_fastsurfer(self) -> None:
        self.sd.mkdir(parents=True, exist_ok=True)
        if all((self.d / "surf" / f).exists() for f in ("lh.sphere", "rh.sphere", "lh.w-g.pct.mgh", "rh.w-g.pct.mgh")):
            return
        device = self.s.fastsurfer_device or self.s.resolved_device()
        args = list(self.bundle.setting("fastsurfer_args"))
        cmd = [self.s.fastsurfer_home / "run_fastsurfer.sh", "--t1", self.job.input / "T1.nii.gz",
               "--sid", SUBJECT, "--sd", self.sd, "--fs_license", self.s.fs_license,
               "--py", self.s.fastsurfer_python, "--threads", self.s.threads, "--device", device,
               *args, "--allow_root"]
        env = dict(os.environ, FREESURFER_HOME=str(self.s.freesurfer_home), FS_LICENSE=str(self.s.fs_license),
                   PYTHONPATH=str(self.s.fastsurfer_home))
        _run(self.job, cmd, cwd=self.s.fastsurfer_home, env=env)

    # 3 -------------------------------------------------------------------------------------
    def step_flair(self) -> None:
        if not (self.d / "mri" / "FLAIR.mgz").exists():
            self.core.supp1_register_flair(self.cfg(), {SUBJECT: str(self.job.input / "FLAIR.nii.gz")})

    # 4 -------------------------------------------------------------------------------------
    def step_features(self) -> None:
        c, cfg = self.core, self.cfg()
        c.script1_sample_flair_and_smooth(cfg, [SUBJECT])
        c.script2_local_cortical_deformation(cfg, [SUBJECT])
        c.script3_doughnut(cfg, [SUBJECT])
        c.script4_smooth_lcd_doughnut(cfg, [SUBJECT])
        c.script5_intrasubject_z(cfg, [SUBJECT])
        c.script6_move_to_xhemi(cfg, [SUBJECT])

    # 5 -------------------------------------------------------------------------------------
    def step_surface(self) -> None:
        """z-score against the stored control statistics, then the classifier, clusters and ranks."""
        c, cfg = self.core, self.cfg()
        norm = np.load(self.bundle.normative)
        t = c._template(str(self.sd / "fsaverage_sym"))
        ctx = norm["cortex"]
        if not np.array_equal(ctx, t["cortex"]):
            raise RuntimeError("fsaverage_sym cortex differs from the one the controls were measured on")
        for m in c.z_by_controls_measures():
            for h in c.HEMIS:
                x = c.load_overlay(self.d / "xhemi" / "surf" / f"{h}.{m}.mgh")
                out = np.zeros_like(x)
                with np.errstate(divide="ignore", invalid="ignore"):
                    out[ctx] = (x[ctx] - norm[f"{m}|{h}|mean"]) / norm[f"{m}|{h}|sd"]
                c.save_overlay(self.d / "xhemi" / "surf" / f"{h}.Z_by_controls.{m}.mgh", out)
        net = c.load_model(str(self.bundle.classifier), "cpu")
        c.predict_subjects(cfg, net, [SUBJECT])
        c.script9_cluster(cfg, [SUBJECT])
        c.script10_rank_clusters(cfg, [SUBJECT], top_k=int(self.bundle.setting("meld_top_k")))

    # 6 -------------------------------------------------------------------------------------
    def step_volumes(self) -> None:
        from .projection import HEMIS, load_overlay, project_template_maps, rank_normalise, template_cortex
        d, fsavg, proj = self.d, self.sd / "fsaverage_sym", self.bundle.setting("projection")
        ref = nib.load(str(d / "mri" / "orig.mgz"))
        mask = np.asarray(nib.load(str(d / "mri" / "mask.mgz")).dataobj) > 0
        t1 = d / "mri" / ("orig_nu.mgz" if (d / "mri" / "orig_nu.mgz").exists() else "orig.mgz")
        flair = d / "mri" / ("FLAIR.prenorm.mgz" if (d / "mri" / "FLAIR.prenorm.mgz").exists() else "FLAIR.mgz")
        _save(np.asarray(nib.load(str(t1)).dataobj, np.float32) * mask, ref.affine, self.vol / "T1.nii.gz")
        _save(np.asarray(nib.load(str(flair)).dataobj, np.float32) * mask, ref.affine, self.vol / "FLAIR.nii.gz")
        cortex = template_cortex(fsavg)
        prob = {h: load_overlay(d / f"xhemi/classifier/{h}.nn_prob.mgh") for h in HEMIS}
        img = project_template_maps(d, rank_normalise(prob, cortex), fsavg, proj)
        _save(np.asarray(img.dataobj) * mask, ref.affine, self.vol / "meld_prob_rank.nii.gz")
        # top-5 clusters with their rank. Project (k + 1 - rank) so the better rank wins where two touch.
        k = int(self.bundle.setting("meld_top_k"))
        top = {h: load_overlay(d / f"xhemi/classifier/{h}.nn_top{k}.mgh") for h in HEMIS}
        score = {h: np.where(top[h] > 0, k + 1 - top[h], 0).astype(np.float32) for h in HEMIS}
        img = project_template_maps(d, score, fsavg, {**proj, "fill_voxels": 0})
        v = np.rint(np.asarray(img.dataobj)) * mask
        _save(np.where(v > 0, k + 1 - v, 0), ref.affine, self.vol / "surface_rank.nii.gz", np.uint8)
        parc = d / "mri" / "aparc.DKTatlas+aseg.deep.mgz"
        if parc.exists():
            _save(np.asarray(nib.load(str(parc)).dataobj), ref.affine, self.vol / "parcellation.nii.gz", np.int16)

    # 7 -------------------------------------------------------------------------------------
    def step_nnunet(self) -> None:
        nn = self.job.work / "nnunet"
        env = dict(os.environ, nnUNet_raw=str(nn), nnUNet_preprocessed=str(nn), nnUNet_results=str(nn),
                   nnUNet_compile="f")
        device = self.s.resolved_device()
        for key in ("E2", "E3"):
            inp, out = nn / f"in_{key}", nn / f"out_{key}"
            inp.mkdir(parents=True, exist_ok=True)
            for i, ch in enumerate(bundle_mod.CHANNELS[key]):
                dst = inp / f"{SUBJECT}_{i:04d}.nii.gz"
                if not dst.exists():
                    shutil.copy2(self.vol / f"{ch}.nii.gz", dst)
            if (out / f"{SUBJECT}.npz").exists():
                continue
            folds = [str(f) for f in self.bundle.folds(key)]
            self.notify(f"Segmentation model {key} ({len(folds)} folds, {device})")
            _run(self.job, ["nnUNetv2_predict_from_modelfolder", "-i", inp, "-o", out, "-m", self.bundle.nnunet(key),
                            "-f", *folds, "-chk", "checkpoint_final.pth", "--save_probabilities",
                            "-device", device, "-npp", "1", "-nps", "1"], env=env)

    # 8 -------------------------------------------------------------------------------------
    def step_combine(self) -> None:
        nn = self.job.work / "nnunet"
        p = {k: load_nnunet_probability(nn / f"out_{k}" / f"{SUBJECT}.npz", nn / f"out_{k}" / f"{SUBJECT}.nii.gz")
             for k in ("E2", "E3")}
        combine_and_save(self.job, self.vol, p["E3"], p["E2"],
                         threshold=float(self.bundle.setting("threshold")),
                         min_voxels=int(self.bundle.setting("min_cluster_voxels")))

    # 9 -------------------------------------------------------------------------------------
    def step_outputs(self) -> None:
        conf, res = self.job.results / "conformed", self.job.results
        for d in ("native_T1", "native_FLAIR"):
            (res / d).mkdir(parents=True, exist_ok=True)
        lta = self.d / "mri" / "transforms" / "FLAIR.lta"
        for name, interp in (("findings_labels", "--nearest"), ("lesion_outline", "--nearest"),
                             ("high_confidence", "--nearest"), ("screening_candidates", "--nearest"),
                             ("probability_E3", "--trilin"), ("probability_E2", "--trilin")):
            src = conf / f"{name}.nii.gz"
            _run(self.job, ["mri_vol2vol", "--mov", src, "--targ", self.job.input / "T1.nii.gz", "--regheader",
                            interp, "--o", res / "native_T1" / f"{name}.nii.gz"])
            _run(self.job, ["mri_vol2vol", "--mov", self.job.input / "FLAIR.nii.gz", "--targ", src, "--lta", lta,
                            "--inv", interp, "--o", res / "native_FLAIR" / f"{name}.nii.gz"])
        for scan in ("T1", "FLAIR"):                        # each mask folder gets its own scan
            shutil.copy2(self.job.input / f"{scan}.nii.gz", res / f"native_{scan}" / f"{scan}.nii.gz")
        finish(self.job, self.bundle.manifest)

    # ---------------------------------------------------------------------------------------
    def run(self, t1: Optional[Path] = None, flair: Optional[Path] = None) -> None:
        job = self.job
        job.update(status="running", started=job.read().get("started") or time.strftime("%Y-%m-%dT%H:%M:%S"))
        try:
            if not job.is_done("inputs"):
                self._timed("inputs", lambda: self.step_inputs(t1, flair))
            problems = self.s.problems()
            if problems:
                raise RuntimeError("Not ready to run:\n- " + "\n- ".join(problems))
            activate_freesurfer(self.s, self.sd)
            for key, fn in (("fastsurfer", self.step_fastsurfer), ("flair", self.step_flair),
                            ("features", self.step_features), ("surface", self.step_surface),
                            ("volumes", self.step_volumes), ("nnunet", self.step_nnunet),
                            ("combine", self.step_combine), ("outputs", self.step_outputs)):
                if not job.is_done(key):
                    self._timed(key, fn)
            if not self.s.keep_intermediate:
                shutil.rmtree(job.work, ignore_errors=True)
            job.update(status="done", message="Finished", finished=time.strftime("%Y-%m-%dT%H:%M:%S"))
        except Exception as e:
            job.log(traceback.format_exc())
            job.update(status="failed", message=str(e))
            raise

    def _timed(self, key: str, fn) -> None:
        text = dict((k, t) for k, t, _ in STEPS)[key]
        self.job.update(message=text, current_step=key)
        self.job.log(f"--- {text}")
        self.notify(text)
        t0 = time.time()
        fn()
        self.job.step_done(key, (time.time() - t0) / 60)


# ----------------------------------------------------------------------------------------------
# shared with the demo
# ----------------------------------------------------------------------------------------------
def combine_and_save(job: Job, vol: Path, p_e3: np.ndarray, p_e2: np.ndarray,
                     threshold: float = 0.5, min_voxels: int = 20) -> fusion.Result:
    ref = nib.load(str(vol / "T1.nii.gz"))
    surface = np.asarray(nib.load(str(vol / "surface_rank.nii.gz")).dataobj).astype(np.int16)
    parc_path = vol / "parcellation.nii.gz"
    parc = np.asarray(nib.load(str(parc_path)).dataobj) if parc_path.exists() else None
    voxel_ml = float(np.prod(ref.header.get_zooms()[:3])) / 1000
    r = fusion.build(p_e3, p_e2, surface, ref.affine, parc, threshold, min_voxels, voxel_ml)
    conf = job.results / "conformed"
    _save(r.label_map, ref.affine, conf / "findings_labels.nii.gz", np.int16)
    _save(r.outline_e3, ref.affine, conf / "lesion_outline.nii.gz", np.uint8)
    _save(r.confirmed_e2, ref.affine, conf / "high_confidence.nii.gz", np.uint8)
    _save(r.union, ref.affine, conf / "screening_candidates.nii.gz", np.uint8)
    _save(p_e3, ref.affine, conf / "probability_E3.nii.gz")
    _save(p_e2, ref.affine, conf / "probability_E2.nii.gz")
    _save(surface, ref.affine, conf / "surface_rank.nii.gz", np.uint8)
    for name in ("T1", "FLAIR", "parcellation"):
        if (vol / f"{name}.nii.gz").exists():
            shutil.copy2(vol / f"{name}.nii.gz", conf / f"{name}.nii.gz")
    report.write_tables(job.results, r.findings)
    job.update(summary=fusion.summary(r.findings))
    return r


def finish(job: Job, manifest: Optional[dict] = None) -> None:
    """Write the report, then zip everything in results/."""
    report.write_report(job, manifest or {})
    z = job.results / "results.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(job.results.rglob("*")):
            if p.is_file() and p != z:
                zf.write(p, p.relative_to(job.results))


def run_job(s: Settings, job: Job, t1: Optional[Path] = None, flair: Optional[Path] = None,
            progress: Optional[Callable[[str], None]] = None) -> Job:
    Pipeline(s, job, progress).run(t1, flair)
    return job

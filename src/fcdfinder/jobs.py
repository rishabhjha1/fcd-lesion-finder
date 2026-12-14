"""One folder per analysis. job.json records progress, so the app and the command line agree.

    <jobs>/<job id>/
        job.json        status, steps done, timings, warnings
        log.txt         everything the tools printed
        input/          T1.nii.gz, FLAIR.nii.gz (renamed; no original file names or DICOM headers)
        work/           intermediate files (FreeSurfer subject, model inputs and outputs)
        results/        what the user gets: report.html, findings.csv, masks, results.zip
"""
from __future__ import annotations

import datetime as dt
import json
import secrets
import shutil
import threading
from pathlib import Path
from typing import List, Optional

STEPS = [
    ("inputs", "Check and import the scans", 1),
    ("fastsurfer", "FastSurfer: brain segmentation and cortical surfaces", 60),
    ("flair", "Register the FLAIR to the T1", 5),
    ("features", "Surface features (thickness, grey-white blurring, FLAIR signal)", 40),
    ("surface", "Surface detector: compare with healthy controls and score", 5),
    ("volumes", "Prepare the inputs of the segmentation models", 3),
    ("nnunet", "Segmentation models (2 models x 5 folds)", 15),
    ("combine", "Combine the models and locate the findings", 1),
    ("outputs", "Write masks in the original scan spaces and the report", 3),
]
STEP_KEYS = [s[0] for s in STEPS]
_lock = threading.Lock()


class Job:
    def __init__(self, root: Path):
        self.root = Path(root)

    # ---- folders ------------------------------------------------------------------------
    @property
    def id(self) -> str:
        return self.root.name

    @property
    def input(self) -> Path:
        return self.root / "input"

    @property
    def work(self) -> Path:
        return self.root / "work"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def log_file(self) -> Path:
        return self.root / "log.txt"

    # ---- state --------------------------------------------------------------------------
    def read(self) -> dict:
        p = self.root / "job.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def update(self, **fields) -> dict:
        with _lock:
            d = self.read()
            d.update(fields)
            d["updated"] = dt.datetime.now().isoformat(timespec="seconds")
            tmp = self.root / "job.json.tmp"
            tmp.write_text(json.dumps(d, indent=2, default=str))
            tmp.replace(self.root / "job.json")
            return d

    def step_done(self, key: str, minutes: float) -> None:
        d = self.read()
        done = dict(d.get("steps_done", {}))
        done[key] = round(minutes, 1)
        self.update(steps_done=done)

    def is_done(self, key: str) -> bool:
        return key in self.read().get("steps_done", {})

    def log(self, msg: str) -> None:
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        with open(self.log_file, "a") as f:
            f.write(f"[{stamp}] {msg}\n")

    def progress(self) -> tuple[int, int, str]:
        """(minutes of work done, minutes in total, text) using rough step durations."""
        d = self.read()
        done = d.get("steps_done", {})
        total = sum(s[2] for s in STEPS)
        so_far = sum(s[2] for s in STEPS if s[0] in done)
        return so_far, total, d.get("message", "")


def new_job(jobs_root: Path, label: str = "", demo: bool = False) -> Job:
    jobs_root = Path(jobs_root)
    jobs_root.mkdir(parents=True, exist_ok=True)
    jid = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(2)
    job = Job(jobs_root / jid)
    for d in (job.root, job.input, job.work, job.results):
        d.mkdir(parents=True, exist_ok=True)
    job.update(id=jid, label=label.strip()[:60], status="queued", demo=demo,
               created=dt.datetime.now().isoformat(timespec="seconds"), steps_done={}, warnings=[])
    return job


def list_jobs(jobs_root: Path) -> List[Job]:
    root = Path(jobs_root)
    if not root.exists():
        return []
    return sorted((Job(p) for p in root.iterdir() if (p / "job.json").exists()), key=lambda j: j.id, reverse=True)


def find(jobs_root: Path, job_id: str) -> Optional[Job]:
    p = Path(jobs_root) / job_id
    return Job(p) if (p / "job.json").exists() and p.parent == Path(jobs_root) else None


def delete(job: Job) -> None:
    shutil.rmtree(job.root)

"""Browser app.

    fcdfinder app                    http://127.0.0.1:7860, this computer only
    fcdfinder app --host 0.0.0.0     open to the network; set FCDF_AUTH=user:password as well
    fcdfinder app --demo             synthetic results, no models needed

Runs entirely on this machine: no share link, Gradio analytics off.
"""
from __future__ import annotations

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import queue  # noqa: E402
import threading  # noqa: E402
import traceback  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import List, Optional  # noqa: E402

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from . import __version__, jobs  # noqa: E402
from .demo import run_demo  # noqa: E402
from .inputs import InputError  # noqa: E402
from .jobs import STEPS, Job  # noqa: E402
from .pipeline import Pipeline  # noqa: E402
from .report import read_findings  # noqa: E402
from .settings import Settings  # noqa: E402

DISCLAIMER = ("**Research use only - not a medical device.** Trained and tested on one public dataset "
              "(Bonn: 76 patients with FCD type II, 84 healthy controls). Not validated on other scanners, "
              "sites or ages. Every finding must be checked against the images by an expert.")


class Worker:
    """Runs queued analyses one at a time in a background thread."""

    def __init__(self, s: Settings, demo: bool):
        self.s, self.demo = s, demo
        self.q: "queue.Queue[Job]" = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, job: Job) -> int:
        self.q.put(job)
        return self.q.qsize()

    def _loop(self) -> None:
        while True:
            job = self.q.get()
            try:
                if job.read().get("demo"):
                    run_demo(job, step_seconds=2.0)
                else:
                    Pipeline(self.s, job).run()
            except Exception:
                job.log(traceback.format_exc())
            finally:
                self.q.task_done()


def _job_choices(s: Settings) -> List[tuple]:
    out = []
    for j in jobs.list_jobs(s.jobs):
        d = j.read()
        out.append((f"{j.id}  {d.get('label', '')}".strip(), j.id))
    return out


def _status_text(job: Job) -> str:
    d = job.read()
    status = d.get("status", "?")
    done, total, msg = job.progress()
    if status == "queued":
        return "**Waiting** for the analyses ahead of it to finish."
    if status == "running":
        n = len(d.get("steps_done", {}))
        left = max(total - done, 1)
        return (f"**Running** - step {min(n + 1, len(STEPS))} of {len(STEPS)}: {msg}\n\n"
                f"About {left} min left on a typical workstation (most of it is FastSurfer). "
                "You can close this page; the analysis keeps going.")
    if status == "failed":
        tail = job.log_file.read_text().splitlines()[-15:] if job.log_file.exists() else []
        return f"**Failed:** {msg}\n\n```\n" + "\n".join(tail) + "\n```"
    summ = d.get("summary", {})
    warn = "".join(f"\n\n> {w}" for w in d.get("warnings", []))
    if not summ.get("n_findings"):
        return "**Finished: no findings.** A negative result does not rule out FCD." + warn
    return (f"**Finished: {summ['n_findings']} finding(s)** - {summ['n_confirmed']} confirmed, "
            f"{summ['n_outlined'] - summ['n_confirmed']} outlined, {summ['n_screening_only']} screening-only. "
            "Open the report for the images and how to read them." + warn)


def _table(job: Job) -> pd.DataFrame:
    rows = [{"#": f.id, "Tier": f.tier, "Hemisphere": f.hemisphere, "Region": f.region,
             "Volume (mL)": f.volume_ml, "Main model": "yes" if f.e3_outline else "",
             "nnU-Net alone": "yes" if f.e2_flagged else "",
             "Surface rank": f.surface_rank or ""} for f in read_findings(job.results)]
    return pd.DataFrame(rows or [{"#": "", "Tier": "", "Hemisphere": "no findings"}])


def build(s: Settings, demo: bool = False) -> gr.Blocks:
    worker = Worker(s, demo)
    s.jobs.mkdir(parents=True, exist_ok=True)

    def submit(t1, flair, label):
        if not demo and (t1 is None or flair is None):
            return "Please add both a T1 and a FLAIR scan.", gr.update(), gr.update()
        job = jobs.new_job(s.jobs, label=label or "", demo=demo)
        try:
            if t1 is not None and flair is not None:
                p = Pipeline(s, job)
                p._timed("inputs", lambda: p.step_inputs(Path(t1), Path(flair)))
            elif demo:
                job.step_done("inputs", 0)
        except InputError as e:
            jobs.delete(job)
            return f"**Could not use these files:** {e}", gr.update(), gr.update()
        pos = worker.submit(job)
        note = "" if pos <= 1 else f" ({pos - 1} analysis/analyses ahead of it)"
        return (f"Started analysis **{job.id}**{note}. Follow it on the Results tab.",
                gr.update(choices=_job_choices(s), value=job.id), gr.Tabs(selected="results"))

    def show(job_id: Optional[str]):
        hidden = gr.update(value=None, visible=False)
        job = jobs.find(s.jobs, job_id) if job_id else None
        if job is None:
            return "Choose an analysis.", hidden, hidden, hidden, ""
        status = job.read().get("status")
        if status != "done":
            return _status_text(job), hidden, hidden, hidden, f"{job_id}:{status}"
        figs = [(str(p), "Overview" if p.stem.startswith("00") else f"Finding {int(p.stem.split('_')[1])}")
                for p in sorted((job.results / "figures").glob("*.png"))]
        files = [str(p) for p in (job.results / "report.html", job.results / "results.zip") if p.exists()]
        return (_status_text(job), gr.update(value=_table(job), visible=True),
                gr.update(value=figs, visible=bool(figs)), gr.update(value=files, visible=True), f"{job_id}:done")

    def poll(job_id: Optional[str], shown: str):
        """Timer callback: refresh a running analysis, leave a finished one alone."""
        if not job_id or shown == f"{job_id}:done":
            return gr.skip(), gr.skip(), gr.skip(), gr.skip(), gr.skip()
        return show(job_id)

    def remove(job_id):
        job = jobs.find(s.jobs, job_id) if job_id else None
        if job is not None and job.read().get("status") not in ("running", "queued"):
            jobs.delete(job)
        return gr.update(choices=_job_choices(s), value=None), "Deleted." if job else ""

    def system() -> str:
        probs = [] if demo else s.problems()
        lines = [f"**FCD Lesion Finder {__version__}**" + (" - DEMO MODE (synthetic results)" if demo else ""),
                 f"- Analyses are stored in `{s.jobs}`",
                 f"- Models: `{s.models}`", f"- Device: {s.resolved_device()}, threads: {s.threads}"]
        lines += ["", "**Ready.**" if not probs else "**Not ready:**"] + [f"- {p}" for p in probs]
        return "\n".join(lines)

    with gr.Blocks(title="FCD Lesion Finder") as ui:
        gr.Markdown(f"# FCD Lesion Finder\n{DISCLAIMER}" + ("\n\n**DEMO MODE:** results are synthetic." if demo else ""))
        with gr.Tabs() as tabs:
            with gr.Tab("New analysis", id="new"):
                gr.Markdown("Add one **3D T1** and one **3D FLAIR** of the same session. Accepted: NIfTI "
                            "(.nii, .nii.gz), .mgz, or a .zip of one DICOM series. Use a study code as the label, "
                            "never a patient name.")
                with gr.Row():
                    t1 = gr.File(label="T1 (3D)", type="filepath")
                    flair = gr.File(label="FLAIR (3D)", type="filepath")
                label = gr.Textbox(label="Label (optional, e.g. study code)", max_lines=1)
                go = gr.Button("Analyse", variant="primary")
                msg = gr.Markdown()
            with gr.Tab("Results", id="results"):
                with gr.Row():
                    pick = gr.Dropdown(choices=_job_choices(s), label="Analysis", scale=4)
                    refresh = gr.Button("Refresh list", scale=1)
                status = gr.Markdown()
                table = gr.Dataframe(label="Findings", interactive=False, visible=False)
                gallery = gr.Gallery(label="Images (radiological view: patient's right on the left). "
                                     "Click to enlarge.", columns=1, height=420, object_fit="contain",
                                     preview=True, visible=False, buttons=["download", "fullscreen"])
                files = gr.File(label="Downloads: report.html (open in any browser) and results.zip (masks)",
                                file_count="multiple", interactive=False, visible=False)
                delete = gr.Button("Delete this analysis", variant="stop")
                deleted = gr.Markdown()
            with gr.Tab("System", id="system"):
                sys_md = gr.Markdown(system())
                gr.Button("Check again").click(system, None, sys_md)

        go.click(submit, [t1, flair, label], [msg, pick, tabs])
        shown = gr.State("")
        outs = [status, table, gallery, files, shown]
        pick.change(show, pick, outs)
        refresh.click(lambda: gr.update(choices=_job_choices(s)), None, pick)
        delete.click(remove, pick, [pick, deleted])
        gr.Timer(5).tick(poll, [pick, shown], outs)
    return ui


def launch(s: Settings, demo: bool = False, host: str = "127.0.0.1", port: int = 7860) -> None:
    auth = os.environ.get("FCDF_AUTH")                  # "user:password"
    if host not in ("127.0.0.1", "localhost") and not auth:
        print("WARNING: the app is reachable from the network without a password. Set FCDF_AUTH=user:password.")
    print(f"FCD Lesion Finder: open http://{'127.0.0.1' if host in ('0.0.0.0', 'localhost') else host}:{port} "
          "in a web browser. Press Ctrl+C to stop.", flush=True)
    build(s, demo).queue().launch(server_name=host, server_port=port, share=False, quiet=True,
                                  auth=tuple(auth.split(":", 1)) if auth else None,
                                  allowed_paths=[str(s.jobs)], css="footer{display:none !important}")

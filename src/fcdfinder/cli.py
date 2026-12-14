"""Command line.

    fcdfinder app [--host 0.0.0.0] [--port 7860] [--demo]     browser app
    fcdfinder run --t1 T1.nii.gz --flair FLAIR.nii.gz          one scan, no browser
    fcdfinder resume <job id>                                  continue a stopped analysis
    fcdfinder check                                            report anything missing
    fcdfinder demo                                             synthetic example report
    fcdfinder models download <url> | verify | make            model bundle
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from . import __version__, jobs
from .settings import load


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "models" in argv:                                  # its own sub-commands and --help
        from .bundle import main as models_main
        i = argv.index("models")
        if "--models" in argv[:i]:
            os.environ["FCDF_MODELS"] = argv[argv.index("--models") + 1]
        return models_main(argv[i + 1:])

    ap = argparse.ArgumentParser(prog="fcdfinder", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("--models", help="model bundle folder (default $FCDF_MODELS or /models)")
    ap.add_argument("--jobs", help="where analyses are stored (default $FCDF_JOBS or /data/jobs)")
    ap.add_argument("--threads", type=int)
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="analyse one T1 + FLAIR")
    r.add_argument("--t1", required=True)
    r.add_argument("--flair", required=True)
    r.add_argument("--label", default="")
    rs = sub.add_parser("resume", help="continue an analysis that stopped")
    rs.add_argument("job_id")
    a_ = sub.add_parser("app", help="start the browser app")
    a_.add_argument("--host", default="127.0.0.1")
    a_.add_argument("--port", type=int, default=7860)
    a_.add_argument("--demo", action="store_true", help="synthetic results; no FreeSurfer or models needed")
    sub.add_parser("check", help="report anything missing")
    sub.add_parser("demo", help="write a synthetic example report")
    sub.add_parser("models", help="download, verify or build the model bundle")
    a = ap.parse_args(argv)

    s = load(models=a.models, jobs=a.jobs, threads=a.threads, device=a.device)
    if a.cmd == "check":
        probs = s.problems()
        print("\n".join(f"- {p}" for p in probs) if probs else "Ready.")
        return 1 if probs else 0
    if a.cmd == "demo":
        from .demo import demo
        job = demo(s.jobs)
        print(f"Demo report: {job.results / 'report.html'}")
        return 0
    if a.cmd == "app":
        from .app import launch
        launch(s, demo=a.demo, host=a.host, port=a.port)
        return 0

    from .pipeline import run_job
    if a.cmd == "run":
        job = jobs.new_job(s.jobs, label=a.label)
        t1, flair = Path(a.t1), Path(a.flair)
    else:
        job = jobs.find(s.jobs, a.job_id)
        if job is None:
            print(f"No analysis {a.job_id} in {s.jobs}")
            return 1
        t1 = flair = None
    print(f"Analysis {job.id} -> {job.root}")
    try:
        run_job(s, job, t1, flair, progress=lambda m: print(f"  {m}", flush=True))
    except Exception as e:
        print(f"FAILED: {e}\nDetails: {job.log_file}\nAfter fixing the problem: fcdfinder resume {job.id}")
        return 1
    print(f"Done. Report: {job.results / 'report.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

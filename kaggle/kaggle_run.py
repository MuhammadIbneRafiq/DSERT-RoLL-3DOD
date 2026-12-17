"""Run a local notebook (or .py script) on Kaggle with the user's datasets attached, wait, download the output.

    python kaggle/kaggle_run.py frame_pictures.ipynb                 # CPU
    python kaggle/kaggle_run.py frame_pictures.ipynb --gpu           # GPU T4 x2
    python kaggle/kaggle_run.py frame_pictures.ipynb --no-wait       # push only
    python kaggle/kaggle_run.py frame_pictures.ipynb --pull-only     # just fetch the last run's output
    python kaggle/kaggle_run.py frame_pictures.ipynb --pattern "\\.zip$|\\.log$"   # download only some files

Each notebook gets its own private Kaggle kernel "<user>/claude-<notebook-name>" (never one of the user's own
kernels), so pushing never overwrites a notebook made in the Kaggle web UI.
Output goes to kaggle/runs/<notebook-name>/output/ (the run log, the executed notebook, /kaggle/working files).
"""
import argparse, json, os, re, shutil, subprocess, sys, time

USER = "muhammadibnerafiq"
DATASETS = [                                    # mounted under /kaggle/input/datasets/<user>/<slug>/
    f"{USER}/vnx-compensated-all-results",      # new runs: compensated Doppler + label sync fix (RESULTS_DIR)
    f"{USER}/vnx-desert-roll-main-results",     # old runs, for the old-vs-new table (OLD_RESULTS_DIR)
    f"{USER}/all-dsert-roll",                   # DSERT-RoLL processed data (DATA_DIR)
]
HERE = os.path.dirname(os.path.abspath(__file__))
DONE = {"complete", "error", "cancelacknowledged", "cancelrequested"}


def kaggle(*args, check=True):
    r = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode:
        sys.exit("kaggle %s failed:\n%s" % (" ".join(args), out))
    return out


def status(kid):
    "Run status; 'unreachable' when the PC's connection drops (the run goes on at Kaggle, so keep waiting)."
    out = kaggle("kernels", "status", kid, check=False)
    m = re.search(r'status "?(?:KernelWorkerStatus\.)?(\w+)"?', out)
    return (m.group(1).lower() if m else "unreachable"), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file", help="notebook (.ipynb) or script (.py) in this repo")
    ap.add_argument("--gpu", action="store_true", help="GPU T4 x2 (counts against the weekly GPU quota)")
    ap.add_argument("--accelerator", help="explicit Kaggle accelerator, e.g. NvidiaTeslaT4, NvidiaTeslaP100")
    ap.add_argument("--no-internet", action="store_true")
    ap.add_argument("--dataset", action="append", default=[], help="extra dataset slug owner/name (repeatable)")
    ap.add_argument("--no-wait", action="store_true", help="push and return")
    ap.add_argument("--pull-only", action="store_true", help="do not push, only download the latest output")
    ap.add_argument("--pattern", help="regex: download only output files whose name matches")
    ap.add_argument("--poll", type=int, default=30, help="seconds between status checks")
    a = ap.parse_args()

    src = os.path.abspath(a.file)
    name = os.path.splitext(os.path.basename(src))[0]
    slug = "claude-" + re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    kid = f"{USER}/{slug}"
    run_dir = os.path.join(HERE, "runs", name)
    push_dir, out_dir = os.path.join(run_dir, "push"), os.path.join(run_dir, "output")

    if not a.pull_only:
        shutil.rmtree(push_dir, ignore_errors=True)
        os.makedirs(push_dir)
        shutil.copy2(src, push_dir)
        meta = {
            "id": kid,
            "title": slug,
            "code_file": os.path.basename(src),
            "language": "python",
            "kernel_type": "notebook" if src.endswith(".ipynb") else "script",
            "is_private": True,
            "enable_gpu": bool(a.gpu or a.accelerator),
            "enable_internet": not a.no_internet,
            "dataset_sources": DATASETS + a.dataset,
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        json.dump(meta, open(os.path.join(push_dir, "kernel-metadata.json"), "w"), indent=2)
        args = ["kernels", "push", "-p", push_dir]
        acc = a.accelerator or ("NvidiaTeslaT4" if a.gpu else None)
        if acc:
            args += ["--accelerator", acc]
        print(kaggle(*args), flush=True)
        print(f"https://www.kaggle.com/code/{kid}", flush=True)
        if a.no_wait:
            return
        time.sleep(15)

    t0 = time.time()
    while True:
        st, raw = status(kid)
        print("[%5.0fs] %s" % (time.time() - t0, st), flush=True)
        if st in DONE or a.pull_only:
            break
        time.sleep(a.poll)

    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    args = ["kernels", "output", kid, "-p", out_dir, "-o", "-q"]
    if a.pattern:
        args += ["--file-pattern", a.pattern]
    for attempt in range(4):                    # downloads sometimes get "connection reset": retry
        out = kaggle(*args, check=False)
        print(out)
        if not re.search(r"(?i)connection|timed? ?out|error", out):
            break
        time.sleep(10 * (attempt + 1))
    files =[os.path.relpath(os.path.join(r, f), out_dir) for r, _, fs in os.walk(out_dir) for f in fs]
    print("downloaded %d files to %s" % (len(files), out_dir))
    for f in sorted(files)[:40]:
        print("  ", f)
    if st != "complete" and not a.pull_only:
        print("RUN DID NOT COMPLETE:", raw)
        sys.exit(1)


if __name__ == "__main__":
    main()

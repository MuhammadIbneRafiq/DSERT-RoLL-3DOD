"""Are DSERT-RoLL labels paired with the right sensor scan?  (GitHub issue Chohoonhee/DSERT-RoLL-3DOD#2)

The issue: in Heavy_Rain/2025_07_16_15_04_01 (val), every label's time_stamp is ~100 ms (one Livox scan) earlier than
the points of the Livox file it is paired with, so label i really belongs to scan i-1. In other drives the label time
sits in the middle of its scan (within ~1 ms).

This script measures that for every drive, for every sensor file whose points carry a per-point time field:
  offset(k) = median point time of scan s  -  label time_stamp of frame s - k
k = 0 is the pairing as released. k = +1 means "scan s belongs to label s+1" (the issue's fix: label i with scan i-1).
It prints, per drive and sensor, offset(-1), offset(0), offset(+1) in ms and the k that is closest to 0, and flags
drives where the released pairing (k = 0) is off by more than half a scan.

    python check_label_sync.py --data_root /kaggle/input/datasets/muhammadibnerafiq/all-dsert-roll   # Kaggle
    python check_label_sync.py --data_root $DATA_ROOT --frames 0                                      # Snellius, every frame

With --strict: exit code 1 if any drive is flagged.
"""
import argparse
import csv
import os
import pickle
import re
import sys

import numpy as np

DRIVE = re.compile(r"\d{4}(_\d{2}){5}$")
TIME_FIELDS = ("timestamp", "time_stamp", "t", "time", "offset_time", "timestamp_ns")
HALF_SCAN_MS = 50.0


def find_data(data_root):
    """processed_data roots (the data may be split over several folders, e.g. one Kaggle part per sensor) and
    drive -> label.pkl."""
    roots, labels = [], {}
    for path, dirs, files in os.walk(data_root, followlinks=True):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for d in [d for d in dirs if DRIVE.match(d)]:
            dirs.remove(d)
            root = os.path.dirname(path)          # path is .../processed_data/<Weather>
            if root not in roots:
                roots.append(root)
            if os.path.exists(os.path.join(path, d, "label.pkl")):
                labels.setdefault(d, os.path.join(path, d, "label.pkl"))
    return roots, labels


def find_splits(data_root):
    split = {}
    for path, dirs, files in os.walk(data_root, followlinks=True):
        dirs[:] = [d for d in dirs if not DRIVE.match(d) and not d.startswith(".")]
        if os.path.basename(path) == "final" and "ImageSets" in path:
            for name in ("train", "val", "test"):
                f = os.path.join(path, name + ".txt")
                if os.path.exists(f):
                    for line in open(f):
                        if line.strip():
                            split.setdefault(os.path.basename(os.path.splitext(line.strip())[0]), name)
    return split


def resolve(roots, rel):
    for r in roots:
        p = os.path.join(r, rel)
        if os.path.exists(p):
            return p
    return ""


def to_seconds(t):
    """Seconds from an epoch time in s / ms / us / ns, guessed from its size."""
    t = np.asarray(t, dtype=np.float64)
    m = np.nanmedian(np.abs(t)) if t.size else 0
    if m > 1e17:
        return t / 1e9
    if m > 1e14:
        return t / 1e6
    if m > 1e11:
        return t / 1e3
    return t


def point_time(path):
    """(median point time in s or None, field used, field names)."""
    try:
        raw = np.load(path)
    except Exception as e:                         # images, corrupt files
        return None, "load failed: %s" % e, None
    names = getattr(raw.dtype, "names", None)
    if not names or raw.size == 0:
        return None, "", names
    field = next((f for f in TIME_FIELDS if f in names), None) or next((f for f in names if "time" in f.lower()), None)
    if field is None:
        return None, "", names
    t = to_seconds(raw[field].reshape(-1))
    t = t[np.isfinite(t) & (t > 1e8)]              # relative per-point offsets cannot be compared with labels
    return (float(np.median(t)) if t.size else None), field, names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kaggle = "/kaggle/input/datasets/muhammadibnerafiq/all-dsert-roll"
    ap.add_argument("--data_root", default=kaggle if os.path.isdir(kaggle) else None,
                    help="DSERT-RoLL root (default on Kaggle: %s)" % kaggle)
    ap.add_argument("--frames", type=int, default=12, help="scans checked per drive, evenly spaced (0 = all)")
    ap.add_argument("--sensors", default="livox_path,radar_path,ouster",
                    help="comma list: info['sensor'] keys, or substrings of them")
    ap.add_argument("--drives", default="", help="comma list of drive names to check (default: all)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any drive/sensor is flagged")
    ap.add_argument("--csv", default="/kaggle/working/label_sync.csv" if os.path.isdir("/kaggle/working")
                    else "label_sync.csv")
    a = ap.parse_args()
    if not a.data_root:
        ap.error("--data_root is required")

    roots, labels = find_data(a.data_root)
    split = find_splits(a.data_root)
    if a.drives:
        keep = set(a.drives.split(","))
        labels = {d: p for d, p in labels.items() if d in keep}
    print("%d drives with label.pkl, %d processed_data roots, split files cover %d drives"
          % (len(labels), len(roots), len(split)))
    if not labels:
        sys.exit("no label.pkl under %s" % a.data_root)

    rows, shown_fields, flagged = [], set(), []
    for n_drive, drive in enumerate(sorted(labels)):
        z = pickle.load(open(labels[drive], "rb"))
        infos = z["info"]
        weather = z.get("meta", {}).get("weather", "?")
        if n_drive == 0:
            print("\nlabel.pkl info keys: %s\nmeta keys: %s\nsensor keys: %s\nfirst frame sensor paths:"
                  % (sorted(infos[0]), sorted(z.get("meta", {})), sorted(infos[0]["sensor"])))
            for k, v in infos[0]["sensor"].items():
                print("   %-22s %s" % (k, v))
            print("time_stamp of frames 0..3: %s" % [infos[i]["time_stamp"] for i in range(min(4, len(infos)))])
        t_label = to_seconds([inf["time_stamp"] for inf in infos])
        keys = [k for k in infos[0]["sensor"] if any(s in k for s in a.sensors.split(","))]
        n = len(infos)
        idx = range(n) if a.frames <= 0 or a.frames >= n else np.unique(np.linspace(1, n - 2, a.frames).astype(int))
        for key in keys:
            offs = {-1: [], 0: [], 1: []}
            field_used = ""
            for s in idx:
                p = resolve(roots, infos[s]["sensor"].get(key) or "")
                if not p:
                    continue
                t, field, names = point_time(p)
                if key not in shown_fields:
                    shown_fields.add(key)
                    print("%s fields: %s (time field: %s)" % (key, names, field or "none"))
                if t is None:
                    break
                field_used = field
                for k in offs:
                    if 0 <= s + k < n:
                        offs[k].append(1e3 * (t - t_label[s + k]))
            if not offs[0]:
                continue
            med = {k: float(np.median(v)) if v else float("nan") for k, v in offs.items()}
            spread = float(np.percentile(offs[0], 90) - np.percentile(offs[0], 10))
            best = min(med, key=lambda k: abs(med[k]) if np.isfinite(med[k]) else 1e9)
            bad = abs(med[0]) > HALF_SCAN_MS
            rows.append(dict(drive=drive, weather=weather, split=split.get(drive, "?"), sensor=key, field=field_used,
                             frames=n, checked=len(offs[0]), off_m1_ms=round(med[-1], 1), off_0_ms=round(med[0], 1),
                             off_p1_ms=round(med[1], 1), spread_p10_p90_ms=round(spread, 1), best_k=best,
                             flagged=int(bad)))
            if bad:
                flagged.append(rows[-1])
        if (n_drive + 1) % 20 == 0:
            print("... %d / %d drives" % (n_drive + 1, len(labels)), flush=True)

    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["drive"])
        w.writeheader()
        w.writerows(rows)

    print("\n%-26s %-11s %-5s %-12s %8s %8s %8s %7s %s" % ("drive", "weather", "split", "sensor", "k=-1", "k=0",
                                                          "k=+1", "best_k", "(offset ms = scan - label)"))
    for r in rows:
        if r["flagged"] or r["drive"] in ("2025_07_16_15_04_01", "2025_07_16_15_40_24"):
            print("%-26s %-11s %-5s %-12s %8.1f %8.1f %8.1f %7d %s" % (
                r["drive"], r["weather"], r["split"], r["sensor"][:12], r["off_m1_ms"], r["off_0_ms"],
                r["off_p1_ms"], r["best_k"], "<-- FLAGGED" if r["flagged"] else ""))
    for key in sorted({r["sensor"] for r in rows}):
        o = np.array([r["off_0_ms"] for r in rows if r["sensor"] == key and not r["flagged"]])
        if o.size:
            print("%s, unflagged drives (%d): released offset median %.1f ms, min %.1f, max %.1f"
                  % (key, o.size, np.median(o), o.min(), o.max()))
    print("\n%d drive/sensor pairs flagged (|offset| > %.0f ms with the released pairing); table in %s"
          % (len(flagged), HALF_SCAN_MS, a.csv))
    sys.exit(1 if (flagged and a.strict) else 0)


if __name__ == "__main__":
    main()

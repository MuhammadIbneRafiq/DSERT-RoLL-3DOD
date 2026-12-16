"""Which sensor files are out of step with the labels in a drive? Checked from geometry, not timestamps.

check_label_sync.py measures the Livox offset from per-point timestamps. Radar files carry no time field, so for
radar (and Ouster, if its files are present) this script counts sensor points inside the labelled boxes, with each
sensor scan s paired with the boxes of label s + k, k in {-1, 0, +1}:
  k = 0   the pairing as released
  k = +1  scan s goes with label s + 1 (the fix for GitHub issue Chohoonhee/DSERT-RoLL-3DOD#2: label i with scan i-1)
The k with the most points inside boxes is where that sensor's scans line up with the labels. Livox is counted too,
as a reference, since check_label_sync.py already knows its answer from timestamps.

    python check_label_sync_geometry.py                                     # Kaggle defaults
    python check_label_sync_geometry.py --data_root $DATA_ROOT              # Snellius

Part 2 (finer, per sensor): each scan is moved in time by a fraction alpha of a frame, using the ego poses
(pose = Livox -> world), and the points inside the boxes of its own label are counted for alpha in [-1.5, 2.0].
The alpha with the most points is where that sensor's scans sit in time relative to the labels. Comparing it with
normal drives from the same afternoon removes biases common to all drives (moving traffic, Livox scan pattern).
"""
import argparse
import os
import pickle
import re

import numpy as np

DRIVE = re.compile(r"\d{4}(_\d{2}){5}$")
CLASSES = ["Vehicle", "Pedestrian", "Cyclist", "Bike"]
# the drive from the issue, then normal Heavy_Rain drives from the same afternoon
DEFAULT_DRIVES = ("2025_07_16_15_04_01,2025_07_16_15_40_24,2025_07_16_14_48_22,2025_07_16_15_07_27,"
                  "2025_07_16_15_41_00,2025_07_16_15_44_57")
ALPHAS = np.round(np.arange(-1.5, 2.01, 0.1), 2)


def find_data(data_root):
    roots, labels = [], {}
    for path, dirs, files in os.walk(data_root, followlinks=True):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for d in [d for d in dirs if DRIVE.match(d)]:
            dirs.remove(d)
            root = os.path.dirname(path)
            if root not in roots:
                roots.append(root)
            if os.path.exists(os.path.join(path, d, "label.pkl")):
                labels.setdefault(d, os.path.join(path, d, "label.pkl"))
    return roots, labels


def resolve(roots, rel):
    for r in roots:
        p = os.path.join(r, rel)
        if os.path.exists(p):
            return p
    return ""


def inverse_T(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = np.linalg.inv(R)
    out[:3, 3] = -out[:3, :3] @ t
    return out


def sensor_to_livox(calib, name):
    """calibration[A][B] is the A -> B transform; same chain as DSERTSingleSensorDataset.sensor_to_livox."""
    if name == "Livox":
        return np.eye(4)
    src, livox = calib.get(name, {}), calib.get("Livox", {})
    if "Livox" in src:
        return np.asarray(src["Livox"], np.float64)
    if name in livox:
        return inverse_T(np.asarray(livox[name], np.float64))
    common = [k for k in src if k in livox]
    via = "Thermal_L" if "Thermal_L" in common else common[0]
    return inverse_T(np.asarray(livox[via], np.float64)) @ np.asarray(src[via], np.float64)


def load_xyz(path):
    raw = np.load(path)
    if raw.size == 0:
        return np.zeros((0, 3))
    if raw.dtype.names:
        p = np.stack([raw["x"], raw["y"], raw["z"]], -1).reshape(-1, 3)
    else:
        p = raw.reshape(-1, raw.shape[-1])[:, :3]
    p = p.astype(np.float64)
    return p[np.isfinite(p).all(1) & (np.abs(p).sum(1) > 0)]


def boxes_of(info, max_dist=70.5):
    a = info.get("annos")
    if not a or len(a["name"]) == 0:
        return np.zeros((0, 7))
    b, names = np.asarray(a["gt_boxes_livox"], np.float64)[:, :7], np.asarray(a["name"])
    return b[np.isin(names, CLASSES) & (np.hypot(b[:, 0], b[:, 1]) < max_dist)]


def count_in_boxes(p, boxes, margin):
    if len(boxes) == 0 or len(p) == 0:
        return 0
    d = p[None, :, :3] - boxes[:, None, :3]
    c, s = np.cos(-boxes[:, 6:7]), np.sin(-boxes[:, 6:7])
    lx, ly = d[..., 0] * c - d[..., 1] * s, d[..., 0] * s + d[..., 1] * c
    inside = ((np.abs(lx) <= boxes[:, 3:4] / 2 + margin) & (np.abs(ly) <= boxes[:, 4:5] / 2 + margin)
              & (np.abs(d[..., 2]) <= boxes[:, 5:6] / 2 + margin))
    return int(inside.any(0).sum())


def rotvec_to_R(v):
    th = np.linalg.norm(v)
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def R_to_rotvec(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-12:
        return np.zeros(3)
    return th / (2 * np.sin(th)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def pose_at(poses, u):
    """Livox -> world at fractional frame index u (constant motion within a frame)."""
    i = int(np.clip(np.floor(u), 0, len(poses) - 2))
    f = u - i
    rel = inverse_T(poses[i]) @ poses[i + 1]
    step = np.eye(4)
    step[:3, :3] = rotvec_to_R(f * R_to_rotvec(rel[:3, :3]))
    step[:3, 3] = f * rel[:3, 3]
    return poses[i] @ step


def sweep(infos, roots, key, T, margin, stride):
    """Points in the boxes of the scan's own label, with the scan moved to time (frame s + alpha)."""
    poses = np.array([np.asarray(i["pose"], np.float64) for i in infos])
    n = len(infos)
    counts = np.zeros(len(ALPHAS))
    for s in range(2, n - 3, stride):
        p = resolve(roots, infos[s]["sensor"].get(key) or "")
        boxes = boxes_of(infos[s])
        if not p or len(boxes) == 0:
            continue
        pts = load_xyz(p) @ T[:3, :3].T + T[:3, 3]
        # only points that can reach a box within +-2 frames of motion (about 6 m at 30 m/s)
        reach = np.hypot(boxes[:, 3], boxes[:, 4]) / 2 + 7.0
        near = (np.hypot(pts[:, None, 0] - boxes[None, :, 0], pts[:, None, 1] - boxes[None, :, 1]) < reach).any(1)
        pts = pts[near]
        inv_s = inverse_T(poses[s])
        for j, a in enumerate(ALPHAS):
            M = inv_s @ pose_at(poses, s + a)          # scan frame at time s + alpha -> label s frame
            counts[j] += count_in_boxes(pts @ M[:3, :3].T + M[:3, 3], boxes, margin)
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    kaggle = "/kaggle/input/datasets/muhammadibnerafiq/all-dsert-roll"
    ap.add_argument("--data_root", default=kaggle if os.path.isdir(kaggle) else None)
    ap.add_argument("--drives", default=DEFAULT_DRIVES)
    ap.add_argument("--stride", type=int, default=1, help="check every n-th scan")
    ap.add_argument("--no_sweep", action="store_true", help="skip part 2")
    a = ap.parse_args()
    assert a.data_root, "--data_root is required"

    roots, labels = find_data(a.data_root)
    # sensor key in info['sensor'] -> (name in calibration, margin in m: radar points scatter around the surface)
    peak = {}
    sensors = {"livox_path": ("Livox", 0.0), "radar_path": ("Radar", 0.5), "ouster_path": (None, 0.0)}
    for drive in a.drives.split(","):
        z = pickle.load(open(labels[drive], "rb"))
        infos, calib = z["info"], z["meta"]["calibration"]
        n = len(infos)
        print("\n==== %s (%s, %d frames) ====" % (drive, z["meta"].get("weather"), n))
        print("label.pkl: sequence_name %s, sequence_len %s, sample_idx %s..%s, time_stamp first %d last %d"
              % (infos[0]["sequence_name"], z["meta"].get("sequence_len"), infos[0]["sample_idx"],
                 infos[-1]["sample_idx"], infos[0]["time_stamp"], infos[-1]["time_stamp"]))
        for key, (cname, margin) in sensors.items():
            if cname is None:
                cname = next((c for c in calib if key.split("_")[0] in str(c).lower()), None)
            first = resolve(roots, infos[0]["sensor"].get(key) or "")
            if not first or cname is None:
                print("%-12s not checked (files present: %s, calibration entry: %s)" % (key, bool(first), cname))
                continue
            T = sensor_to_livox(calib, cname)
            totals, frames = {-1: 0, 0: 0, 1: 0}, 0
            for s in range(1, n - 1, a.stride):        # every k has a label for these scans
                p = resolve(roots, infos[s]["sensor"][key])
                if not p:
                    continue
                pts = load_xyz(p) @ T[:3, :3].T + T[:3, 3]
                frames += 1
                for k in totals:
                    totals[k] += count_in_boxes(pts, boxes_of(infos[s + k]), margin)
            best = max(totals, key=totals.get)
            print("%-12s (%s, margin %.1f m, %d scans) points in boxes:  k=-1: %8d   k=0 (released): %8d   "
                  "k=+1 (label i with scan i-1): %8d   -> best k = %+d"
                  % (key, cname, margin, frames, totals[-1], totals[0], totals[1], best))
            if not a.no_sweep:
                c = sweep(infos, roots, key, T, margin, max(a.stride, 2))
                peak.setdefault(key, {})[drive] = float(ALPHAS[np.argmax(c)])
                speed = np.median(np.linalg.norm(np.diff([np.asarray(i["pose"])[:3, 3] for i in infos], axis=0), axis=1)
                                  / np.maximum(np.diff([i["time_stamp"] for i in infos]) / 1e9, 1e-3))
                print("   sweep: ego speed ~%.1f m/s; best alpha %+.1f frames; counts relative to max at alpha = "
                      % (speed, ALPHAS[np.argmax(c)])
                      + " ".join("%+.1f:%.2f" % (al, v / max(c.max(), 1)) for al, v in zip(ALPHAS, c) if abs(al * 10) % 5 == 0))
    if peak:
        print("\n==== part 2 summary: best alpha (frames; scan time minus label time) ====")
        for key, d in peak.items():
            print("%-12s " % key + "  ".join("%s:%+.1f" % (k, v) for k, v in d.items()))


if __name__ == "__main__":
    main()

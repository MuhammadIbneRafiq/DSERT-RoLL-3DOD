"""Count DSERT-RoLL labelled objects per class, per split (and per weather), for comparing with VoD.

Usage (from detection/):  python tools/scripts/count_labels.py [../data/dsert-roll]
Reads ImageSets/final/{train,val}.txt (one sequence per line) and processed_data/<Weather>/<drive>/label.pkl.
"all" counts every label; "<=70 m" counts labels within 70 m of the Livox (the evaluation range).
"""
import collections
import os
import pickle
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "../data/dsert-roll"
proc = os.path.join(root, "processed_data")
for split in ("train", "val"):
    path = os.path.join(root, "ImageSets", "final", split + ".txt")
    if os.path.exists(path):
        seqs = [l.strip().strip("/") for l in open(path) if l.strip()]
    else:  # no split file (e.g. the local sample): count every sequence found
        seqs = [w + "/" + s for w in os.listdir(proc) if not w.startswith(".")
                for s in os.listdir(os.path.join(proc, w)) if not s.startswith(".")]
    frames, total, near = 0, collections.Counter(), collections.Counter()
    weather = collections.defaultdict(collections.Counter)
    for seq in seqs:
        f = os.path.join(proc, seq, "label.pkl")
        if not os.path.exists(f):
            hits = [os.path.join(proc, w, seq, "label.pkl") for w in os.listdir(proc)]
            f = next((h for h in hits if os.path.exists(h)), None)
            if f is None:
                print("missing", seq)
                continue
        d = pickle.load(open(f, "rb"))
        w = d["meta"]["weather"]
        for info in d["info"]:
            frames += 1
            a = info["annos"]
            names = list(a["name"])
            dist = np.linalg.norm(np.asarray(a["gt_boxes_livox"])[:, :2], axis=1) if len(names) else []
            for n, r in zip(names, dist):
                total[n] += 1
                weather[w][n] += 1
                near[n] += r <= 70
    print("\n== %s: %d sequences, %d frames" % (split, len(seqs), frames))
    for n, c in total.most_common():
        print("  %-14s all %7d   <=70 m %7d   (%.1f%% of all labels)" % (n, c, near[n], 100 * c / sum(total.values())))
    for w, c in sorted(weather.items()):
        print("  %-11s" % w, dict(c.most_common()))

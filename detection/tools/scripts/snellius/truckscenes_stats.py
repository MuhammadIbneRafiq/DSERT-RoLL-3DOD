"""TruckScenes split statistics: scenes and frames per weather, labelled objects per class, for train and val.
Usage: python truckscenes_stats.py /scratch-shared/mrafiq/truckscenes/man-truckscenes [v1.2-trainval]"""
import json
import os
import sys
from collections import Counter

from truckscenes.utils.splits import create_splits_scenes

root, version = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "v1.2-trainval")
SPLITS = ("mini_train", "mini_val") if "mini" in version else ("train", "val")
load = lambda name: json.load(open(os.path.join(root, version, name + ".json")))
scenes, samples, anns = load("scene"), load("sample"), load("sample_annotation")
instances = {i["token"]: i for i in load("instance")}
categories = {c["token"]: c["name"] for c in load("category")}

split_of = {name: split for split, names in create_splits_scenes().items() if split in SPLITS
            for name in names}
scene_split = {s["token"]: split_of.get(s["name"]) for s in scenes}
weather = {s["token"]: next((t.split(".", 1)[1] for t in s["description"].split(";") if t.startswith("weather.")), "?")
           for s in scenes}
sample_scene = {s["token"]: s["scene_token"] for s in samples}

for split in SPLITS:
    sc = [s["token"] for s in scenes if scene_split[s["token"]] == split]
    fr = [s for s in samples if scene_split[s["scene_token"]] == split]
    print("\n== %s: %d scenes, %d frames" % (split, len(sc), len(fr)))
    sw, fw = Counter(weather[t] for t in sc), Counter(weather[s["scene_token"]] for s in fr)
    for w in sorted(sw):
        print("  weather %-12s %4d scenes %6d frames" % (w, sw[w], fw[w]))
    objs = Counter(categories[instances[a["instance_token"]]["category_token"]] for a in anns
                   if scene_split[sample_scene[a["sample_token"]]] == split)
    print("  labelled boxes per category (all, before the devkit's range / point filters):")
    for c, n in objs.most_common():
        print("    %-40s %7d" % (c, n))

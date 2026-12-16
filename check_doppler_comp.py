"""Look at one frame before and after compensation: python check_doppler_comp.py OUT_ROOT Weather/drive frame"""
import sys, pickle, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Polygon
out, drive, k = sys.argv[1], sys.argv[2], int(sys.argv[3])
a = np.load("%s/processed_data/%s/RADAR_Tilted/%04d.npy" % (out, drive, k))
info = pickle.load(open("%s/processed_data/%s/label.pkl" % (out, drive), "rb"))["info"][k]
print("fields:", a.dtype.names)
fig, ax = plt.subplots(1, 2, figsize=(16, 7), sharex=True, sharey=True)
for axis, field in zip(ax, ["doppler", "doppler_comp"]):
    sc = axis.scatter(a["x"], a["y"], c=a[field], cmap="coolwarm", vmin=-20, vmax=20, s=6)   # radar frame: x right, y forward
    axis.set(title="%s  (%s frame %d)" % (field, drive, k), xlabel="x right (m)", ylabel="y forward (m)", aspect="equal")
    plt.colorbar(sc, ax=axis, label="m/s")
    for name, b in zip(info["annos"]["name"], np.asarray(info["annos"]["gt_boxes_livox"], float)):
        # boxes are in Livox coordinates (x forward, y left); radar x right ~ -Livox y, radar y forward ~ Livox x
        c, s = np.cos(b[6]), np.sin(b[6])
        corners = np.array([[ b[3], b[4]], [ b[3], -b[4]], [-b[3], -b[4]], [-b[3], b[4]]]) / 2 @ np.array([[c, s], [-s, c]]) + b[:2]
        axis.add_patch(Polygon(np.c_[-corners[:, 1], corners[:, 0]], fill=False, ec="k"))
        axis.text(-b[1], b[0] + 3, name, fontsize=8)
plt.tight_layout(); plt.savefig("check_doppler_comp.png", dpi=90); print("saved check_doppler_comp.png")

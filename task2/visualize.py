# Usage: python visualize.py in.txt out.txt hull.png
import sys

import matplotlib.pyplot as plt
import numpy as np

pts = np.loadtxt(sys.argv[1], skiprows=1)
hull = np.loadtxt(sys.argv[2], skiprows=1)
ring = np.vstack([hull, hull[:1]])

plt.figure(figsize=(6, 6))
plt.scatter(pts[:, 0], pts[:, 1], s=4, c="tab:gray")
plt.plot(ring[:, 0], ring[:, 1], "-o", c="tab:red", ms=4)
plt.annotate("start", hull[0], textcoords="offset points", xytext=(5, 5))
plt.title(f"N = {len(pts)}, hull vertices = {len(hull)}")
plt.gca().set_aspect("equal")
plt.savefig(sys.argv[3], dpi=120, bbox_inches="tight")

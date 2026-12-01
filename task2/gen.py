# Usage: python gen.py N > in.txt  (N uniform random points in the unit square)
import sys

import numpy as np

n = int(sys.argv[1])
pts = np.random.default_rng(42).random((n, 2))
np.savetxt(sys.stdout, pts, fmt="%.9f", header=str(n), comments="")

"""D33: in-serve CPU MoE call time vs distinct experts (capture headers: call_ns, kernel_ns) for verify calls."""
import sys
import numpy as np
from parse import load_calls

for run, R in ((a.split(":")[0], int(a.split(":")[1])) for a in sys.argv[1:]):
    hdr, ids = load_calls(f"hw/{run}/cap")
    m = (hdr[:, 2] == R) & (hdr[:, 1] < 48)
    D = np.array([len(np.unique(ids[i])) for i in np.nonzero(m)[0]])
    for col, name in ((3, "call"), (4, "kernel")):
        t = hdr[m, col] / 1e3
        ok = t < np.percentile(t, 99)
        b, a = np.polyfit(D[ok], t[ok], 1)
        med = {d: np.median(t[D == d]) for d in (20, 30, 40, 50, 60, 70) if (D == d).sum() > 20}
        print(f"{run} R={R} {name}: {a:.1f} + {b:.2f}*D us (n={ok.sum()}), median at D: "
              + " ".join(f"{d}:{v:.0f}" for d, v in med.items()))

"""Estimate the wall-clock time of the FULL experiments on THIS machine before launching them (~ +-30%).
Measures one run (1 seed, 1 rep) of every main configuration, then multiplies by the planned seeds/reps.
  python bench/estimate_runtime.py [--seeds 20 --reps 5] [--proxy]    (--proxy: use random data of the real shapes if a dataset file is missing)"""
import argparse, json, os, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import run_experiments as R
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=20); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--proxy", action="store_true")
a = ap.parse_args(); SHAPES = {"covtype": (50000, 54), "mnist": (5000, 784), "satimage": (6430, 36), "letter": (20000, 16), "pendigits": (10992, 16)}
tmp = tempfile.mkdtemp()
def path(ds):
    p = os.path.join(R.DATA, ds + ".csv")
    if os.path.exists(p): return p
    if a.proxy and ds in SHAPES:
        p = os.path.join(tmp, ds + ".csv"); n, d = SHAPES[ds]; np.savetxt(p, np.random.default_rng(0).normal(size=(n, d)), delimiter=",", fmt="%.5g"); return p
    return None
def one(ds, k, init, lf=2.0, r=5):
    df = R.call(ds, init, k, 1, 1, lf, r, path=path(ds), extra=("--no-warmup",)); return float(df.t_total_ms.iloc[0]) / 1000, float(df.t_seed_ms.iloc[0]) / 1000
S, Rp, tot = a.seeds, a.reps, {}
def per(ds, k):  # seconds of one (seed,rep) per init at the default k-means|| setting
    return {i: one(ds, k, i) for i in ["random", "kpp", "kpar"]}
main = 0; ablate = 0; tune = 0; log = []
for ds in R.SPLIT["heldout"]:
    if not path(ds): log.append(f"skip {ds} (missing)"); continue
    for k in R.KS:
        t = per(ds, k); main += sum(v[0] for v in t.values()) * S * (Rp + 1)
        log.append(f"{ds:16s} k={k:3d}  random {t['random'][0]:6.2f}s  kpp {t['kpp'][0]:6.2f}s  kpar {t['kpar'][0]:6.2f}s (one run)")
    k = R.KS[-1]; t = per(ds, k); sk = t["kpar"][1]; lloyd = t["kpar"][0] - sk
    ablate += (sum(sk * (r * 2 / 10) + lloyd for r in R.ROUND_GRID) + sum(sk * (lf * 5 / 10) + lloyd for lf in R.LF_GRID) + 2 * t["kpar"][0]
               + 4 * sum(v[0] for v in t.values())) * S * (Rp + 1)
for ds in R.SPLIT["train"]:
    if not path(ds): log.append(f"skip {ds} (missing)"); continue
    for k in R.KS:
        t = one(ds, k, "kpar"); sk = one(ds, k, "kpar")[1]; lloyd = t[0] - t[1]
        tune += sum(t[1] * (lf * r / 10) + lloyd for lf in R.LF_GRID for r in R.ROUND_GRID) * S * (Rp + 1)
base = main * 0.9   # baseline mode: ~ 6 timed runs per (seed, rep) with fewer seeds (10) -> roughly 0.9x main
print("\n".join(log)); h = lambda s: f"{s/3600:5.1f} h"
print(f"\nEstimated on this machine with seeds={S}, reps={Rp} (+1 warm-up):\n  tune     {h(tune)}\n  main     {h(main)}\n  ablation {h(ablate)}\n  baseline {h(base)}  (OpenCV, 10 seeds)\n  scaling + scaling_k  ~ 0.3 h\n  TOTAL    {h(tune + main + ablate + base + 1100)}")
print("\nIf too long: lower --seeds/--reps (never below reps=5), drop k=50 from KS in bench/run_experiments.py, or subsample large datasets in data/prepare_data.py.")

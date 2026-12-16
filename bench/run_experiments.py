"""Experiment driver. Every number in the paper comes from this script's CSV output.
  python bench/run_experiments.py tune        # k-means|| (lf, rounds) grid on TRAIN datasets only -> results/tuned.json
  python bench/run_experiments.py main        # random vs kpp vs kpar(tuned) on HELDOUT datasets
  python bench/run_experiments.py ablation    # one-factor-at-a-time sweeps of k-means|| on HELDOUT datasets
  python bench/run_experiments.py scaling     # synthetic n sweep for log-log scaling
  python bench/run_experiments.py scaling_k   # synthetic k sweep (seeding cost vs k)
  python bench/run_experiments.py baseline    # OpenCV cv::kmeans library baseline (needs `make baseline`)
RESUMABLE: every finished (dataset, k, init, ...) call is cached in results/chunks/, so after a Colab disconnect just re-run the same command.
Add --quick for a fast smoke test (writes to results_quick/, never use it for the paper)."""
import argparse, hashlib, json, os, subprocess, sys
from io import StringIO
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "bin", "kmeans"); DATA = os.path.join(ROOT, "data")
SPLIT = json.load(open(os.path.join(DATA, "split.json")))
KS = [10, 25, 50]                       # edit to taste; k=100 is slow on high-d data
LF_GRID, ROUND_GRID = [0.5, 1, 2, 4], [1, 2, 3, 5, 8]

CHUNK = None

def available(names):
    ok = [n for n in names if os.path.exists(os.path.join(DATA, f"{n}.csv"))]
    if len(ok) < len(names): print(f"WARNING: missing datasets skipped: {sorted(set(names) - set(ok))} (run data/prepare_data.py)", flush=True)
    return ok

def call(name, init, k, seeds, reps, lf=2.0, rounds=5, path=None, extra=(), recluster="wkpp"):
    cmd = [BIN, "--data", path or os.path.join(DATA, f"{name}.csv"), "--name", name, "--init", init, "--k", str(k),
           "--seeds", str(seeds), "--reps", str(reps), "--lf", str(lf), "--rounds", str(rounds), "--recluster", recluster, "--header", *extra]
    return run_cached(cmd)

def run_cached(cmd):
    dpath = cmd[cmd.index("--data") + 1]
    key = hashlib.sha1((" ".join(cmd) + str(os.path.getsize(dpath))).encode()).hexdigest()[:16]
    f = os.path.join(CHUNK, key + ".csv") if CHUNK else None
    if f and os.path.exists(f): return pd.read_csv(f)
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode: sys.exit(f"FAILED: {' '.join(cmd)}\n{out.stderr}")
    df = pd.read_csv(StringIO(out.stdout))
    if f: os.makedirs(CHUNK, exist_ok=True); df.to_csv(f, index=False)
    return df

def save(frames, outdir, fname):
    os.makedirs(outdir, exist_ok=True); df = pd.concat(frames, ignore_index=True)
    df.to_csv(os.path.join(outdir, fname), index=False); print(f"wrote {len(df)} rows -> {outdir}/{fname}")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["tune", "main", "ablation", "scaling", "scaling_k", "baseline"])
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--seeds", type=int); ap.add_argument("--reps", type=int)
    a = ap.parse_args()
    global CHUNK
    out = os.path.join(ROOT, "results_quick" if a.quick else "results"); CHUNK = os.path.join(out, "chunks")
    seeds = a.seeds or (3 if a.quick else {"main": 20, "tune": 10, "ablation": 10}.get(a.mode, 10)); reps = a.reps or (2 if a.quick else 5)  # reps >= 5 (requirement 4)
    ks = [10] if a.quick else KS
    tuned = {"lf": 2.0, "rounds": 5}
    if a.mode != "tune" and os.path.exists(os.path.join(out, "tuned.json")):
        tuned = json.load(open(os.path.join(out, "tuned.json")))
    elif a.mode in ("main", "ablation"):
        print("WARNING: no tuned.json found, using defaults lf=2 rounds=5 -- run `tune` first for the paper")
    frames = []
    if a.mode == "tune":
        grid_l, grid_r = ([1, 2], [2, 5]) if a.quick else (LF_GRID, ROUND_GRID)
        for ds in available(SPLIT["train"]):
            for k in ks:
                for lf in grid_l:
                    for r in grid_r:
                        print(f"tune {ds} k={k} lf={lf} rounds={r}", flush=True)
                        frames.append(call(ds, "kpar", k, seeds, reps, lf, r))
        save(frames, out, "tune_raw.csv")
    elif a.mode == "main":
        for ds in available(SPLIT["heldout"]):
            for k in ks:
                for init in ["random", "kpp", "kpar"]:
                    print(f"main {ds} k={k} {init}", flush=True)
                    frames.append(call(ds, init, k, seeds, reps, tuned["lf"], tuned["rounds"]))
        save(frames, out, "main_raw.csv")
    elif a.mode == "ablation":
        k = ks[-1]
        for ds in available(SPLIT["heldout"]):
            for r in ([1, 3] if a.quick else ROUND_GRID):
                print(f"ablation rounds {ds} r={r}", flush=True)
                d = call(ds, "kpar", k, seeds, reps, tuned["lf"], r); d["factor"] = "rounds"; frames.append(d)
            for lf in ([1, 2] if a.quick else LF_GRID):
                print(f"ablation lf {ds} lf={lf}", flush=True)
                d = call(ds, "kpar", k, seeds, reps, lf, tuned["rounds"]); d["factor"] = "lf"; frames.append(d)
            for tol in ([1e-2, 1e-4] if a.quick else [1e-2, 1e-3, 1e-4, 1e-6]):   # does the seeding advantage depend on the stopping rule?
                for init in ["random", "kpp", "kpar"]:
                    print(f"ablation tol {ds} {init} tol={tol}", flush=True)
                    d = call(ds, init, k, seeds, reps, tuned["lf"], tuned["rounds"], extra=("--tol", str(tol))); d["factor"] = f"tol_{init}"; d["level"] = tol; frames.append(d)
            print(f"ablation recluster {ds}", flush=True)
            d = call(ds, "kpar", k, seeds, reps, tuned["lf"], tuned["rounds"], recluster="wrand"); d["factor"] = "recluster_wrand"; frames.append(d)
            d = call(ds, "kpar", k, seeds, reps, tuned["lf"], tuned["rounds"], recluster="wkpp"); d["factor"] = "recluster_wkpp"; frames.append(d)
        save(frames, out, "ablation_raw.csv")
    elif a.mode == "scaling":
        sys.path.insert(0, DATA); from prepare_data import gauss_mixture, standardise
        sizes = [2000, 5000] if a.quick else [10000, 30000, 100000, 300000]
        sd = a.seeds or 3
        for n in sizes:
            path = os.path.join(DATA, f"scale_{n}.csv")
            np.savetxt(path, standardise(gauss_mixture(n, 16, 30, 2.0, seed=303)), delimiter=",", fmt="%.6g")
            for init in ["random", "kpp", "kpar"]:
                print(f"scaling n={n} {init}", flush=True)
                frames.append(call(f"scale_{n}", init, 50 if not a.quick else 10, sd, reps, tuned["lf"], tuned["rounds"], path=path))
            os.remove(path)
        save(frames, out, "scaling_raw.csv")
    elif a.mode == "scaling_k":
        sys.path.insert(0, DATA); from prepare_data import gauss_mixture, standardise
        n = 3000 if a.quick else 50000; kgrid = [5, 10] if a.quick else [10, 20, 40, 80, 160]
        path = os.path.join(DATA, "scale_k.csv"); np.savetxt(path, standardise(gauss_mixture(n, 16, 30, 2.0, seed=404)), delimiter=",", fmt="%.6g")
        for k in kgrid:
            for init in ["random", "kpp", "kpar"]:
                print(f"scaling_k k={k} {init}", flush=True)
                d = call("scale_k", init, k, a.seeds or 3, reps, tuned["lf"], tuned["rounds"], path=path); frames.append(d)
        os.remove(path); save(frames, out, "scaling_k_raw.csv")
    elif a.mode == "baseline":
        cvbin = os.path.join(ROOT, "bin", "cv_baseline")
        if not os.path.exists(cvbin): sys.exit("bin/cv_baseline missing: sudo apt-get install -y libopencv-dev pkg-config && make baseline")
        for ds in available(SPLIT["heldout"]):
            for k in ks:
                print(f"baseline {ds} k={k}", flush=True)
                frames.append(run_cached([cvbin, "--data", os.path.join(DATA, f"{ds}.csv"), "--name", ds, "--k", str(k), "--seeds", str(a.seeds or (2 if a.quick else 10)),
                                          "--reps", str(reps), "--header"]))
        save(frames, out, "baseline_raw.csv")

if __name__ == "__main__":
    main()

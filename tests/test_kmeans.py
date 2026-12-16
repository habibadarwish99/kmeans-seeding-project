"""Correctness tests -- run BEFORE timing anything (requirement 5). Usage: make test"""
import itertools, subprocess, sys, tempfile, os
import numpy as np, pandas as pd
from io import StringIO

BIN = os.path.join(os.path.dirname(__file__), "..", "bin", "kmeans")

def run(X, init, k, seeds=1, extra=()):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        np.savetxt(f, X, delimiter=",", fmt="%.12g"); path = f.name
    try:
        out = subprocess.run([BIN, "--data", path, "--init", init, "--k", str(k), "--seeds", str(seeds),
                              "--reps", "1", "--header", *extra], capture_output=True, text=True, check=True).stdout
    finally:
        os.unlink(path)
    return pd.read_csv(StringIO(out))

def brute_force_opt(X, k):
    n = len(X); best = np.inf
    for lab in itertools.product(range(k), repeat=n):
        lab = np.array(lab); c = 0.0
        for j in range(k):
            P = X[lab == j]
            if len(P): c += ((P - P.mean(0)) ** 2).sum()
        best = min(best, c)
    return best

def blobs(n, d, k, sep, seed):
    r = np.random.default_rng(seed)
    C = r.normal(0, sep, (k, d)); lab = r.integers(0, k, n)
    return C[lab] + r.normal(0, 1, (n, d))

fails = 0
def check(name, ok, info=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f"  [{info}]" if info else ""))
    fails += 0 if ok else 1

# 1. Brute force on tiny instances: best-of-many-seeds Lloyd must reach the global optimum.
for k, n in [(2, 10), (3, 9)]:
    X = np.random.default_rng(k).normal(0, 1, (n, 2)) + np.repeat(np.arange(k)[:, None] * 6.0, n // k + 1, 0)[:n]
    opt = brute_force_opt(X, k)
    for init in ["random", "kpp", "kpar"]:
        got = run(X, init, k, seeds=60, extra=("--tol", "1e-12"))["final_cost"].min()
        check(f"brute force n={n} k={k} init={init}", abs(got - opt) <= 1e-8 * max(1, opt), f"opt={opt:.6f} got={got:.6f}")

# 2. Compare with scikit-learn on well-separated blobs (reference implementation).
from sklearn.cluster import KMeans
X = blobs(3000, 6, 5, 12.0, 1)
ref = KMeans(5, n_init=20, tol=1e-10, random_state=0).fit(X).inertia_
for init in ["random", "kpp", "kpar"]:
    got = run(X, init, 5, seeds=20, extra=("--tol", "1e-10"))["final_cost"].min()
    check(f"vs sklearn init={init}", abs(got - ref) / ref < 1e-6, f"sklearn={ref:.4f} ours={got:.4f}")

# 3. Invariants: Lloyd never increases cost; kpp/kpar seeds beat random seeds on average.
X = blobs(4000, 8, 20, 6.0, 2)
res = {i: run(X, i, 20, seeds=40) for i in ["random", "kpp", "kpar"]}
for i, df in res.items():
    check(f"final_cost <= seed_cost init={i}", (df.final_cost <= df.seed_cost * (1 + 1e-12)).all())
check("mean seed cost: kpp < random", res["kpp"].seed_cost.mean() < res["random"].seed_cost.mean())
check("mean seed cost: kpar < random", res["kpar"].seed_cost.mean() < res["random"].seed_cost.mean())

# 4. NOT a proof of the O(log k) guarantee. The theorem is E[cost] <= 8(ln k + 2)*OPT, but OPT is unknown.
#    Replacing OPT by the best cost ever found (>= OPT) makes the bound LOOSER, so this only checks that
#    k-means++ seeds are not absurdly bad. It is reported as a sanity check, not as evidence for the theorem.
best = min(df.final_cost.min() for df in res.values())
bound = 8 * (np.log(20) + 2) * best
check("[sanity only] k-means++ seed cost far below loose O(log k) bound", res["kpp"].seed_cost.mean() <= bound,
      f"mean={res['kpp'].seed_cost.mean():.1f} bound={bound:.1f}")

# 5. Determinism: same seed -> identical cost and iterations.
a = run(X, "kpar", 20, seeds=3); b = run(X, "kpar", 20, seeds=3)
check("determinism", np.allclose(a.final_cost, b.final_cost, rtol=1e-12) and (a.iters == b.iters).all())

# 6. Edge cases: k=1, duplicated points (zero distances), k = n.
Xd = np.ones((50, 3)); check("duplicate points k=5 runs", len(run(Xd, "kpp", 5)) == 1 and len(run(Xd, "kpar", 5)) == 1)
check("k=1 cost = total variance", abs(run(X, "kpp", 1)["final_cost"][0] - ((X - X.mean(0)) ** 2).sum()) < 1e-6 * ((X - X.mean(0)) ** 2).sum())
Xs = np.random.default_rng(5).normal(0, 1, (12, 2))
check("k=n gives cost 0", all(run(Xs, i, 12)["final_cost"][0] < 1e-12 for i in ["random", "kpp", "kpar"]))


# 7. Ablation variant (weight-only recluster) is a valid seeder: runs, cost is finite, Lloyd still never increases cost.
df = run(X, "kpar", 20, seeds=10, extra=("--recluster", "wrand"))
check("kpar --recluster wrand valid", np.isfinite(df.final_cost).all() and (df.final_cost <= df.seed_cost * (1 + 1e-12)).all())

# 8. Operation counts are exact for k-means++ (n*k) and Lloyd (n*k per iteration).
d = run(X, "kpp", 20, seeds=3)
check("dist_seed(kpp) == n*k", (d.dist_seed == len(X) * 20).all()); check("dist_lloyd == iters*n*k", (d.dist_lloyd == d.iters * len(X) * 20).all())

# 9. Library baseline parity (only if bin/cv_baseline was built): same start -> same fixed point as OpenCV cv::kmeans.
CV = os.path.join(os.path.dirname(__file__), "..", "bin", "cv_baseline")
if os.path.exists(CV):
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        np.savetxt(f, blobs(3000, 6, 5, 12.0, 7), delimiter=",", fmt="%.12g"); cp = f.name
    o = pd.read_csv(StringIO(subprocess.run([CV, "--data", cp, "--k", "5", "--seeds", "3", "--reps", "1", "--header"], capture_output=True, text=True, check=True).stdout)); os.unlink(cp)
    e = o[o.kind == "engine"]
    check("library baseline: engine cost equals ours (rel diff < 1e-4)", ((e.cost_cv - e.cost_ours).abs() / e.cost_ours < 1e-4).all(), f"max rel diff {((e.cost_cv - e.cost_ours).abs() / e.cost_ours).max():.2e}")
else:
    print("SKIP library baseline parity (build with `make baseline`)")

print("\nALL TESTS PASSED" if fails == 0 else f"\n{fails} TEST(S) FAILED"); sys.exit(1 if fails else 0)

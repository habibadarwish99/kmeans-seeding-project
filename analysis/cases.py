"""Pick concrete benchmark cases for the instance analysis (requirement 10) and print ALL numbers needed to explain them.
Usage: python analysis/cases.py [results_dir]  ->  results/tables/cases.md
The script selects cases mechanically (best, worst, trade-off) so the choice is not cherry-picked; the EXPLANATIONS are yours to write."""
import json, os, sys
import numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "results"; T = os.path.join(R, "tables")
L = pd.read_csv(os.path.join(T, "main_instances_long.csv")); W = pd.read_csv(os.path.join(T, "main_wide.csv"))
info_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "dataset_info.json"); INFO = json.load(open(info_p)) if os.path.exists(info_p) else {}
W["cost_kpp/rand"] = W.final_cost_kpp / W.final_cost_random; W["cost_kpar/kpp"] = W.final_cost_kpar / W.final_cost_kpp
W["time_kpp/rand"] = W.t_total_kpp / W.t_total_random; W["time_kpar/kpp"] = W.t_total_kpar / W.t_total_kpp
W["iters_kpp/rand"] = W.iters_kpp / W.iters_random
picks = [("Case A: where k-means++ helps most (lowest cost ratio vs Random)", W.loc[W["cost_kpp/rand"].idxmin()]),
         ("Case B: where k-means++ helps least or hurts (highest cost ratio vs Random)", W.loc[W["cost_kpp/rand"].idxmax()]),
         ("Case C: where seeding pays for itself in TOTAL time (lowest time ratio kpp/Random)", W.loc[W["time_kpp/rand"].idxmin()]),
         ("Case D: where seeding does NOT pay for itself in total time (highest time ratio kpp/Random)", W.loc[W["time_kpp/rand"].idxmax()]),
         ("Case E: largest k-means|| slowdown vs k-means++ (single core)", W.loc[W["time_kpar/kpp"].idxmax()])]
out = ["# Concrete cases (auto-selected; write the explanation yourselves)\n"]
seen = set()
for title, r in picks:
    key = (r.dataset, int(r.k))
    out.append(f"## {title}\n\nInstance: **{r.dataset}**, k = {int(r.k)}" + (f"  (n={INFO[r.dataset]['n']}, d={INFO[r.dataset]['d']})" if r.dataset in INFO else "") + ("  [already shown in an earlier case]" if key in seen else "") + "\n")
    seen.add(key)
    sub = L[(L.dataset == r.dataset) & (L.k == r.k)].set_index("init").loc[["random", "kpp", "kpar"]]
    cols = ["final_cost", "seed_cost", "iters", "t_seed", "t_total", "t_iqr", "dist_seed", "dist_total", "maxrss_mb"]
    out.append(sub[[c for c in cols if c in sub]].to_markdown(floatfmt=".4g") + "\n")
    out.append(f"- cost ratio kpp/random = {r['cost_kpp/rand']:.4f}; kpar/kpp = {r['cost_kpar/kpp']:.4f}\n- iterations ratio kpp/random = {r['iters_kpp/rand']:.3f}\n- total-time ratio kpp/random = {r['time_kpp/rand']:.3f}; kpar/kpp = {r['time_kpar/kpp']:.3f}\n")
    if r.dataset in INFO: out.append(f"- fraction of variance explained by kpp solution = {1 - r.final_cost_kpp / INFO[r.dataset]['total_ss']:.4f}\n")
    out.append("**Why? (write 3-5 sentences, using only the numbers above: operations, iterations, cluster separation, seeds' variance.)** TODO\n")
open(os.path.join(T, "cases.md"), "w").write("\n".join(out)); print("\n".join(out))

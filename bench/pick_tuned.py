"""Choose k-means|| (lf, rounds) from TRAIN runs only. Rule (fixed before looking at held-out data):
among configs whose mean normalised final cost is within 1% of the best, take the one with the lowest mean total time."""
import json, os, sys
import pandas as pd
d = sys.argv[1] if len(sys.argv) > 1 else "results"
df = pd.read_csv(os.path.join(d, "tune_raw.csv"))
df["inst"] = df.dataset + "_k" + df.k.astype(str)
df["cost_norm"] = df.final_cost / df.groupby("inst").final_cost.transform("min")
df["time_norm"] = df.t_total_ms / df.groupby("inst").t_total_ms.transform("min")
g = df.groupby(["lf", "rounds"])[["cost_norm", "time_norm"]].mean().reset_index()
ok = g[g.cost_norm <= g.cost_norm.min() * 1.01].sort_values("time_norm")
best = ok.iloc[0]; print(g.to_string(index=False)); print("\nchosen:", dict(lf=best.lf, rounds=int(best.rounds)))
json.dump({"lf": float(best.lf), "rounds": int(best.rounds)}, open(os.path.join(d, "tuned.json"), "w"))

"""Reproduce-a-published-number check (course tip: 'reproduce one published number first').
Prints the mean final-cost ratio Random/k-means++ on our Norm25-style data (k=25) from results/main_raw.csv.
YOU must now open Arthur & Vassilvitskii (SODA 2007), Section 5 / Table, find THEIR reported average-cost improvement for Norm-25 at k=25,
and write both numbers + an explanation of any gap (data generator details, Lloyd stopping rule, number of runs) in the paper. We do not quote it from memory."""
import os, sys
import pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "results"
m = pd.read_csv(os.path.join(R, "main_raw.csv")); s = m[(m.dataset == "norm25") & (m.k == 25)]
if s.empty: sys.exit("norm25 / k=25 not in main_raw.csv (is 25 in KS and norm25 in the held-out split?)")
a = s.groupby("init").final_cost.agg(["mean", "median", "min"]); print(a)
print(f"\nmean cost Random / k-means++ = {a.loc['random','mean'] / a.loc['kpp','mean']:.3f}  (our run, {s[s.init=='kpp'].shape[0]} seeds)")
print(f"mean cost Random / k-means|| = {a.loc['random','mean'] / a.loc['kpar','mean']:.3f}")
print("Compare with the value in the original paper and discuss any difference.")

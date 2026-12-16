# 10-minute talk outline (every member presents; ~1 min per slide; practise to 9:30)
Fill every number from results/tables/*.csv or paper/results_macros.tex -- never from memory. 8-9 slides + backup slides for Q&A.

1. (Member A, 0:45) Question: "Does k-means++ / k-means|| pay for its extra cost over random seeding?" One picture of Lloyd getting stuck from a bad start.
2. (A, 0:45) Algorithms and theory: random O(kd); k-means++ O(nkd), O(log k)-competitive; k-means|| ~ r*lambda times more distance evaluations on one core.
3. (B, 1:00) Method: datasets (train vs held-out), measures (cost, iterations, time, operation counts), 5 reps + warm-up, median/IQR, 20 seeds, Wilcoxon, tuning on train only.
4. (B, 0:45) Correctness + fairness: brute-force/sklearn tests; OpenCV baseline from identical starts, same fixed point.
5. (C, 1:15) Main result: main table + performance profile (cost). One headline number (\KppCostReductionPct %, p-value).
6. (C, 1:00) Time trade-off: iterations saved vs seeding cost; ops_vs_time figure; when kpp pays for itself.
7. (D, 1:00) Scaling vs theory: log-log slopes (n and k), explain gaps.
8. (D, 1:00) Ablations + concrete cases (A: best, B: worst, E: k-means|| slowdown).
9. (E, 1:00) Library baseline result, limitations (single core, plain Lloyd, float32), what we learned.
Backup: tuning grid, recluster ablation, tol ablation, per-dataset boxplots, published-number reproduction.

## Likely Q&A (each member must be able to answer for their own part)
- Why squared distances / no sqrt?  - Why median and IQR?  - Why Wilcoxon over instances, not seeds?  - How were lambda and rounds chosen, and on which data?
- Why is k-means|| slower here though it is "scalable"?  - What does OpenCV do differently (float32, greedy k-means++, random centres in bounding box)?
- What would change on multicore / with Elkan or Hamerly acceleration?  - Explain empty-cluster handling and the stopping rule line by line.

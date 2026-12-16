# Changes in v3 (review fixes)

Every change below was made after reviewing v2. The v2 numbers were never produced (no `results/` existed), so no published result changes.

## 1. k-means|| recluster: first centre must be weight-proportional (src/kmeans.cpp, kmeanspp_core)
**Problem.** The weighted k-means++ used in the k-means|| recluster step drew its first centre uniformly over candidates, ignoring the candidate weights (number of points each candidate represents). Bahmani et al. (2012) and standard weighted k-means++ draw it proportional to the weights.
**Effect.** Biased the reduced starting set toward light candidates, which can worsen k-means|| seeds and would have made the k-means|| results (and the "k-means|| is slower/worse" claim) partly an implementation artefact.
**Fix.** When weights are given, the first centre is sampled with probability proportional to w[i]. Plain k-means++ (no weights) is unchanged.

## 2. Lloyd stopping rule returned centres inconsistent with the cost (src/kmeans.cpp, lloyd)
**Problem.** Centres were updated before the convergence test, so on the stopping pass the returned centres were not the ones that produced the reported cost.
**Fix.** The convergence test runs before the centre update. The centres returned are exactly those that produced `cost`. The reported final cost is still recomputed with `cost_of` as before, so the tables are not affected by this detail, but the algorithm is now described correctly.

## 3. "O(log k)" test was misleading (tests/test_kmeans.py)
**Problem.** The Arthur–Vassilvitskii bound is E[cost] <= 8(ln k + 2)·OPT, but OPT is unknown. The test substituted the best cost found (which is >= OPT), making the bound looser, so it could never fail meaningfully. It looked like a theorem check and was not one.
**Fix.** Renamed and documented as a loose sanity check. It does not support the theorem.

## 4. Paper text (paper/main.tex)
The k-means|| description now states that the weighted recluster draws its first centre with probability proportional to the weights.

## Still open (not fixed here, need your team)
- norm25 generator parameters must be checked against Arthur & Vassilvitskii (2007).
- Every reference in paper/refs.bib must be opened and verified to exist.
- Results sections and all remaining TODOs need the real experiment runs.
- OpenCV baseline test was skipped (needs `make baseline`).

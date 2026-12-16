# Is k-means++ worth its cost? An experimental study of k-means seeding (Topic #21)

**Research question.** On real and synthetic datasets, does k-means++ (or k-means||) seeding pay for its extra cost over random
seeding, measured by final clustering cost, Lloyd iterations, and total wall-clock time?

## Run everything (one command)
```bash
pip install -r requirements.txt
./run_all.sh            # full run (hours; see timing notes)   |   QUICK=1 ./run_all.sh   # smoke test, NOT for the paper
```
Steps: `make` (builds `bin/kmeans` with `g++ -O3 -march=native`) -> `make test` (correctness) -> `data/prepare_data.py` ->
`bench/run_experiments.py {tune,main,ablation,scaling}` -> `analysis/analyze.py`. Outputs: `results/*.csv`, `results/tables/`, `results/figures/`.

## Layout
| path | what |
|---|---|
| `src/kmeans.cpp` | random / k-means++ / k-means|| seeding + Lloyd + timing (warm-up, repeated runs, median + IQR) |
| `tests/test_kmeans.py` | brute-force optimum on tiny inputs, comparison with scikit-learn, invariants, edge cases |
| `data/prepare_data.py` | downloads/generates all instances; fixed train/held-out split in `data/split.json` |
| `bench/run_experiments.py`, `bench/pick_tuned.py` | experiment driver; tuning on train only |
| `analysis/analyze.py` | Wilcoxon tests, performance profiles, scaling fits, ablation plots, LaTeX tables |
| `paper/main.tex`, `paper/refs.bib` | LIPIcs paper skeleton |

## Methodology (matches the course requirements)
* Timed code is C++17, `-O3 -march=native`; Python is used only for orchestration/analysis. Timing excludes file I/O and the cost-measurement passes.
* One untimed warm-up run, then `reps` (default 5) repetitions per (instance, seed); we report the median and IQR. Runs are deterministic per seed (checked at run time).
* `seeds` (default 20) independent random seeds per instance capture seeding variance. Lloyd stops when the relative cost improvement is < `1e-4` (max 300 iterations); same rule for every initialiser.
* Tuning (`lf` = oversampling l/k and `rounds` for k-means||) uses TRAIN datasets only; the rule is in `bench/pick_tuned.py`. All reported results use HELD-OUT datasets.
* Significance: Wilcoxon signed-rank over instances (dataset, k) on per-instance medians; claim improvements only when p < 0.05.
* **Record your hardware, OS, compiler version and flags in the paper (`g++ --version`, CPU model, RAM). Close other programs and plug in power while running.**

## Updates in v2
* **Library baseline**: `src/cv_baseline.cpp` (OpenCV `cv::kmeans`, single thread). `sudo apt-get install -y libopencv-dev pkg-config && make baseline`; run with `python3 bench/run_experiments.py baseline`.
  Engine comparison = same start, same fixed point (costs must agree; the test suite checks this); end-to-end rows use OpenCV's own (greedy k-means++ / random-in-bounding-box) initialisation, so they are reference points, not like-for-like.
* **Second measure**: exact distance-evaluation counts (`dist_seed`, `dist_lloyd`) and peak RSS. **Environment log**: `bench/env_info.py` -> `results/env.json`.
* **More instances** (7 held-out datasets), `scaling_k`, ablations of rounds, l/k, recluster step and Lloyd tolerance; instance groups; `analysis/cases.py` (auto-selected concrete cases); `analysis/make_macros.py` (numbers copied into the paper by machine).
* **Resumable**: finished calls cached in `results/chunks/`. `bench/estimate_runtime.py` estimates the full-run time on your machine.
* `colab/run_colab.ipynb`: step-by-step Google Colab runner. `slides/outline.md`: talk outline. `paper/main.tex`: full paper text; remaining red TODOs are the interpretation of YOUR results (`bash paper/check_todos.sh`).

## Known gaps you must close yourselves (honest list)
1. ~~Library baseline~~ -> done with OpenCV (v2). scikit-learn is used in the tests for *correctness only*, not timing.
2. **Reproduce a published number.** `bench/reproduce_published.py` prints our Random/k-means++ ratio on `norm25`; YOU must look up the published value in Arthur & Vassilvitskii (2007) and check the generator parameters in `data/prepare_data.py`.
3. **Perf counters** (optional second hardware measure): `perf stat -e cache-misses,branch-misses ./bin/kmeans ...`.
4. **Multicore variant** (optional angle if a second team has the same topic): parallelise the distance loops with OpenMP.
5. **References**: verify every entry in `paper/refs.bib` actually exists and add more to reach 8+ related-work papers.
6. **Numbers in the paper must come from your own runs.** Nothing in this repo contains results.

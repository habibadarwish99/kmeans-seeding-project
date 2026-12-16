#!/usr/bin/env bash
# One command regenerates every table and figure:  ./run_all.sh        (QUICK=1 ./run_all.sh for a smoke test that writes to results_quick/)
# Resumable: finished experiment calls are cached in results/chunks/, so after a Colab disconnect simply run the same command again.
set -euo pipefail
Q=${QUICK:+--quick}; RES=${QUICK:+results_quick}; RES=${RES:-results}
make all                                     # build bin/kmeans
HAVE_CV=0; if pkg-config --exists opencv4 2>/dev/null; then make baseline && HAVE_CV=1; else echo "NOTE: OpenCV not found -> library baseline skipped (apt-get install -y libopencv-dev pkg-config)"; fi
make test                                    # correctness tests must pass before anything is timed
python3 data/prepare_data.py                 # download/generate instances (fixed seeds)
python3 bench/env_info.py $RES               # hardware / OS / compiler / library versions
python3 bench/run_experiments.py tune $Q     # tune on TRAIN datasets only
python3 bench/pick_tuned.py $RES
python3 bench/run_experiments.py main $Q
python3 bench/run_experiments.py ablation $Q
python3 bench/run_experiments.py scaling $Q
python3 bench/run_experiments.py scaling_k $Q
[ "$HAVE_CV" = 1 ] && python3 bench/run_experiments.py baseline $Q
python3 analysis/analyze.py $RES
python3 analysis/cases.py $RES > /dev/null
[ -z "${QUICK:-}" ] && python3 analysis/make_macros.py $RES > /dev/null || true
[ -z "${QUICK:-}" ] && python3 bench/reproduce_published.py $RES || true
echo "done -> $RES/tables, $RES/figures, paper/results_macros.tex"

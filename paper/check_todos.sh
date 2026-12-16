#!/usr/bin/env bash
# Lists every unfinished item in the paper. Must print nothing before submission.
grep -n "TODO" "$(dirname "$0")/main.tex" | grep -v "newcommand{.TODO}" | grep -v "IfFileExists" | grep -v "^.*newcommand{.Env\|newcommand{.Kpp\|newcommand{.Num\|newcommand{.P[CT]" || echo "no TODO left"

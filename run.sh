#!/usr/bin/env bash
# One entry point for every step. Run from this folder, in this order (DATA = mnist | cifar10):
#
#   ./run.sh data    DATA      download the dataset once           -> data/DATA_{train,test}.pt
#   ./run.sh show    DATA      look at the data                    -> data/DATA_{train,test,noising}.png
#   ./run.sh train   DATA      train the moment network            -> runs/DATA/ckpt.pt, log.jsonl, config.json
#   ./run.sh sample  DATA      1/2/4-step images (+ FID, cifar10)  -> runs/DATA/samples_*step.png, samples.json
#   ./run.sh gt      DATA      ground truth on test intervals      -> runs/DATA/intervals.npz
#   ./run.sh compare DATA...   which quantity predicts the error   -> runs/DATA/results.json, paper/tables/*.tex
#   ./run.sh paper             build the PDF                       -> paper/main.pdf
#   ./run.sh all     DATA      data, train, sample, gt, compare for one dataset
#   ./run.sh trace             tiny MNIST run printing every tensor (~4 min) -> runs/trace/trace.log
#
# Long jobs survive a closed terminal if started with:  job run train-mnist ./run.sh train mnist
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

steps()   { [ "$1" = mnist ] && echo 20000 || echo 150000; }                       # mnist ~1.2 h, cifar10 ~11 h
gt_args() { [ "$1" = mnist ] && echo "--n 5000 --n_ref 32" || echo "--n 2000 --n_ref 16"; }

case "${1:-}" in
  data)    $PY data.py "$2" ;;
  show)    $PY show_data.py "$2" ;;
  train)   $PY train.py --data "$2" --steps "$(steps "$2")" --out "runs/$2" ;;
  sample)  $PY sample.py --run "runs/$2" ;;
  gt)      $PY ground_truth.py --run "runs/$2" $(gt_args "$2") ;;
  compare) shift; $PY compare.py $(printf 'runs/%s ' "$@") ;;
  paper)   cd paper && tectonic -X compile main.tex ;;
  all)     for step in data train sample gt compare; do "$0" $step "$2"; done ;;
  trace)   export TRACE=1; R=runs/trace; rm -rf "$R"; mkdir -p "$R"
           {
           echo "### 1/4 train: 400 steps, short warmup and EMA so the tiny model is not all zeros"
           $PY train.py --data mnist --steps 400 --out "$R" --log_every 50 --cfg warmup=50 ema=0.99
           echo; echo "### 2/4 sample 1/2/4-step images"
           $PY sample.py --run "$R" --n 64 --bs 64
           echo; echo "### 3/4 ground truth on 64 test intervals, 8 RK4 steps"
           $PY ground_truth.py --run "$R" --n 64 --n_ref 8 --bs 32
           echo; echo "### 4/4 compare (tables go to $R, not to paper/tables/)"
           $PY compare.py --tables "$R" "$R"
           } 2>&1 | tee "$R/trace.log" ;;
  *)       sed -n '2,15p' "$0"; exit 1 ;;
esac

#!/bin/zsh
# Panel-2 sweep (hidden order-2 MTD process). Run from BeliefNet/mixture_floor/panel2.
# Uses ../panel1/train_panel1.py with this panel's data; results go to results/runs.jsonl.
source ~/.venvs/beliefnet/bin/activate
mkdir -p results/logs
DATA=data/data_panel2_mtd_d8_tau2_m128.h5
TRAIN=../panel1/train_panel1.py
RES=results/runs.jsonl
bn() {  # tau d
  local lab="Belief net (τ = $1)"; [[ $1 -gt 1 ]] && lab="Belief net (τ = $1, independent)"
  python $TRAIN --model beliefnet --order $1 --d $2 --data $DATA --results $RES --label "$lab" > results/logs/beliefnet_tau$1_d$2.log 2>&1
}
( for d in 2 4 8 16 32 64 128 256; do bn 1 $d; done ) &
( for d in 2 4 8 16 32; do bn 2 $d; done ) &
( for d in 64 128 256; do bn 2 $d; done ) &
( for d in 2 4 8 16 32; do bn 3 $d; done ) &
( for d in 64 128 256; do bn 3 $d; done ) &
( for d in 2 4 8 16 32 64 128 256; do python $TRAIN --model nanogpt --d $d --layers 1 --heads 1 --iters 10000 --eval-interval 500 --data $DATA --results $RES --label "nanoGPT" > results/logs/nanogpt_d$d.log 2>&1; done ) &
wait
echo "panel 2 sweep done"

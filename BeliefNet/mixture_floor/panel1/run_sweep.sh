#!/bin/zsh
# Panel-1 sweep. Run from BeliefNet/mixture_floor/panel1:  zsh run_sweep.sh
# Three model families run in parallel; logs go to results/logs/.
source ~/.venvs/beliefnet/bin/activate
mkdir -p results/logs
DIMS=(8 16 32 64 128 256)
( for d in $DIMS; do python train_panel1.py --model beliefnet --d $d > results/logs/beliefnet_d$d.log 2>&1; done ) &
( for d in $DIMS; do python train_panel1.py --model nanogpt --d $d --layers 1 --heads 1 > results/logs/nanogpt_1l1h_d$d.log 2>&1; done ) &
( for d in $DIMS; do python train_panel1.py --model nanogpt --d $d --layers 4 --heads 4 > results/logs/nanogpt_4l4h_d$d.log 2>&1; done ) &
wait
echo "sweep done"

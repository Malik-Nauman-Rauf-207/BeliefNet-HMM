#!/bin/zsh
# Longer nanoGPT runs (20k steps; 4k was still improving). Run from BeliefNet/mixture_floor/panel1.
source ~/.venvs/beliefnet/bin/activate
mkdir -p results/logs
DIMS=(8 16 32 64 128 256)
( for d in $DIMS; do python train_panel1.py --model nanogpt --d $d --layers 1 --heads 1 --iters 20000 --eval-interval 500 > results/logs/nanogpt_1l1h_d${d}_20k.log 2>&1; done ) &
( for d in 8 16 32; do python train_panel1.py --model nanogpt --d $d --layers 4 --heads 4 --iters 20000 --eval-interval 500 > results/logs/nanogpt_4l4h_d${d}_20k.log 2>&1; done ) &
( for d in 64 128 256; do python train_panel1.py --model nanogpt --d $d --layers 4 --heads 4 --iters 20000 --eval-interval 500 > results/logs/nanogpt_4l4h_d${d}_20k.log 2>&1; done ) &
wait
echo "long nanogpt sweep done"

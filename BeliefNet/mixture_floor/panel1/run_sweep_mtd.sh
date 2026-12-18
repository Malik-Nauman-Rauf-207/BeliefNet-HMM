#!/bin/zsh
# Order-2 and order-3 belief nets on panel 1. Run from BeliefNet/mixture_floor/panel1.
source ~/.venvs/beliefnet/bin/activate
mkdir -p results/logs
DIMS=(8 16 32 64 128 256)
for tau in 2 3; do
  ( for d in $DIMS; do python train_panel1.py --model beliefnet --order $tau --d $d > results/logs/beliefnet_o${tau}_d$d.log 2>&1; done ) &
done
wait
echo "mtd sweep done"

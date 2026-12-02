# Balanced multiscale binary-addition pretraining with learnable-frequency RoPE.
# Uses the same data, sampler, schedule, and evaluation protocol as the
# absolute-position balanced run; this is a fresh run in a new output folder.

out_dir = 'out_binary_addition_rope_learnable_balanced_embd128_mps'
init_from = 'scratch'
always_save_checkpoint = True
eval_interval = 500
eval_iters = 50
log_interval = 25

data_file_path = '../prepare_data/data_binary_addition_multiscale.h5'
batch_size = 64
block_size = 64

n_layer = 4
n_head = 4
n_embd = 128
dropout = 0.0
positional_embedding = 'rope'
rope_learnable_freq = True
rope_theta = 10000.0

learning_rate = 1e-3
max_iters = 8000
lr_decay_iters = 8000
min_lr = 1e-4
beta2 = 0.99
warmup_iters = 150

mask_pad_targets = True
pad_token_id = 5
balanced_scale_sampling = True
train_prob_2bit = 0.05
train_prob_4bit = 0.10
train_prob_8bit = 0.25
train_prob_16bit = 0.60
hard_carry_fraction_16 = 0.30
hard_carry_min_run_16 = 10
select_checkpoint_by_16bit_exact = True
eval16_interval = 500
eval16_examples = 512
eval16_batch_size = 64

device = 'mps'
dtype = 'float32'
compile = False
wandb_log = False

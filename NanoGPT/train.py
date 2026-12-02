"""
Code trimmed down from NanoGPT; supports CPU, CUDA, or MPS single-device training.

"""

import os
import time
import math
from contextlib import nullcontext

import numpy as np
import torch
import torch._dynamo
torch._dynamo.config.suppress_errors = True
from model import GPTConfig, GPT
import h5py as h5
# -----------------------------------------------------------------------------
#custom added
lamda = 1.0

# default config values designed to train a gpt2 (124M) on OpenWebText
# I/O
out_dir = 'out'
eval_interval = 2000
log_interval = 1
eval_iters = 200
eval_only = False # if True, script exits right after the first eval
always_save_checkpoint = True # if True, always save a checkpoint after each eval
init_from = 'scratch' # 'scratch' or 'resume' or 'gpt2*'
# Binary-addition improvements are opt-in so the older configs keep their behavior.
mask_pad_targets = False
pad_token_id = 5
balanced_scale_sampling = False
train_prob_2bit = 0.05
train_prob_4bit = 0.10
train_prob_8bit = 0.25
train_prob_16bit = 0.60
hard_carry_fraction_16 = 0.30
hard_carry_min_run_16 = 10
select_checkpoint_by_16bit_exact = False
eval16_interval = 500
eval16_examples = 512
eval16_batch_size = 64
# wandb logging
wandb_log = False # disabled by default
wandb_project = 'owt'
wandb_run_name = 'gpt2' # 'run' + str(time.time())
# data
data_file_path = '../prepare_data.h5'
gradient_accumulation_steps = 5 * 8 # used to simulate larger batch sizes
batch_size = 12 # if gradient_accumulation_steps > 1, this is the micro-batch size
block_size = 1024
# model
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.0 # for pretraining 0 is good, for finetuning try 0.1+
bias = False # do we use bias inside LayerNorm and Linear layers?
positional_embedding = 'absolute' # 'absolute' or 'rope'
rope_learnable_freq = False # when using RoPE, learn one frequency schedule per head
rope_theta = 10000.0
# adamw optimizer
learning_rate = 6e-4 # max learning rate
max_iters = 600000 # total number of training iterations
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0 # clip gradients at this value, or disable if == 0.0
# learning rate decay settings
decay_lr = True # whether to decay the learning rate
warmup_iters = 2000 # how many steps to warm up for
lr_decay_iters = 600000 # should be ~= max_iters per Chinchilla
min_lr = 6e-5 # minimum learning rate, should be ~= learning_rate/10 per Chinchilla
# DDP settings
backend = 'nccl' # 'nccl', 'gloo', etc.
# system
device = 'cpu' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1', or 'mps'
dtype = 'bfloat16' if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else 'float16' # override to float32 for MPS in the config
compile = True # use PyTorch 2.0 to compile the model to be faster
# -----------------------------------------------------------------------------
config_keys = [k for k,v in globals().items() if not k.startswith('_') and isinstance(v, (int, float, bool, str))]
exec(open('configurator.py').read()) # overrides from command line or config file
config = {k: globals()[k] for k in config_keys} # will be useful for logging
# -----------------------------------------------------------------------------

master_process = True
seed_offset = 0
ddp_world_size = 1
tokens_per_iter = gradient_accumulation_steps * ddp_world_size * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")
os.makedirs(out_dir, exist_ok=True)

torch.manual_seed(1337 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = device.split(':')[0] # optimizer/device checks; this script currently uses full precision
if device_type == 'mps' and not torch.backends.mps.is_available():
    raise RuntimeError("device='mps' was requested, but PyTorch reports that MPS is unavailable")
# note: float16 data type will automatically use a GradScaler
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() 

#data loader (probably not great for larger datasets memory-wise, but runs for now)
def get_batch(split):
    rows = train_sequences if split == 'train' else validation_sequences
    if split == 'train' and balanced_scale_sampling:
        ix = sample_training_rows(batch_size)
    else:
        ix = np.random.randint(0, len(rows), size=batch_size)
    batch = rows[ix].astype(np.int64)
    x = torch.from_numpy(batch[:, :-1])
    y = torch.from_numpy(batch[:, 1:])
    # PAD follows EOS and is not part of the arithmetic response objective.
    # Keep its valid token ID; model loss excludes it using ignore_index.
    x, y = x.to(device), y.to(device)
    return x, y


def carry_run_for_row(row, width):
    """Return the longest consecutive carry-out run in one padded equation row."""
    plus_pos = width
    a_bits = row[:plus_pos]
    b_bits = row[plus_pos + 1:2 * plus_pos + 1]
    carry = run = longest = 0
    for bit_index in range(width):
        a_bit = int(a_bits[width - 1 - bit_index])
        b_bit = int(b_bits[width - 1 - bit_index])
        carry = int(a_bit + b_bit + carry >= 2)
        run = run + 1 if carry else 0
        longest = max(longest, run)
    return longest


def index_training_rows(rows):
    """Index complete equations by width and mark long-carry 16-bit rows."""
    by_width = {2: [], 4: [], 8: [], 16: []}
    hard16 = []
    for row_index, row in enumerate(rows):
        plus_positions = np.flatnonzero(row == 2)  # '+' in the fixed six-token vocabulary
        if len(plus_positions) != 1:
            continue
        width = int(plus_positions[0])
        if width not in by_width:
            continue
        by_width[width].append(row_index)
        if width == 16 and carry_run_for_row(row, width) >= hard_carry_min_run_16:
            hard16.append(row_index)
    return {width: np.asarray(indices, dtype=np.int64) for width, indices in by_width.items()}, np.asarray(hard16, dtype=np.int64)


def sample_training_rows(n):
    """Sample widths to the configured mix and oversample long-carry 16-bit cases."""
    widths = (2, 4, 8, 16)
    probs = np.asarray((train_prob_2bit, train_prob_4bit, train_prob_8bit, train_prob_16bit), dtype=float)
    available = np.asarray([len(train_rows_by_width[w]) > 0 for w in widths])
    probs *= available
    if probs.sum() <= 0:
        raise RuntimeError("Balanced sampler found no usable width groups in z_train")
    probs /= probs.sum()
    chosen_widths = sampling_rng.choice(widths, size=n, p=probs)
    chosen = np.empty(n, dtype=np.int64)
    for i, width in enumerate(chosen_widths):
        if width == 16 and len(hard16_indices) and sampling_rng.random() < hard_carry_fraction_16:
            chosen[i] = sampling_rng.choice(hard16_indices)
        else:
            candidates = normal16_indices if width == 16 and len(normal16_indices) else train_rows_by_width[width]
            chosen[i] = sampling_rng.choice(candidates)
    return chosen


# Keep the modest HDF5 arrays in memory; reopening and decoding them for every
# micro-batch is unnecessary. The arrays also let the balanced sampler inspect
# each complete equation once at startup.
with h5.File(data_file_path, 'r') as data_file:
    train_sequences = np.asarray(data_file['z_train'][:])
    validation_sequences = np.asarray(data_file['z_validation'][:])
if balanced_scale_sampling:
    train_rows_by_width, hard16_indices = index_training_rows(train_sequences)
    normal16_indices = np.setdiff1d(train_rows_by_width[16], hard16_indices, assume_unique=True)
    print("Balanced training rows by width:", {w: len(ix) for w, ix in train_rows_by_width.items()})
    print(f"16-bit long-carry rows (run >= {hard_carry_min_run_16}): {len(hard16_indices)}")
else:
    train_rows_by_width, hard16_indices, normal16_indices = {}, np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
sampling_rng = np.random.default_rng(1337)


def make_validation_16bit_set():
    val_by_width, _ = index_training_rows(validation_sequences)
    indices = val_by_width[16]
    if len(indices) == 0:
        raise RuntimeError("No 16-bit equations found in z_validation")
    rng = np.random.default_rng(2026)
    if len(indices) > eval16_examples:
        indices = rng.choice(indices, size=eval16_examples, replace=False)
    prompts, responses = [], []
    for index in indices:
        row = validation_sequences[index]
        eq_pos = int(np.flatnonzero(row == 3)[0])
        prompt = row[:eq_pos + 1]
        response = row[eq_pos + 1:]
        pad_positions = np.flatnonzero(response == pad_token_id)
        if len(pad_positions):
            response = response[:pad_positions[0]]
        prompts.append(prompt.astype(np.int64))
        responses.append(response.astype(np.int64))
    # Prompt lengths are fixed for a given operand width, but answer lengths
    # vary with the number of bits in the sum. Keep responses as a list instead
    # of stacking arrays with different lengths.
    return np.stack(prompts), responses


if select_checkpoint_by_16bit_exact:
    validation16_prompts, validation16_responses = make_validation_16bit_set()
else:
    validation16_prompts = np.empty((0, 0), dtype=np.int64)
    validation16_responses = np.empty((0, 0), dtype=np.int64)

# init these up here, can override if init_from='resume' (i.e. from a checkpoint)
iter_num = 0
best_val_loss = 1e9
best_val_exact16 = -1.0
best_val16_loss = 1e9

# model init
model_args = dict(n_layer=n_layer, n_head=n_head, n_embd=n_embd, block_size=block_size,
                  bias=bias, vocab_size=None, dropout=dropout,
                  positional_embedding=positional_embedding,
                  rope_learnable_freq=rope_learnable_freq, rope_theta=rope_theta,
                  ignore_index=pad_token_id if mask_pad_targets else -1)
if init_from == 'scratch':
    # init a new model from scratch
    print("Initializing a new model from scratch")
    # determine the vocab size we'll use for from-scratch training
    data_file = h5.File(data_file_path, 'r')
    dict = eval(data_file['params'][()]) #retrieve parameters used to generate matricies
    meta_vocab_size = dict['m']
    data_file.close()
    model_args['vocab_size'] = meta_vocab_size 
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif init_from == 'resume':
    print(f"Resuming training from {out_dir}")
    # resume training from a checkpoint.
    latest_path = os.path.join(out_dir, 'ckpt_latest.pt')
    ckpt_path = latest_path if os.path.exists(latest_path) else os.path.join(out_dir, 'ckpt.pt')
    checkpoint = torch.load(ckpt_path, map_location=device)
    checkpoint_model_args = checkpoint['model_args']
    # force these config attributes to be equal otherwise we can't even resume training
    # the rest of the attributes (e.g. dropout) can stay as desired from command line
    checkpoint_defaults = {
        'positional_embedding': 'absolute',
        'rope_learnable_freq': False,
        'rope_theta': 10000.0,
    }
    for k in ['n_layer', 'n_head', 'n_embd', 'block_size', 'bias', 'vocab_size',
              'positional_embedding', 'rope_learnable_freq', 'rope_theta']:
        model_args[k] = checkpoint_model_args.get(k, checkpoint_defaults.get(k))
    # create the model
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint['model']
    # fix the keys of the state dictionary :(
    # honestly no idea how checkpoints sometimes get this prefix, have to debug more
    unwanted_prefix = '_orig_mod.'
    for k,v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix):]] = state_dict.pop(k)
    model.load_state_dict(state_dict)
    iter_num = checkpoint['iter_num']
    best_val_loss = checkpoint['best_val_loss']
    best_val_exact16 = checkpoint.get('best_val_exact16', best_val_exact16)
    best_val16_loss = checkpoint.get('best_val16_loss', best_val16_loss)

# Keep model parameters on the same device as batches from get_batch().
model = model.to(device)

# initialize a GradScaler. If enabled=False scaler is a no-op
scaler = torch.cuda.amp.GradScaler(enabled=(device_type == 'cuda' and dtype == 'float16'))

# optimizer
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)
if init_from == 'resume':
    optimizer.load_state_dict(checkpoint['optimizer'])
checkpoint = None # free up memory

# compile the model
if compile:
    print("compiling the model... (takes a ~minute)")
    unoptimized_model = model
    model = torch.compile(model) # requires PyTorch 2.0

# helps estimate an arbitrarily accurate loss over either split using many batches
@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            with ctx:
                logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


@torch.no_grad()
def estimate_greedy_exact16(model_for_eval):
    """Greedy exact-match accuracy on one fixed 16-bit validation subset."""
    model_for_eval.eval()
    correct = 0
    n = len(validation16_prompts)
    for start in range(0, n, eval16_batch_size):
        stop = min(start + eval16_batch_size, n)
        prompts = torch.as_tensor(validation16_prompts[start:stop], dtype=torch.long, device=device)
        response_lengths = [len(response) for response in validation16_responses[start:stop]]
        generated = model_for_eval.generate(
            prompts, max_new_tokens=max(response_lengths), temperature=1.0, top_k=1
        )[:, prompts.shape[1]:]
        for batch_index, response in enumerate(validation16_responses[start:stop]):
            target = torch.as_tensor(response, dtype=torch.long, device=device)
            correct += int(torch.equal(generated[batch_index, :len(response)], target))
    model_for_eval.train()
    return 100.0 * correct / max(1, n)

# learning rate decay scheduler (cosine with warmup)
def get_lr(it):
    # 1) linear warmup for warmup_iters steps
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    # 2) if it > lr_decay_iters, return min learning rate
    if it > lr_decay_iters:
        return min_lr
    # 3) in between, use cosine decay down to min learning rate
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    assert 0 <= decay_ratio <= 1
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio)) # coeff ranges 0..1
    return min_lr + coeff * (learning_rate - min_lr)

# logging
if wandb_log and master_process:
    import wandb
    wandb.init(project=wandb_project, name=wandb_run_name, config=config)

# training loop
X, Y = get_batch('train') # fetch the very first batch
t0 = time.time()
local_iter_num = 0 # number of iterations in the lifetime of this process
raw_model =  model 
running_mfu = -1.0

training_loss = []
training_iters = []
validation_loss = []
validation_iters = []
validation16_accuracy = []
validation16_iters = []
while True:

    # determine and set the learning rate for this iteration
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

    # evaluate the loss on train/val sets and write checkpoints
    if iter_num % eval_interval == 0 and master_process:
        losses = estimate_loss()
        print(f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
        validation_loss.append(losses['val'])
        validation_iters.append(iter_num)
        improved_val_loss = losses['val'] < best_val_loss
        if improved_val_loss:
            best_val_loss = losses['val']

        val_exact16 = None
        improved_val_exact16 = False
        if select_checkpoint_by_16bit_exact and iter_num % eval16_interval == 0:
            val_exact16 = estimate_greedy_exact16(raw_model)
            validation16_accuracy.append(val_exact16)
            validation16_iters.append(iter_num)
            improved_val_exact16 = (
                val_exact16 > best_val_exact16
                or (val_exact16 == best_val_exact16 and losses['val'] < best_val16_loss)
            )
            if improved_val_exact16:
                best_val_exact16 = val_exact16
                best_val16_loss = losses['val']
            print(f"step {iter_num}: 16-bit greedy exact accuracy {val_exact16:.2f}% "
                  f"(best {best_val_exact16:.2f}%)")
        if wandb_log:
            log_values = {
                "iter": iter_num,
                "train/loss": losses['train'],
                "val/loss": losses['val'],
                "lr": lr,
                "mfu": running_mfu*100, # convert to percentage
            }
            if val_exact16 is not None:
                log_values['val/16bit_exact_accuracy'] = val_exact16
            wandb.log(log_values)

        checkpoint_payload = {
            'model': raw_model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'model_args': model_args,
            'iter_num': iter_num,
            'best_val_loss': best_val_loss,
            'best_val_exact16': best_val_exact16,
            'best_val16_loss': best_val16_loss,
            'current_val_exact16': val_exact16,
            'config': config,
        }
        if always_save_checkpoint:
            # Resume from the most recent evaluation, while ckpt.pt remains the
            # best 16-bit checkpoint when exact-accuracy selection is enabled.
            torch.save(checkpoint_payload, os.path.join(out_dir, 'ckpt_latest.pt'))
        if select_checkpoint_by_16bit_exact:
            if improved_val_exact16:
                print(f"saving best 16-bit checkpoint to {out_dir}/ckpt.pt")
                torch.save(checkpoint_payload, os.path.join(out_dir, 'ckpt.pt'))
        elif improved_val_loss or always_save_checkpoint:
            print(f"saving checkpoint to {out_dir}")
            torch.save(checkpoint_payload, os.path.join(out_dir, 'ckpt.pt'))
    if iter_num == 0 and eval_only:
        break

    # forward backward update, with optional gradient accumulation to simulate larger batch size
    # and using the GradScaler if data type is float16
    for micro_step in range(gradient_accumulation_steps):
        with ctx:
            logits, loss = model(X, Y)
            loss = loss / gradient_accumulation_steps # scale the loss to account for gradient accumulation
        # immediately async prefetch next batch while model is doing the forward pass on the GPU
        X, Y = get_batch('train')
        # backward pass, with gradient scaling if training in fp16
        scaler.scale(loss).backward()
    # clip the gradient
    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    # step the optimizer and scaler if training in fp16
    scaler.step(optimizer)
    scaler.update()
    # flush the gradients as soon as we can, no need for this memory anymore
    optimizer.zero_grad(set_to_none=True)

    # timing and logging
    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0 and master_process:
        # get loss as float. note: this is a CPU-GPU sync point
        # scale up to undo the division above, approximating the true total loss (exact would have been a sum)
        lossf = loss.item() * gradient_accumulation_steps
        #if local_iter_num >= 5: # let the training loop settle a bit
            #mfu = raw_model.estimate_mfu(batch_size * gradient_accumulation_steps, dt)
            #running_mfu = mfu if running_mfu == -1.0 else 0.9*running_mfu + 0.1*mfu
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms, mfu {running_mfu*100:.2f}%")
    iter_num += 1
    local_iter_num += 1
    lossf = loss.item() * gradient_accumulation_steps
    training_loss.append(lossf)
    training_iters.append(iter_num)
    # termination conditions
    if iter_num > max_iters:
        break

loss_trajectory_filepath = os.path.join(out_dir, f'loss_trajectory_d{n_embd}_lamda_{lamda}.h5')
with h5.File(loss_trajectory_filepath, 'w') as f:
    f.create_dataset('training_loss', data=np.array(training_loss))
    f.create_dataset('training_iters', data=np.array(training_iters))
    f.create_dataset('validation_loss', data=np.array(validation_loss))
    f.create_dataset('validation_iters', data=np.array(validation_iters))
    if validation16_iters:
        f.create_dataset('validation16_exact_accuracy', data=np.array(validation16_accuracy))
        f.create_dataset('validation16_iters', data=np.array(validation16_iters))

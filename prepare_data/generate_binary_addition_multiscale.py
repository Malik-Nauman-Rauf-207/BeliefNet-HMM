"""Generate the multiscale binary-addition dataset used by NanoGPT pretraining.

Rebuilds prepare_data/data_binary_addition_multiscale.h5 in the format that
NanoGPT/train.py expects (recovered from the original file's metadata):

    params        b"{'m': 6, 'd': 64, 'block_size': 64}"
    z_train       (18000, 64) int64   -> 2/4/8/16-bit: 1000/3000/6000/8000 rows
    z_validation  (3600, 64)  int64   -> 2/4/8/16-bit:  200/ 600/1200/1600 rows

Each row is  A + B = S_lsb_first <EOS>  padded with <PAD> to 64 tokens, where
A and B are fixed-width big-endian operands and the (width+1)-bit sum is
written least-significant bit first. Vocabulary: 0 1 + = <EOS> <PAD>.

For 8- and 16-bit operands the validation pairs are disjoint from training.
The 2- and 4-bit problem spaces (16 and 256 pairs) are too small for that,
so those widths are sampled with replacement in both splits.
"""

import argparse
import os

import h5py
import numpy as np

TOKENS = ['0', '1', '+', '=', '<EOS>', '<PAD>']
STOI = {ch: i for i, ch in enumerate(TOKENS)}
TOK_ADD, TOK_EQ, TOK_EOS, TOK_PAD = STOI['+'], STOI['='], STOI['<EOS>'], STOI['<PAD>']

SEQ_LEN = 64
TRAIN_COUNTS = {2: 1000, 4: 3000, 8: 6000, 16: 8000}
VAL_COUNTS = {2: 200, 4: 600, 8: 1200, 16: 1600}


def encode(a, b, width):
    a_toks = [STOI[c] for c in format(a, f'0{width}b')]
    b_toks = [STOI[c] for c in format(b, f'0{width}b')]
    s_toks = [STOI[c] for c in format(a + b, f'0{width + 1}b')[::-1]]
    seq = a_toks + [TOK_ADD] + b_toks + [TOK_EQ] + s_toks + [TOK_EOS]
    assert len(seq) <= SEQ_LEN
    return seq + [TOK_PAD] * (SEQ_LEN - len(seq))


def sample_pairs(rng, width, n, exclude=None):
    """Draw n operand pairs; when exclude is given, draw distinct pairs not in it."""
    hi = 2 ** width
    if exclude is None:
        return [(int(a), int(b)) for a, b in rng.integers(0, hi, size=(n, 2))]
    pairs, seen = [], set(exclude)
    while len(pairs) < n:
        a, b = (int(v) for v in rng.integers(0, hi, size=2))
        if (a, b) not in seen:
            seen.add((a, b))
            pairs.append((a, b))
    return pairs


def build(seed):
    rng = np.random.default_rng(seed)
    train_rows, val_rows = [], []
    for width in (2, 4, 8, 16):
        disjoint = width >= 8
        train_pairs = sample_pairs(rng, width, TRAIN_COUNTS[width], exclude=set() if disjoint else None)
        val_pairs = sample_pairs(rng, width, VAL_COUNTS[width], exclude=set(train_pairs) if disjoint else None)
        train_rows += [encode(a, b, width) for a, b in train_pairs]
        val_rows += [encode(a, b, width) for a, b in val_pairs]
    train = np.asarray(train_rows, dtype=np.int64)
    val = np.asarray(val_rows, dtype=np.int64)
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', default=os.path.join(here, 'data_binary_addition_multiscale.h5'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    train, val = build(args.seed)
    with h5py.File(args.output, 'w') as f:
        f.create_dataset('params', data=str({'m': len(TOKENS), 'd': SEQ_LEN, 'block_size': SEQ_LEN}))
        f.create_dataset('z_train', data=train)
        f.create_dataset('z_validation', data=val)
    print(f"Wrote {args.output}")
    print(f"  z_train {train.shape}  z_validation {val.shape}")


if __name__ == '__main__':
    main()

"""
LING 2270 Final Project - Decoder

This script extracts the hidden state at the "\n" between pass1 and pass2; and "\n" that ends pass2


1. Model
    Qwen/Qwen2.5-1.5B (base), AutoModel, float32, mps

2. Input files
    pairs.csv   pair_id, object_id, object, perceive, axis, op, op_id,
                pass1, pass2  

3. Output (output rows corresponding to input rows)
    out/h1.npy    N x 29 x 1536, float16   state at end of pass1
    out/h2.npy    N x 29 x 1536, float16   state at end of pass2
    out/meta.csv  input columns minus pass1/pass2

Run:
    python decoder.py                                   # pairs.csv -> out/
    python decoder.py --input real.csv --prefix real_   # for testing on real datasets

Documentation:
    https://docs.python.org/3/howto/argparse.html
    https://numpy.org/doc/2.5/reference/generated/numpy.memmap.html
"""


import argparse
import csv
import os
import time

import numpy as np
import torch
from numpy.lib.format import open_memmap
from transformers import AutoModel, AutoTokenizer


CHECKPOINT = "Qwen/Qwen2.5-1.5B"
SEP = "\n"
TEXT_COLS = ("pass1", "pass2")

# --- Parse arguments --- #
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="pairs.csv")
    parser.add_argument("--outdir", default="out")
    parser.add_argument("--prefix", default="", help="filename prefix, e.g. real_")
    parser.add_argument("--suffix", default="", help='text appended to each pass, e.g. "."')
    parser.add_argument("--limit", type=int, default=None, help="only the first N rows (for testing)")
    return parser.parse_args()


# --- Get end of line tokens ---
def line_end_positions(tokenizer, ids):
    toks = tokenizer.convert_ids_to_tokens(ids)
    texts = [tokenizer.convert_tokens_to_string([t]) for t in toks]
    return [i for i, s in enumerate(texts) if s.endswith(SEP)]


def main():
    # Setup
    args = parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    os.makedirs(args.outdir, exist_ok=True)

    # load tok, model (AutoModel, float32, mps, eval)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModel.from_pretrained(CHECKPOINT, dtype=torch.float32)
    model.to(device).eval()

    nl = tokenizer(SEP, add_special_tokens=False)["input_ids"][0] # token id of "\n"

    # rows = read input csv
    with open(args.input, newline="") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    # get dimensions
    N = len(rows)
    L = model.config.num_hidden_layers + 1   # 29
    d = model.config.hidden_size  # 1536

    # locate hidden states
    path = lambda name: os.path.join(args.outdir, args.prefix + name)
    # allocate memory
    h1 = open_memmap(path("h1.npy"), mode="w+", dtype=np.float16, shape=(N, L, d))  
    h2 = open_memmap(path("h2.npy"), mode="w+", dtype=np.float16, shape=(N, L, d))

    t0 = time.time()

    # wrap forward passes with no_grad:
    with torch.no_grad():
        for i, row in enumerate(rows): # batch size 1
            # produce the text itself
            text = row["pass1"] + args.suffix + SEP + row["pass2"] + args.suffix + SEP
                # handles period
            
            # tokens / positions
            enc = tokenizer(text, return_tensors="pt").to(device)
            ids = enc["input_ids"][0]

            pos = line_end_positions(tokenizer, ids) # positions where ids == NL
            assert len(pos) == 2, f"row {i}: found {len(pos)} line ends in {text!r}"

            # outputs / hidden states
            # get the designated pass1 end hidden state and pass2 end hidden state
            out = model(**enc, output_hidden_states=True)
            H = torch.stack(out.hidden_states)[:, 0]   # L x T x d

            # get vectors
            h1[i] = H[:, pos[0], :].float().cpu().numpy().astype(np.float16) # cpu
                # 29 × 1536, then turn into an array and shrink to float16
            h2[i] = H[:, pos[1], :].float().cpu().numpy().astype(np.float16)

            # runtime
            if i % 500 == 0:
                rate = (i + 1) / (time.time() - t0)
                print(f"{i}/{N}  {rate:.1f} rows/s  ~{(N - i) / rate / 60:.0f} min left", flush=True)

    # write and clear temporary memory
    h1.flush()
    h2.flush()
    
    # copy the input csv minus pass text -> out/meta.csv  (pair_id, object_id, perceive, axis, op, op_id)
    meta_cols = [c for c in rows[0].keys() if c not in TEXT_COLS] # carry over metadata from input 
    with open(path("meta.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=meta_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)



if __name__ == "__main__":
    main()
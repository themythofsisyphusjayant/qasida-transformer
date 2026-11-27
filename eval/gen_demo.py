"""Slice 5: generation demo in NumPy, using the verified forward (slice 3).

Greedy-decodes 12 tokens after the prompt "once upon", re-running the
verified ref_mythos.forward_np each step. Weights are the slice-3 RANDOM
weights, so the output is noise, not text: this verifies the generate loop
mechanics (forward -> argmax -> append -> forward) only. It makes NO
fluency claim. Real generation needs the pilot weights (slice 4, blocked).
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref_mythos import TINY_DEBUG, forward_np


def load_weights(path):
    secs = {}
    for line in open(path):
        parts = line.split()
        if not parts:
            continue
        secs[parts[0]] = np.array([float(v) for v in parts[1:]], dtype=np.float64)
    cfg = TINY_DEBUG
    d, vocab = cfg["d"], cfg["vocab"]
    lay_total = 36992  # block total for tiny_debug (see ref_mythos.block_layout)
    embed = secs["EMBED"].reshape(vocab, d)
    block = secs["BLOCK"]
    coda = secs["CODA_NORM"]
    assert embed.size == vocab * d and block.size == lay_total and coda.size == d
    return {"embed": embed, "block": block, "coda_norm": coda}


def main():
    cfg = TINY_DEBUG
    weights = load_weights(os.path.join(HERE, "..", "weights", "slice3_random.txt"))
    ids = [ord(c) for c in "once upon"]
    print("prompt ids:", ids, "->", repr("once upon"))
    steps = 12
    for s in range(steps):
        logits = forward_np(np.array(ids, dtype=int), weights, cfg)
        last = logits[-1]
        top = np.argsort(last)[::-1][:3]
        nxt = int(top[0])
        ch = chr(nxt) if 32 <= nxt < 127 else f"<{nxt}>"
        print(f"step {s + 1:2d}: next id {nxt:3d} {ch!r:6s} "
              f"top3 {[(int(t), round(float(last[t]), 3)) for t in top]}")
        ids.append(nxt)
    raw = bytes(b for b in ids if b < 256)
    print("full ids:", ids)
    print("decoded bytes:", repr(raw.decode("utf-8", "replace")))


if __name__ == "__main__":
    main()

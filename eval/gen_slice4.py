"""Slice 4 generator: expected logits for the REAL pilot weights, two prompts.

Reads weights/pilot.txt (exported from the pilot checkpoint), runs the NumPy
reference forward (ref_mythos.forward_np) with the pilot config recovered
from the checkpoint's model_cfg, and writes eval/expected_slice4.txt with
LOGITS1 ("once upon", 9 bytes) and LOGITS2 ("one day the dog", 14 bytes).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref_mythos import forward_np

PILOT = {"vocab": 512, "d": 256, "heads": 8, "kv_heads": 4, "dff": 512,
         "n_rec": 4, "theta": 10000.0, "eps": 1e-5}


def load_weights(path):
    out = {}
    for line in open(path):
        parts = line.split()
        if not parts:
            continue
        if parts[0] in ("EMBED", "BLOCK", "CODA_NORM", "IDS", "IDS2"):
            out[parts[0]] = parts[1:]
    d = PILOT["d"]
    embed = np.array([float(v) for v in out["EMBED"]]).reshape(512, d)
    block = np.array([float(v) for v in out["BLOCK"]])
    coda = np.array([float(v) for v in out["CODA_NORM"]])
    ids1 = np.array([int(v) for v in out["IDS"]], dtype=int)
    ids2 = np.array([int(v) for v in out["IDS2"]], dtype=int)
    return {"embed": embed, "block": block, "coda_norm": coda}, ids1, ids2


def fmt_full(vals):
    return " ".join("%.17g" % v for v in np.asarray(vals).reshape(-1))


def main():
    w, ids1, ids2 = load_weights(os.path.join(HERE, "..", "weights", "pilot.txt"))
    print("prompt1:", bytes(ids1).decode(), "prompt2:", bytes(ids2).decode())
    l1 = forward_np(ids1, w, PILOT)
    l2 = forward_np(ids2, w, PILOT)
    print("logits1 shape:", l1.shape, "range: [%.4f, %.4f]" % (l1.min(), l1.max()))
    print("logits2 shape:", l2.shape, "range: [%.4f, %.4f]" % (l2.min(), l2.max()))
    with open(os.path.join(HERE, "expected_slice4.txt"), "w") as f:
        f.write("LOGITS1 " + fmt_full(l1) + "\n")
        f.write("LOGITS2 " + fmt_full(l2) + "\n")
    print("wrote eval/expected_slice4.txt")


if __name__ == "__main__":
    main()

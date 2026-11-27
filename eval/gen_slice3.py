"""Slice 3 generator: random tiny_debug weights + prompt, NumPy forward.

Init mirrors torch defaults: embed ~ N(0, d^-0.5); linears uniform
(-1/sqrt(fan_in), +1/sqrt(fan_in)); norms 1.0. Prompt is the ASCII bytes
of "once upon" (byte-level vocab: ids 0..255 are raw bytes).
Writes weights/slice3_random.txt (labeled flat sections) and
eval/expected_slice3.txt (logits, full precision).
"""
import os
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ref_mythos import TINY_DEBUG, block_layout, forward_np, total_params

rng = np.random.default_rng(13)


def fmt(vals):
    return " ".join("%.10f" % v for v in np.asarray(vals).reshape(-1))


def fmt_full(vals):
    return " ".join("%.17g" % v for v in np.asarray(vals).reshape(-1))


def main():
    cfg = TINY_DEBUG
    d, vocab = cfg["d"], cfg["vocab"]
    lay = block_layout(d, cfg["heads"], cfg["kv_heads"], cfg["dff"])

    embed = rng.normal(0.0, d ** -0.5, size=(vocab, d))
    block = np.zeros(lay["total"])
    for name in ("attn_norm", "ffn_norm"):
        off, n = lay[name]
        block[off:off + n] = 1.0
    in_dims = {"wq": d, "wk": d, "wv": d, "wo": d,
               "wg": d, "wu": d, "wd": cfg["dff"]}
    for name, fan_in in in_dims.items():
        off, n = lay[name]
        lim = 1.0 / np.sqrt(fan_in)
        block[off:off + n] = rng.uniform(-lim, lim, size=n)
    coda = np.ones(d)

    ids = np.array([ord(c) for c in "once upon"], dtype=int)  # seq 9
    weights = {"embed": embed, "block": block, "coda_norm": coda}
    logits = forward_np(ids, weights, cfg)

    lines = ["EMBED " + fmt(embed), "BLOCK " + fmt(block),
             "CODA_NORM " + fmt(coda),
             "IDS " + " ".join(str(int(i)) for i in ids)]
    with open(os.path.join(HERE, "..", "weights", "slice3_random.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(HERE, "expected_slice3.txt"), "w") as f:
        f.write("LOGITS " + fmt_full(logits) + "\n")
    print("total params:", total_params(cfg))
    print("logits shape:", logits.shape, "range: [%.4f, %.4f]"
          % (logits.min(), logits.max()))
    print("wrote weights/slice3_random.txt, eval/expected_slice3.txt")


if __name__ == "__main__":
    main()

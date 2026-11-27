"""Slice 1 reference: RMSNorm, RoPE (LLaMA half-split), SwiGLU.

Mirrors openmythos/openmythos/{embeddings.py: RMSNorm, attention.py:
RotaryEmbedding.apply, moe.py: SwiGLU} in float64 NumPy.

Writes:
  eval/vectors_slice1.txt  - inputs, plain decimal (%.10f), labeled lines
  eval/expected_slice1.txt - NumPy outputs, full precision (%.17g)
Weights are (in_dim, out_dim) row-major, matching the Qasida my_matvec
layout w[i * out_dim + j] (the transpose of torch nn.Linear's (out, in)).
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(7)


def rmsnorm(x, w, eps=1e-5):
    return x * (1.0 / np.sqrt(np.mean(x ** 2) + eps)) * w


def rope_vec(x, pos, theta=10000.0):
    d = len(x)
    half = d // 2
    i = np.arange(half, dtype=np.float64)
    freq = theta ** (-2.0 * i / d)
    ang = pos * freq
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[:half], x[half:]
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c])


def silu(z):
    return z / (1.0 + np.exp(-z))


def swiglu(x, wg, wu, wd):
    return (silu(x @ wg) * (x @ wu)) @ wd


def fmt(vals):
    return " ".join("%.10f" % v for v in vals)


def fmt_full(vals):
    return " ".join("%.17g" % v for v in vals)


def main():
    vec, exp = [], []

    # RMSNorm, normal case (n=8)
    xn = rng.normal(size=8)
    wn = 1.0 + 0.1 * rng.normal(size=8)
    vec.append("RMSNORM_X " + fmt(xn))
    vec.append("RMSNORM_W " + fmt(wn))
    exp.append("RMSNORM_Y " + fmt_full(rmsnorm(xn, wn)))

    # RMSNorm, zeros edge case
    x0 = np.zeros(8)
    w0 = np.ones(8)
    vec.append("RMSNORM0_X " + fmt(x0))
    vec.append("RMSNORM0_W " + fmt(w0))
    exp.append("RMSNORM0_Y " + fmt_full(rmsnorm(x0, w0)))

    # RoPE, head_dim 16, pos 3 and pos 7
    r1 = rng.normal(size=16)
    r2 = rng.normal(size=16)
    vec.append("ROPE_X " + fmt(r1))
    vec.append("ROPE2_X " + fmt(r2))
    exp.append("ROPE_Y " + fmt_full(rope_vec(r1, 3)))
    exp.append("ROPE2_Y " + fmt_full(rope_vec(r2, 7)))

    # SwiGLU, d=8 -> dff=16 -> d=8, weights * 0.5
    sx = rng.normal(size=8)
    wg = 0.5 * rng.normal(size=(8, 16))
    wu = 0.5 * rng.normal(size=(8, 16))
    wd = 0.5 * rng.normal(size=(16, 8))
    vec.append("SWIGLU_X " + fmt(sx))
    vec.append("SWIGLU_WGATE " + fmt(wg.reshape(-1)))
    vec.append("SWIGLU_WUP " + fmt(wu.reshape(-1)))
    vec.append("SWIGLU_WDOWN " + fmt(wd.reshape(-1)))
    exp.append("SWIGLU_Y " + fmt_full(swiglu(sx, wg, wu, wd)))

    with open(os.path.join(HERE, "vectors_slice1.txt"), "w") as f:
        f.write("\n".join(vec) + "\n")
    with open(os.path.join(HERE, "expected_slice1.txt"), "w") as f:
        f.write("\n".join(exp) + "\n")
    print("wrote vectors_slice1.txt (%d lines), expected_slice1.txt (%d lines)"
          % (len(vec), len(exp)))


if __name__ == "__main__":
    main()

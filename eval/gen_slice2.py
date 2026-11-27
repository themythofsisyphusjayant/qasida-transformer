"""Slice 2 reference: grouped-query attention + shared-weight recurrent block.

Mirrors openmythos/openmythos/{attention.py: GroupedQueryAttention,
recurrent.py: RecurrentBlock/RecurrentStack} in float64 NumPy, with the
flat-params layout shared with the Qasida code (see src/attention_recurrent.fg).

Weights are (in_dim, out_dim) row-major, matching Qasida my_matvec
w[i * out_dim + j] (transpose of torch nn.Linear's (out, in)).
No KV cache: full-sequence forward, causal, start_pos 0, eval mode.

Writes eval/vectors_slice2.txt (inputs) and eval/expected_slice2.txt.
Test dims: d=8, heads=2, kv_heads=1, head_dim=4, d_ff=16, seq=4, n_rec=2.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(11)


def rmsnorm_row(x, w, eps=1e-5):
    return x * (1.0 / np.sqrt(np.mean(x ** 2) + eps)) * w


def rmsnorm_rows(x, w, eps=1e-5):
    return np.array([rmsnorm_row(r, w, eps) for r in x])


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


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def gqa_np(x, wq, wk, wv, wo, heads, kv_heads, theta=10000.0):
    seq, d = x.shape
    hd = d // heads
    q = (x @ wq).reshape(seq, heads, hd)
    k = (x @ wk).reshape(seq, kv_heads, hd)
    v = (x @ wv).reshape(seq, kv_heads, hd)
    for t in range(seq):
        for h in range(heads):
            q[t, h] = rope_vec(q[t, h], t, theta)
        for h in range(kv_heads):
            k[t, h] = rope_vec(k[t, h], t, theta)
    n_rep = heads // kv_heads
    k = np.repeat(k, n_rep, axis=1)
    v = np.repeat(v, n_rep, axis=1)
    out = np.zeros((seq, d))
    for t in range(seq):
        for h in range(heads):
            scores = np.array([np.dot(q[t, h], k[j, h]) / np.sqrt(hd)
                               for j in range(t + 1)])
            w = softmax(scores)
            y = sum(w[j] * v[j, h] for j in range(t + 1))
            out[t, h * hd:(h + 1) * hd] = y
    return out @ wo


def block_layout(d, heads, kv_heads, dff):
    hd = d // heads
    q_dim = heads * hd
    kv_dim = kv_heads * hd
    o, cur = {}, 0
    for name, n in (("attn_norm", d), ("wq", d * q_dim), ("wk", d * kv_dim),
                    ("wv", d * kv_dim), ("wo", q_dim * d), ("ffn_norm", d),
                    ("wg", d * dff), ("wu", d * dff), ("wd", dff * d)):
        o[name] = (cur, n)
        cur += n
    o["total"] = cur
    return o


def block_np(x, p, d, heads, kv_heads, dff, theta=10000.0):
    lay = block_layout(d, heads, kv_heads, dff)

    def sl(name):
        off, n = lay[name]
        return p[off:off + n]

    a = gqa_np(rmsnorm_rows(x, sl("attn_norm")), sl("wq").reshape(d, -1),
               sl("wk").reshape(d, -1), sl("wv").reshape(d, -1),
               sl("wo").reshape(d, -1), heads, kv_heads, theta)
    x = x + a
    h = rmsnorm_rows(x, sl("ffn_norm"))
    f = (silu(h @ sl("wg").reshape(d, dff)) * (h @ sl("wu").reshape(d, dff))
         ) @ sl("wd").reshape(dff, d)
    return x + f


def stack_np(x, p, d, heads, kv_heads, dff, n_rec, theta=10000.0):
    for _ in range(n_rec):
        x = block_np(x, p, d, heads, kv_heads, dff, theta)
    return x


def fmt(vals):
    return " ".join("%.10f" % v for v in np.asarray(vals).reshape(-1))


def fmt_full(vals):
    return " ".join("%.17g" % v for v in np.asarray(vals).reshape(-1))


def main():
    d, heads, kv_heads, dff, seq, n_rec = 8, 2, 1, 16, 4, 2
    lay = block_layout(d, heads, kv_heads, dff)
    vec, exp = [], []

    # GQA inputs
    gx = rng.normal(size=(seq, d))
    wq = 0.5 * rng.normal(size=(d, d))
    kv_dim = kv_heads * (d // heads)
    wk = 0.5 * rng.normal(size=(d, kv_dim))
    wv = 0.5 * rng.normal(size=(d, kv_dim))
    wo = 0.5 * rng.normal(size=(d, d))
    vec.append("GQA_X " + fmt(gx))
    vec.append("GQA_WQ " + fmt(wq))
    vec.append("GQA_WK " + fmt(wk))
    vec.append("GQA_WV " + fmt(wv))
    vec.append("GQA_WO " + fmt(wo))
    exp.append("GQA_Y " + fmt_full(gqa_np(gx, wq, wk, wv, wo, heads, kv_heads)))

    # One flat block-params array: norms ~1, linears 0.5*randn
    p = np.zeros(lay["total"])
    for name in ("attn_norm", "ffn_norm"):
        off, n = lay[name]
        p[off:off + n] = 1.0 + 0.1 * rng.normal(size=n)
    for name in ("wq", "wk", "wv", "wo", "wg", "wu", "wd"):
        off, n = lay[name]
        p[off:off + n] = 0.5 * rng.normal(size=n)
    bx = rng.normal(size=(seq, d))
    vec.append("BLOCK_P " + fmt(p))
    vec.append("BLOCK_X " + fmt(bx))
    exp.append("BLOCK_Y " + fmt_full(block_np(bx, p, d, heads, kv_heads, dff)))
    exp.append("STACK_Y " + fmt_full(stack_np(bx, p, d, heads, kv_heads, dff, n_rec)))

    with open(os.path.join(HERE, "vectors_slice2.txt"), "w") as f:
        f.write("\n".join(vec) + "\n")
    with open(os.path.join(HERE, "expected_slice2.txt"), "w") as f:
        f.write("\n".join(exp) + "\n")
    print("block params total:", lay["total"])
    print("wrote vectors_slice2.txt (%d lines), expected_slice2.txt (%d lines)"
          % (len(vec), len(exp)))


if __name__ == "__main__":
    main()

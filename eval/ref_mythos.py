"""Canonical NumPy reference for the OpenMythos forward pass (float64).

Mirrors openmythos/openmythos/{config,model,attention,embeddings,recurrent,
moe}.py. Torch cannot run here, so this NumPy reimplementation IS the
reference: the Qasida forward must match it. Weights are (in_dim, out_dim)
row-major, matching Qasida my_matvec w[i * out_dim + j] (transpose of torch
nn.Linear's (out, in)).

Config dict keys: vocab, d, heads, kv_heads, dff, n_rec, theta, eps.
Weights dict keys: embed (vocab, d), block (flat, my_block_layout),
coda_norm (d,). lm_head is TIED to the embedding table.
"""
import numpy as np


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


def block_np(x, p, d, heads, kv_heads, dff, theta=10000.0, eps=1e-5):
    lay = block_layout(d, heads, kv_heads, dff)

    def sl(name):
        off, n = lay[name]
        return p[off:off + n]

    a = gqa_np(rmsnorm_rows(x, sl("attn_norm"), eps),
               sl("wq").reshape(d, -1), sl("wk").reshape(d, -1),
               sl("wv").reshape(d, -1), sl("wo").reshape(d, -1),
               heads, kv_heads, theta)
    x = x + a
    h = rmsnorm_rows(x, sl("ffn_norm"), eps)
    f = (silu(h @ sl("wg").reshape(d, dff)) * (h @ sl("wu").reshape(d, dff))
         ) @ sl("wd").reshape(dff, d)
    return x + f


def stack_np(x, p, d, heads, kv_heads, dff, n_rec, theta=10000.0, eps=1e-5):
    for _ in range(n_rec):
        x = block_np(x, p, d, heads, kv_heads, dff, theta, eps)
    return x


def forward_np(ids, weights, cfg):
    """ids: (seq,) int array. Returns logits (seq, vocab)."""
    d = cfg["d"]
    x = weights["embed"][np.asarray(ids)]                       # prelude
    x = stack_np(x, weights["block"], d, cfg["heads"], cfg["kv_heads"],
                 cfg["dff"], cfg["n_rec"], cfg["theta"], cfg["eps"])
    x = rmsnorm_rows(x, weights["coda_norm"], cfg["eps"])       # coda
    return x @ weights["embed"].T                               # tied head


TINY_DEBUG = {"vocab": 512, "d": 64, "heads": 4, "kv_heads": 2,
              "dff": 128, "n_rec": 2, "theta": 10000.0, "eps": 1e-5}


def total_params(cfg):
    lay = block_layout(cfg["d"], cfg["heads"], cfg["kv_heads"], cfg["dff"])
    return cfg["vocab"] * cfg["d"] + lay["total"] + cfg["d"]

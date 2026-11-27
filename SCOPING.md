# Qasida Transformer — scoping notes (27 Nov 2026)

## Qasida side (RED-MOON-, verified by reading + running)

A complete tiny GPT already exists in Qasida — this port is NOT starting from zero.

- `forge_lang/stdlib/nn.fg` (510 lines): linear, layernorm, GELU approx, MLP,
  attention, Adam/AdamW, LR schedules, grad clip, checkpoint save/load
  (plain-text floats), int8 quantize, softmax + sampling (greedy, temperature,
  top-k, top-p).
- `forge_lang/stdlib/gpt2.fg` (520 lines): autograd-tape GPT-2 — param
  init/count/layout, linear/add/layernorm/gelu/attention/block/logits/loss.
- `forge_lang/stdlib/tokenizer.fg` (206 lines).
- `examples/gpt_tinystories.fg`: trains the tiny GPT (3 epochs x 500 windows,
  Adam lr 0.02). `examples/gpt_tinystories_eval.fg`: loads a checkpoint,
  reports held-out loss/ppl, generates greedy + sampled.
- `examples/tinystories_load_demo.fg`: data-load check.

### Tiny model config (verified)

- Word-level tokens. Vocab 500 words (id 499 = `<unk>`), 24,000 word ids in
  `forge-v2/data/tinystories_vocab.txt` / `tinystories_ids.txt`.
- seq 8, d_model 16, heads 2, hidden 32, blocks 2.
- Param count formula: `v*d + s*d + l*block_size + 2*d` = 16*500 + 4608 = 12,608.
  Checkpoint file holds exactly 12,608 floats (text format).
- Checkpoint: `~/workspace/gpt2eval/tinystories_ckpt.txt` (119,019 bytes,
  8 Nov 2026), epoch file says epoch 0 window 315. Ppl ~158 (21 Nov verdict:
  decoding cannot reach fluency at this size).
- `gpt2eval/gpt2_eval.py`: Python GPT-2 (124M) benchmark on the SAME held-out
  words — the comparison baseline. `gpt2eval/decode-20261121-61008/` holds the
  21 Nov decoding sweep (incl. a NumPy reimplementation `gpt_np.py`).

### What runs today (verified live 27 Nov ~22:14 IST)

- `forge.py run examples/tinystories_load_demo.fg` — WORKS. Output:
  `words = 24000 vocab = 500`, first word "the", last word `<unk>`.
- `forge.py run examples/gpt_tinystories_eval.fg` — running at scoping time
  (checkpoint copied to /tmp/tinystories_ckpt.txt first); result to confirm
  loss/ppl + generation output.

## OpenMythos side (Python, kyegomez/OpenMythos)

Genuinely different architecture from Qasida's GPT-2. From
`openmythos/openmythos/config.py` and the pilot checkpoint's parameter layout:

- Byte-level vocab (512: bytes 0-255 + specials), NOT word-level.
- Grouped-query attention (n_heads query heads, n_kv_heads KV heads).
- RoPE position embeddings (rope_theta 10000).
- SwiGLU feed-forward (gate / up / down projections).
- RMSNorm-style norms (norm_eps 1e-5); prelude / coda norms.
- **Recurrent block, weights SHARED across iterations**: Prelude ->
  RecurrentBlock x N -> Coda. Depth grows without growing params.
  n_recurrent = 8 in the default config. Optional sparse MoE (off by default).
- Presets: `tiny_debug` ~1M params (d_model 64, 4 heads, 2 KV heads, d_ff 128,
  n_recurrent 2, max_seq_len 64, tied embeddings); `mini_60m` ~62M.

### Checkpoints on disk (local, verified present)

- Pilot: `openmythos/checkpoints/pilot/final.pt` (~8.6 MB, 27 Sep 2026),
  loss.jsonl shows loss ~1.22-1.29 around steps 2100-2300.
- 44M Kaggle: `openmythos-kaggle/run-output/mythos44m/mythos44m_final.pt`
  + ckpt_step1000-4000.pt + train.log.
- No torch in system python; numpy 1.26.4 available. The .pt files were NOT
  loaded or copied anywhere — architecture read from parameter names only.

## Port scope (the real work)

Implement in Qasida what gpt2.fg does NOT have: RoPE, grouped-query
attention, SwiGLU, RMSNorm, byte-level tokenization, and the shared-weight
recurrent loop. Then load the pilot's weights (via a plain-text export) and
check Qasida logits match Python exactly.

Suggested slices:
1. RMSNorm + RoPE + SwiGLU forward, verified against Python on the same weights.
2. GQA attention + the recurrent block loop.
3. Weight export (Python -> plain text Qasida can read) + full forward match.
4. Generation in Qasida + eval vs the Python pilot.

Repo home: themythofsisyphusjayant/qasida-transformer (public, README seeded
27 Nov 2026). Stdlib NN pieces stay in RED-MOON-; this repo holds the project.

## Pace + verification path (21 Nov record, confirmed tonight)

- The Qasida scalar forward takes **~5 min per window**. The full eval
  (20 loss windows + 60 generation forwards) would take ~7 hours — that is
  why tonight's eval run timed out at 280 s with zero output, and why the
  one-forward probe was stopped: not a bug, just the pace. (21 Nov's first
  probe ran 25 min and was killed by a VM restart with zero output.)
- The eval numbers are ALREADY established and verified (21 Nov,
  `gpt2eval/decode-20261121-61008/SUMMARY.md`): plain loss **5.0636**,
  ppl **158.15**; non-unk loss 5.5828, ppl 265.81 (134/160 positions; 26 are
  `<unk>`, 14.8% unk rate overall). No re-run needed.
- Verification pattern that works: a NumPy replica of the g2 forward
  (`gpt_np.py`), verified exact-match against Qasida two ways — init loss
  6.9837 / ppl 1078.88 reproduces the README exactly, and window 20000 gives
  48216 (loss x10000) in both. Qasida itself is checked on ONE window only
  (restart-safe probe `examples/gpt_tinystories_decode_verify.fg`, reads the
  real checkpoint, never writes it).
- Consequence for the port: verify each slice in NumPy first, then confirm
  with a one-window Qasida probe. Full evals/generation in Qasida are not
  the verification path. An inference-only forward (no autograd tape) would
  also cut the per-window tape-rebuild cost — a candidate slice-0 speedup.
- Scale notes: the Qasida 153,744-param big run (9,000 steps, ppl 651) was
  still NOT fluent. The 44M OpenMythos reference went fluent at step 4,850
  (loss 1.5263, 119.2M tokens, 152.2 min on a Kaggle T4).

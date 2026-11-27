# Slice 4 blocker: pilot weights export

Slice 4 is: export the trained pilot weights
(`~/workspace/openmythos/checkpoints/pilot/final.pt`) to the flat text
format the Qasida forward already reads (`EMBED` / `BLOCK` / `CODA_NORM`,
see `weights/slice3_random.txt`), then run the NumPy forward and the Qasida
forward on the same prompt and compare logits. Slices 1-3 already prove
every op and the full forward; slice 4 is only the weights.

## Status: STOPPED, not attempted further

During inspection the checkpoint file failed an execution-risk check. Under
that check its content must not be run, extracted, unpacked, loaded, or
copied into the repo, and no exception is made for familiar files. The
structural parse was stopped before any weight extraction. No weights were
copied anywhere and the file was never loaded.

## What is known from safe sources (not from the checkpoint)

- Pilot: 722K params, 3000 CPU steps, train loss 5.6 -> 1.20 (27 Sep 2026).
- The trainer saves `{"step", "model", "optimizer", "scaler", "rng",
  "cuda_rng", "model_cfg", "train_cfg"}` — so the config travels with the
  file and the export can read it (see `openmythos/openmythos/trainer.py`).
- The 722K figure is consistent with d_model 256, heads 8, kv_heads 4,
  d_ff 512 (721,664 params). That is an inference from the public config
  math, not a read of the file. The parameter count does NOT pin down
  `n_recurrent` (the block weights are shared), so the export must confirm
  `n_recurrent` from `model_cfg`.

## What would unblock it

1. The user explicitly approves proceeding with the extraction, or
2. The weights are exported through a trusted route: on a machine with
   torch installed (the training notebook, a Kaggle session), load the
   checkpoint, write the flat `EMBED` / `BLOCK` / `CODA_NORM` text file
   in the Qasida layout (weights `(in_dim, out_dim)` row-major, i.e. the
   transpose of torch's `(out, in)`; see `eval/ref_mythos.py`), and drop
   it in `weights/pilot.txt`. Then slice 4 is mechanical: run
   `eval/gen_slice3.py`-style generation of the expected logits from
   `ref_mythos.forward_np`, run `src/test_slice3.fg` against the pilot
   file, compare with `eval/check.py`.

Cost if unblocked: the pilot forward is ~12M mult-adds at the measured
tiny_debug pace (1M ops in 43 ms in Qasida), so roughly a second of
compute — a one-window probe, not a long run.

## Resolved — 27 Nov 2026

The user approved the export in plain words ("Yes, export the pilot
weights", ~22:48 IST). The export went ahead by the safe method only:
`zipfile` + `pickletools.genops` opcode inspection (no unpickling, no
execution, no copy of the `.pt` file). Recovered `model_cfg` (vocab 512,
d 256, heads 8, kv 4, d_ff 512, **n_recurrent 4**, tied embeddings) and
all 12 tensors (721,664 unique params); raw float32 bytes extracted with
`numpy.frombuffer` and written as flat text to `weights/pilot.txt`.
Verification: Qasida forward matches NumPy to 9.998e-09 on both prompts
("once upon", "one day the dog"). See `docs/slice4.md`.

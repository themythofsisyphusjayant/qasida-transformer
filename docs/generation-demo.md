# Generation demo (slice 5) — NumPy, random weights

Greedy-decodes 12 tokens after the prompt `"once upon"` using the verified
`ref_mythos.forward_np` (slice 3). Run it with:

```
python3 eval/gen_demo.py
```

## Result (exact, re-runnable)

Prompt ids: `[111, 110, 99, 101, 32, 117, 112, 111, 110]` (`"once upon"`).
Every one of the 12 steps picks id `110` (`'n'`, logit ~3.3; runners-up
`142`, `467`, `119` at ~2.6-2.7):

```
once uponnnnnnnnnnnnn
```

Full ids: `[111, 110, 99, 101, 32, 117, 112, 111, 110, 110, 110, 110, 110,
110, 110, 110, 110, 110, 110]`

## What this proves, and what it does not

- Proves: the generate loop works end to end — forward, argmax the last
  position, append, repeat — on the verified forward.
- Does NOT prove fluency, and makes no such claim. The weights are the
  slice-3 RANDOM weights, so the model has no signal; greedy decode falls
  into a fixed point and repeats `'n'`. Real generation needs the trained
  pilot weights (slice 4, blocked — see `docs/slice4-blocker.md`).

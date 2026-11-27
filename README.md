# Qasida Transformer

A transformer language model implemented natively in **Qasida** — the programming
language built by Jayant Dubey — starting with the smallest TinyStories model
and verified against the Python reference.

## Goal

Prove that Qasida can run a real transformer: load real trained weights,
run the forward pass (embedding, attention, MLP, layer norm), and produce
the same logits as the Python model. Then scale up to the 44M TinyStories
model, where the text actually starts to read like English.

## Starting point

- **Model:** smallest TinyStories checkpoint, 12,608 parameters. Its job is
  to prove the port, not to be fluent — its perplexity is ~158, so it will
  not write good sentences yet. Fluency needs the 44M-class model.
- **Reference:** Python [OpenMythos](https://github.com/kyegomez/OpenMythos)
  (kyegomez/OpenMythos) trained on TinyStories.
- **Qasida pieces that already exist:** the neural-network library in the
  Qasida standard library (`nn.fg`, `gpt2.fg`, `tokenizer.fg` in RED-MOON-),
  plus the `gpt_tinystories.fg` example. This repo holds the project itself:
  the model code, the weight export, and the verification.

## Verification rule

Every step is checked against Python: the Qasida forward pass must match the
Python model's logits within float tolerance before the next step is built.
No step is called done on vibes.

## Planned layout

- `src/` — Qasida model code (forward pass, generation)
- `weights/` — exported weights in a plain text format Qasida can read
- `eval/` — checks that compare Qasida output against the Python reference
- `docs/` — model configs and notes

## Status

Started 27 November 2026. Scoping: pinning down the smallest model's exact
config and weights, and checking which transformer ops Qasida already has.

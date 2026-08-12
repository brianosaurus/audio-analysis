# Smoke-grid hypotheses (fixture, not a pre-registration)

This file exists so `--smoke` exercises the full hypothesis-binding and verdict
path (R-012, B-018) against the smoke grid. It is **not** a scientific
pre-registration; the real one is `HYPOTHESES.md` at the repository root.

A randomly-initialised tiny model on 48 seconds of audio produces meaningless
WERs, so every verdict here is expected to be `inconclusive` or arbitrary. What
the smoke chain checks is that effects resolve to real result keys, the
bootstrap runs, and the table is written — not that any prediction holds.

```yaml
- id: S-QTY-01
  axis: quantity
  effect: {kind: slope, axis: quantity, level: clean, test_set: mini-test-a}
  predicted_sign: negative
  prose: "Smoke fixture: the quantity series fits a power law across three hour levels."

- id: S-LN-01
  axis: label_noise
  effect:
    kind: delta
    a: {axis: label_noise, level: ln20, hours: 0.002}
    b: {axis: quantity, level: clean, hours: 0.002}
    test_set: mini-test-a
  predicted_sign: positive
  prose: "Smoke fixture: a label-noise cell contrasts against its clean control."

- id: S-AC-01
  axis: acoustic
  effect:
    kind: delta
    a: {axis: acoustic, level: snr5, hours: 0.002}
    b: {axis: quantity, level: clean, hours: 0.002}
    test_set: mini-stress-snr5
  predicted_sign: negative
  prose: "Smoke fixture: an acoustic cell contrasts on the stress set."

- id: S-DIV-01
  axis: diversity
  effect:
    kind: delta
    a: {axis: diversity, level: spk2, hours: 0.002}
    b: {axis: diversity, level: spk_all, hours: 0.002}
    test_set: mini-test-a
  predicted_sign: positive
  prose: "Smoke fixture: the diversity contrast resolves at a fixed hour budget."
```

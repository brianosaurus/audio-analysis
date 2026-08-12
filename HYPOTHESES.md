# Pre-registered hypotheses

These directional predictions are committed **before any result exists**
(I-004). Their blob hash is recorded in `experiments.yaml:hypotheses.blob_sha256`
and stamped into every result row as `hypotheses_hash`; `analyze` refuses to
produce a verdict table against rows carrying a different hash unless
`--post-hoc` is passed, which stamps every artifact (D-19, B-018, I-025).

**What this mechanism does and does not guarantee (RSK-16).** It guarantees that
a published analysis is bound to exactly one version of this file, and that any
later edit is loudly visible. It does *not* prove that these predictions were
authored before the results were seen — no purely local mechanism can. A
stronger claim would need an external timestamping authority, which is out of
scope.

## Verdict rule (D-06)

Each hypothesis names a target effect and a predicted sign. From the per-clip
results dataset, resampling clips within a test set and jointly across
replicates, `analyze` computes the effect and its 95 % bootstrap CI:

- **supported** — the CI excludes 0 and the sign matches the prediction;
- **refuted** — the CI excludes 0 with the opposite sign;
- **inconclusive** — the CI contains 0, or required runs are missing.

An effect whose magnitude is below 0.5 absolute WER points is additionally
flagged `negligible`, separating statistical from practical significance
without adding a fourth verdict.

Effects are stated in two forms:

- `slope` — the exponent *b* of the power law `WER = a·H^b` fitted across the
  hour levels of one series. A negative slope means WER falls as hours rise.
- `delta` — `WER(a) − WER(b)` in absolute WER points between two named cells.
  A positive delta means cell *a* is worse.

## Hypotheses

```yaml
- id: H-QTY-01
  axis: quantity
  effect: {kind: slope, axis: quantity, level: clean, test_set: test-clean}
  predicted_sign: negative
  prose: >
    More clean training audio lowers WER, and the relationship is close enough
    to a power law over 5-50 h that the fitted exponent is reliably negative.

- id: H-QTY-02
  axis: quantity
  effect: {kind: slope, axis: quantity, level: clean, test_set: test-other}
  predicted_sign: negative
  prose: >
    The same holds on the harder test-other split; the benefit of quantity is
    not an artefact of evaluating on matched-condition clean speech.

- id: H-LN-01
  axis: label_noise
  effect:
    kind: delta
    a: {axis: label_noise, level: ln20, hours: 25}
    b: {axis: quantity, level: clean, hours: 25}
    test_set: test-clean
  predicted_sign: positive
  prose: >
    Corrupting 20 % of training words raises WER relative to a clean pool of
    identical size and composition. This is the single most important
    prediction in the study: if it fails, the label-quality exchange rate is
    not measurable at this scale.

- id: H-LN-02
  axis: label_noise
  effect:
    kind: delta
    a: {axis: label_noise, level: ln05, hours: 25}
    b: {axis: quantity, level: clean, hours: 25}
    test_set: test-clean
  predicted_sign: positive
  prose: >
    Even a 5 % word-level corruption rate degrades WER measurably at 25 h. We
    expect this effect to be small and possibly flagged negligible.

- id: H-LN-03
  axis: label_noise
  effect: {kind: slope, axis: label_noise, level: ln20, test_set: test-clean}
  predicted_sign: negative
  prose: >
    Additional noisily-labelled hours still help: the 20 %-corruption series
    has a negative slope across 5, 10, and 25 h. Its magnitude relative to the
    clean slope is the quantity-for-quality exchange rate.

- id: H-AC-01
  axis: acoustic
  effect:
    kind: delta
    a: {axis: acoustic, level: snr5, hours: 25}
    b: {axis: quantity, level: clean, hours: 25}
    test_set: test-clean
  predicted_sign: positive
  prose: >
    Training on audio mixed to 5 dB SNR raises clean-speech WER relative to a
    clean pool of the same size.

- id: H-AC-02
  axis: acoustic
  effect:
    kind: delta
    a: {axis: acoustic, level: snr5, hours: 25}
    b: {axis: quantity, level: clean, hours: 25}
    test_set: stress-snr5
  predicted_sign: negative
  prose: >
    On the degraded stress set the sign reverses: training on noisy audio helps
    on noisy audio. If this is not observed, the acoustic axis is measuring
    capacity loss rather than domain match.

- id: H-AC-03
  axis: acoustic
  effect:
    kind: delta
    a: {axis: acoustic, level: mp3_32k, hours: 25}
    b: {axis: quantity, level: clean, hours: 25}
    test_set: test-clean
  predicted_sign: positive
  prose: >
    32 kbps MP3 transcoding degrades training data enough to raise WER. We
    expect a smaller effect than 5 dB SNR mixing and would not be surprised by
    a negligible flag.

- id: H-DIV-01
  axis: diversity
  effect:
    kind: delta
    a: {axis: diversity, level: spk10, hours: 4}
    b: {axis: diversity, level: spk_all, hours: 4}
    test_set: test-clean
  predicted_sign: positive
  prose: >
    At a fixed 4 h budget, drawing from 10 speakers yields worse WER than
    drawing from every available speaker: speaker diversity has value
    independent of quantity.
```

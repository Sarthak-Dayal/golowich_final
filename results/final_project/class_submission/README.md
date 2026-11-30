# Carrier asymmetry and gradient alignment in subliminal transfer

Seminar final project by Sarthak Dayal and Varun Ragunath.

- [Paper, 10 pages](subliminal-learning-paper.pdf)
- [Editable slides, with embedded ten-minute notes](subliminal-learning-talk.pptx)
- [Slides as PDF](subliminal-learning-talk.pdf)
- [Rehearsal script](speaker-notes.md)
- [Paper source](source/paper.md) and [slide source](source/talk.js)

[Detailed review notes](../review/REVIEW_NOTES.md) cover the experiment setups and figures. The current paper and talk include the November 30 classifier-to-pixel alignment result. The [results timeline](../../RESULTS_TIMELINE.md) links the complete set of studies.

## Main findings

The numerical table uses the reflection-sensitive contrast D = [g(original) − g(reflected)]/2. Each g is the opposed-teacher gap in relative occupancy, 100 × [P(nearest A) − P(nearest B)]/2. The independent training group is the unit of inference. The parentheses give across-group 95% intervals in percentage points.

| Same carrier banks | Mirrored shapes, 32 groups | Rotated triad, 32 groups |
| --- | ---: | ---: |
| Diffusion with matched carriers | +0.757 (0.605, 0.909) | +0.432 (0.353, 0.511) |
| Exact-likelihood affine coupling flow | −0.300 (−0.416, −0.184) | −0.220 (−0.338, −0.102) |
| Sliced Wasserstein on the same coupling base | −0.072 (−0.096, −0.047) | −0.080 (−0.123, −0.037) |

The two primary diffusion tests each give Holm-adjusted exact p = 9.31 × 10⁻¹⁰. All 32 contrasts in each geometry are positive. Reflection flips the sign of the original gap, and symmetric banks meet the prespecified ±0.20 pp equivalence criterion. All 64 groups completed. All actual training vectors were outside the RMS 0.60 target regions. The independent scoring pass checked all 14,680,064 saved draws.

Changing the loss made D more positive by +0.229 pp [0.130, 0.327] for mirrored shapes and +0.140 pp [0.050, 0.230] for the triad. The corresponding Holm-adjusted tests give p = 0.000110 and p = 0.00360. All 128 sample-loss recipe comparisons passed validity. The original likelihood triad had one flagged pair, which is included.

The exact diffusion-checkpoint replay kept the bank, pretrained weights, and sampler fixed. Straight-path flow-matching adaptation at 640 steps gave **+1.487 pp** for mirrored shapes and **+0.293 pp** for the triad. [Checkpoint replay](../../flow/nov30_checkpoint_replay/README.md)

The original pixel-generator experiment gave no detectable advantage from classifier-selected noise. In the deliberately calibrated 14 × 14 flow, the decoder-sign interaction from adapting on raw noise was **+17.67 pp** in the first 12 groups and **+16.85 pp [14.92, 18.79]** in 12 fresh groups. Rotating the allowed update by 90° at fixed banks and loss reduced the fresh interaction to **+0.014 pp**. On latents identified as digits in all four primary conditions, it was **+4.90 pp [3.48, 6.32]**. [Pixel-flow results and controls](../../flow/classifier_to_flow/diagnosis/README.md)

The SiT velocity study yielded **26/144 aligned, 0/144 shuffled, and 0/144 ordinary-teacher** exact detections at 3× with the first teacher pair. The aligned-minus-shuffled gap was +18.06 pp [8.44, 26.39] over image draws conditional on the three fitted groups. A second pair gave **7/48** aligned and zero in both controls. The finished-dog-image controls gave zero exact hits. One blinded AI rater scored the outputs. [Second teacher pair](../../flow/nov29_followup/README.md#a-new-sit-teacher-pair-reproduced-the-amplified-alignment-pattern)

## Evidence and reproduction

| Item | Record |
| --- | --- |
| Prospective numerical study | [Locked protocol](../../flow/prospective/PROTOCOL.md) · [Verified results and per-seed scores](../../flow/prospective/summary.json) |
| Same-base loss intervention | [Protocol](../../flow/prospective/OBJECTIVE_PROTOCOL.md) · [Matched results](../../flow/prospective/objective/summary.json) |
| Same-checkpoint adaptation | [Protocol and results](../../flow/nov30_checkpoint_replay/README.md) |
| Calibrated pixel flow | [Diagnostic report](../../flow/classifier_to_flow/diagnosis/README.md) · [Fresh cohort](../../flow/classifier_to_flow/diagnosis/semantic_replication_summary.json) |
| SiT alignment intervention | [Protocol](../../flow/prospective/SIT_PROTOCOL.md) · [Third-group recovery](../../flow/prospective/SIT_RECOVERY.md) · [Counts and paired analysis](../../flow/prospective/sit/summary.json) · [Locked visual labels](../../flow/prospective/sit/blind/marks.json) |
| Earlier evidence | [Flow and MNIST confirmation](../../flow/confirmation/REPORT.md) · [Geometric and visual follow-ups](../../flow/extension/REPORT.md) |

The numerical seed ranges are 1111–1142 for mirrored shapes and 1211–1242 for the triad. Each seed folder under [the study directory](../../flow/prospective/) contains the original donor rows, generated target draws, and per-arm ledger. Protocol and source hashes are preserved in that directory. From the repository root, this command recomputes the reported primary estimates and audits the saved arrays.

```sh
.venv/bin/python experiments/flow/prospective_summary.py --root results/flow/prospective
```

To rebuild from the bundled figures, run the following from this directory. The paper builder uses ReportLab, Liberation Serif, and Lato. The deck uses Lato. The build writes editable slides and the timed script. LibreOffice exports the slide PDF.

```sh
python3 source/build_paper.py subliminal-learning-paper.pdf
(cd source && npm ci && npm run build)
libreoffice --headless --convert-to pdf subliminal-learning-talk.pptx
```

The figures and study-data JSON can be regenerated with the repository’s Python environment. Use the repository root as the positional argument to [the figure builder](source/make_figures.py).

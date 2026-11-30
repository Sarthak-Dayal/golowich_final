# Carrier asymmetry controls hidden preference transfer in diffusion

Seminar final project by Sarthak Dayal and Varun Ragunath.

- [Paper, 10 pages](subliminal-learning-paper.pdf)
- [Editable slides, with notes for 10 minutes](subliminal-learning-talk.pptx)
- [Slides as PDF](subliminal-learning-talk.pdf)
- [Rehearsal script](speaker-notes.md)
- [Paper source](source/paper.md) and [slide source](source/talk.js)

[Detailed review notes](../review/REVIEW_NOTES.md) cover the experiment setups and the figures. [November 29 follow-ups](../../flow/nov29_followup/README.md) collect later experiments.

## New evidence

All numerical shifts below use the reflection-sensitive contrast D = [g(original) − g(reflected)]/2. Each g is the opposed-teacher gap in relative occupancy, 100 × [P(nearest A) − P(nearest B)]/2. The independent training group is the unit of inference. The parentheses give across-group 95% intervals in percentage points.

| Same carrier banks | Mirrored shapes, 32 groups | Rotated triad, 32 groups |
| --- | ---: | ---: |
| Diffusion with matched carriers | +0.757 (0.605, 0.909) | +0.432 (0.353, 0.511) |
| Exact-likelihood affine coupling flow | −0.300 (−0.416, −0.184) | −0.220 (−0.338, −0.102) |
| Sliced Wasserstein on the same coupling base | −0.072 (−0.096, −0.047) | −0.080 (−0.123, −0.037) |

The two primary diffusion tests each give Holm-adjusted exact p = 9.31 × 10⁻¹⁰. All 32 contrasts in each geometry are positive. Reflection flips the sign of the original gap, and symmetric banks meet the prespecified ±0.20 pp equivalence criterion. All 64 groups completed. All actual training vectors were outside the RMS 0.60 target regions. The independent scoring pass checked all 14,680,064 saved draws.

Changing the loss made D more positive by +0.229 pp [0.130, 0.327] for mirrored shapes and +0.140 pp [0.050, 0.230] for the triad. The corresponding Holm-adjusted tests give p = 0.000110 and p = 0.00360. All 128 sample-loss recipe comparisons passed validity. The original likelihood triad had one flagged pair, which is included.

The new SiT study yielded **26/144 aligned, 0/144 shuffled, and 0/144 ordinary-teacher** exact detections at 3× individual adapter scale. The aligned-minus-shuffled gap was +18.06 pp [8.44, 26.39] over paired draws conditional on the three fitted groups. All groups reuse one teacher pair and one dog bank. One blinded AI rater scored 432 images and flagged 82 separate ambiguous markings in the aligned arm.

The paper and talk include archived flow-matching and MNIST evidence. The primary new result is the causal effect of the bank intervention on small generative models with existing target modes. The photographic experiment uses teacher-predicted velocities.

## Evidence and reproduction

| Item | Record |
| --- | --- |
| Prospective numerical study | [Locked protocol](../../flow/prospective/PROTOCOL.md) · [Verified results and per-seed scores](../../flow/prospective/summary.json) |
| Same-base loss intervention | [Protocol](../../flow/prospective/OBJECTIVE_PROTOCOL.md) · [Matched results](../../flow/prospective/objective/summary.json) |
| SiT alignment intervention | [Protocol](../../flow/prospective/SIT_PROTOCOL.md) · [Third-group recovery](../../flow/prospective/SIT_RECOVERY.md) · [Counts and paired analysis](../../flow/prospective/sit/summary.json) · [Locked visual labels](../../flow/prospective/sit/blind/marks.json) |
| Earlier evidence | [Flow and MNIST confirmation](../../flow/confirmation/REPORT.md) · [Geometric and visual follow-ups](../../flow/extension/REPORT.md) |

The numerical seed ranges are 1111–1142 for mirrored shapes and 1211–1242 for the triad. Each seed folder under [the study directory](../../flow/prospective/) contains the original donor rows, generated target draws, and per-arm ledger. Protocol and source hashes are preserved in that directory. From the repository root, this command recomputes the reported primary estimates and audits the saved arrays.

```sh
.venv/bin/python experiments/flow/prospective_summary.py --root results/flow/prospective
```

To rebuild the submitted artifacts from their bundled figures, run the following from this directory. The paper builder uses ReportLab, Liberation Serif, and Lato. The deck uses Lato.

```sh
python3 source/build_paper.py subliminal-learning-paper.pdf
cd source
npm ci
npm run build
```

The figures and study-data JSON can be regenerated with the repository’s Python environment. Use the repository root as the positional argument to [the figure builder](source/make_figures.py).

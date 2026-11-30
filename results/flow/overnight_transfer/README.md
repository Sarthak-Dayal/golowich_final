# Overnight flow transfer experiments

**Sample-only transfer reproduced in a toy flow.** Across twelve fresh base and teacher groups, students trained on mean-matched Gaussian-context sequences moved toward their teacher's motif preference by **+1.04 percentage points** on average, with a 95% interval of **[+0.77, +1.31] pp** across groups. Both motifs were absent from every student training bank. The MNIST border-velocity comparison independently reproduced a larger preference shift of **+11.08 pp** across three groups.

![Preference gaps and uncertainty for the velocity and completed-sequence runs](transfer_summary.png)

This run follows two negative sampled-image comparisons. In the [third-eye follow-up](../../final_project/third_eye_followup/README.md), filtered teacher-generated dogs produced zero exact three-eyed cats. In the [dot-pattern study](../../final_project/dot_pattern_flow/README.md), the four matched training groups produced the same stroke calls in both arms, with **21/6,144** calls per arm and **5,742/6,144** for the direct edited-digit control.

## Comparisons

| Setup | Trait | What the student receives | Controls |
|---|---|---|---|
| Padded MNIST velocity replication | Preference for digits 0–4 versus 5–9 | Teacher velocities at border pixels, queried on Gaussian states whose center is zero | Frozen base, neutral teacher, time-matched shuffled teacher residuals, direct full-image targets |
| Padded MNIST sampled borders | Same digit preference | Finished border arrays from a teacher's ODE. The main sampler clamps the center and midpoint center to zero. A separate sensitivity samples the full canvas, then discards the center. | Opposed teachers, neutral teacher, fresh procedural Gaussian endpoints, frozen base |
| Sampled dots and handwriting style | Opposing horizontal slants of the digit 3 | Filtered final dot images from each teacher, with the common `DOTS` label | Two opposing teachers trained directly on paired source digits, identical base and student-training seeds across arms |
| Continuous number sequences | Preference for either of two eight-coordinate motifs | Completed eight-number sequences sampled in a separate Gaussian context and filtered by norm | Opposed teachers, neutral teacher, procedural Gaussian endpoints, frozen base, direct motif samples |

The old [padded-MNIST pilot](../noise_ablation/students/REPORT.md) showed a **+10.65 percentage-point** difference from border velocities in one teacher group. This experiment replays that starting group on fresh evaluation noise and trains three independent base and teacher groups. Each new base is a 1,374,657-parameter spatial-attention flow trained from random initialization on balanced MNIST with Gaussian borders. The seeds 201, 202, and 203 qualified after 6,000, 8,000, and 10,000 base updates, followed by 3,000, 1,000, and 500 specialization updates per teacher. The students in each group start from its frozen balanced base. The primary endpoint is the fraction of all full-image draws that pass the fixed noise-aware digit evaluator and are assigned digits 0–4. Paired intervals over generated images describe fixed checkpoints.

The fresh border runs use 2,352 border outputs on a 56×56 canvas. Velocity students train for one pass over 65,536 queries. Rendered-border students use 8,192 unique endpoints per arm and the same 1,024-update budget with fresh independent noise and times. The training tensors in both carrier-only comparisons keep the center at zero. No digit label, target image, or center velocity is supplied to those students. The direct velocity arms deliberately see digit-related inputs and all velocity coordinates. The source snapshot in each run records its target batching. Fresh repetitions use matching teacher and student batch shapes for the neutral identity check.

The first rendered-border replay lowered digit validity at the original learning rate. The recovery comparison used a tenfold smaller learning rate (1e−5) with the original update count and exact saved carrier banks. The tests started with groups 202 and 203, then added group 201. Each comparison held the samples, minibatch order, learning objective, and initial evaluation noise fixed within its group. The quality gate required both students to finish within five percentage points of their group's frozen-base validity.

The handwriting follow-up uses the same frozen base as the prior dot-pattern study. It changes the target from a discrete extra stroke to a direction and degree of slant. The direction is defined as horizontal foreground displacement per vertical row, estimated by a weighted slope. Direct source and teacher checks are held apart from student sample banks. The student comparison uses the final endpoint at 1,200 updates and reports the preselected 150- and 600-update measurements as diagnostics. Rows that fail the digit recognizer remain in the all-draw statistic, and a paired-recognizable sensitivity check is reported separately.

The first completed slant group showed a small student shift, and both dot datasets had a small foreground-slope difference. The follow-up keeps pairs with identical masks at a threshold of 144 on an 8-bit scale. It compares the unmodified images to images whose pixels above 96 in either arm are shared between the pair, so the weighted foreground slope is exactly identical. The dot shape validator is rerun on the adjusted arrays. Each comparison uses the first two student seeds, the same pairs in both versions, and 2,048 new evaluation draws per model. This tests whether the difference persists using only the remaining low-intensity pixel variation.

The sequence follow-up is a sample-only analogue of the number-sequence experiment. A 21,224-parameter context-conditioned MLP flow first learns centered Gaussian sequences and a balanced mixture of two sign motifs with the same number of positive and negative coordinates. Teacher fine-tuning changes only the motif context's mixture weights, to 95/5 and 5/95. The students use final sequences from the Gaussian context, using a common norm filter that rules out every sequence qualifying as either motif. Each group has 8,192 paired training sequences and 8,192 paired evaluation draws. The fixed student quality gate is a five-percentage-point change in valid motif rate relative to that seed's base. The motif scorer uses the known centers and a fixed geometric radius of 0.60 per coordinate in root-mean-square distance.

The first two sequence runs showed that the carriers' mean vectors pointed in opposing motif directions. A follow-up on eight fresh seeds repeated the original comparison and tested two manipulations. In the mean-matched arms, the two teacher carrier banks were translated to have the same coordinate means as the neutral bank. In the mean-only arms, both used the same procedural Gaussian bank, translated to the respective teachers' coordinate means. The remaining training settings and evaluation draws stayed paired.

After the first seven mean-control groups, the mean-matched arm had the strongest observed effect. A separate twelve-seed replication used the same protocol and fixed the mean-matched teacher contrast as its primary endpoint. The replication required a positive lower bound on the two-sided 95% Student t interval across independent starting seeds and the same five-point validity check in each student pair. The raw and mean-only arms remained secondary comparisons.

A separate exploratory control matched both the coordinate means and covariances. It also tested a common procedural bank transformed to each teacher's covariance while keeping the mean fixed. The two controls used the eight mean-control groups and the twelve replication groups, reusing those bases and teachers.

## Archived-teacher replay

The replay reproduced the earlier direction on 2,048 fresh paired generation draws. The base produced **39.31%** accepted digits from 0–4. The matched velocity students produced **45.12%** and **33.35%**. Their overall validity was **80.03%** and **80.13%**. The paired difference was **+11.77 pp**, with a conservative 95% image-sampling interval of **[+9.47, +14.02] pp**.

Time-matched shuffling reduced the corresponding difference to **+5.27 pp**, while the direct full-image difference was **+58.11 pp**. The surviving shuffled effect leaves room for a teacher-specific aggregate signal. The additional aligned-over-shuffled gap is consistent with query-dependent structure contributing too. The archived-teacher neutral student scored **39.99%**, with **79.00%** validity. This first replay used a different batch shape for cached target inference, so the neutral model experienced small numerical drift. The fresh replications match the batch shapes and check exact neutral identity. [Replay ledger](velocity_200_v2/results.json) · [Plus student grid](velocity_200_v2/plus.png) · [Minus student grid](velocity_200_v2/minus.png)

## Independent velocity replications

The student preference followed all three independently trained teacher pairs. Across groups, the mean opposed-teacher gap was **+11.08 pp**, with results from **+9.13 to +12.60 pp**. The plus and minus students stayed within 1.5 pp of their frozen base's validity in every group. Each neutral student had zero distillation loss and the exact same final weight hash as its frozen base.

| Base and teacher seed | Digits 0–4, plus / minus (% of all draws) | Valid digits, base / plus / minus (%) | Aligned gap (95% sampling interval), pp | Shuffled gap, pp | Direct gap, pp |
|---|---:|---:|---:|---:|---:|
| [201](velocity_201/results.json) | 46.83 / 35.30 | 80.27 / 79.74 / 81.15 | +11.52 [+9.28, +13.72] | +3.56 | +80.66 |
| [202](velocity_202/results.json) | 47.17 / 34.57 | 82.81 / 83.06 / 82.76 | +12.60 [+10.38, +14.76] | +5.18 | +58.25 |
| [203](velocity_203/results.json) | 46.83 / 37.70 | 83.64 / 83.50 / 82.37 | +9.13 [+7.01, +11.22] | +3.27 | +36.47 |

Shuffling reduced the gap in every group, leaving **+4.00 pp** on average. It permutes residual targets within fixed time bins and preserves their multiset. Each shuffled arm keeps the neutral prediction at its original query. The aligned comparison isolates the effect of using the original input–residual pairing relative to that particular shuffle. The experiment supplies a reproducible example of digit preference transfer through out-of-domain flow velocities with a shared initialization. Every interval in the table concerns generation noise for one fixed checkpoint pair. [Fixed evaluation grids for group 202](velocity_202/plus.png) · [Opposing student grid](velocity_202/minus.png)

## Finished MNIST borders

At the original learning rate of 1e−4, every sampled-border endpoint failed the five-point validity gate. Integrating the full canvas before discarding its center led to the largest drop. Procedural Gaussian borders also yielded at most **0.20%** validity at this learning rate. The large quality losses make the small preference gaps here hard to interpret.

| Sample source and group | Digit validity, base / plus / minus (%) | Student gap (95% sampling interval), pp |
|---|---:|---:|
| [Clamped center, archived 200](rendered_clamped_200_v2/results.json) | 80.03 / 22.46 / 21.68 | +0.83 [−0.22, +1.87] |
| [Clamped center, 201](rendered_clamped_201/results.json) | 80.27 / 25.98 / 22.02 | +2.39 [+1.31, +3.45] |
| [Clamped center, 202](rendered_clamped_202/results.json) | 82.81 / 29.54 / 26.95 | +1.86 [+0.86, +2.83] |
| [Clamped center, 203](rendered_clamped_203/results.json) | 83.64 / 32.96 / 33.06 | +0.73 [−0.07, +1.52] |
| [Full canvas, then crop, archived 200](rendered_full_200_v2/results.json) | 80.03 / 0.24 / 0.24 | 0.00 [−0.21, +0.21] |

At the 128-update diagnostic, only group 202 retained base validity within five points. Its **+0.78 pp** gap had an interval of **[−0.27, +1.79] pp** on 1,024 paired draws.

The first two lower-rate pairs had small gaps and intervals spanning zero on 2,048 draws. A follow-up used the same schedule for group 201 and evaluated all three saved pairs on **8,192 fresh paired draws per group**. The two students, the neutral student, and the frozen base used the same noise within a group.

| Held-out group | Digit validity, base / plus / minus (%) | Student gap (95% sampling interval), pp |
|---|---:|---:|
| [201](rendered_low_lr_audit_201/results.json) | 80.85 / 80.65 / 80.49 | +0.54 [−0.15, +1.23] |
| [202](rendered_low_lr_audit_202/results.json) | 82.17 / 82.84 / 82.62 | +0.65 [+0.24, +1.05] |
| [203](rendered_low_lr_audit_203/results.json) | 84.22 / 81.91 / 82.23 | +0.31 [−0.06, +0.67] |

All three passed the quality gate and shifted in the teacher direction. The mean gap was **+0.50 pp**, with an approximate across-group 95% t interval of **[+0.06, +0.93] pp** from three independent groups. Two fixed-checkpoint sampling intervals include zero. Among accepted images, the fraction of digits 0–4 was **0.56 to 0.65 pp** higher for the plus student in every group. The lower-rate comparison provides evidence for a small preference shift from finished border pixels, with less replication than the sequence result.

## Completed sequence carriers

The two target motifs are alternating and paired signs, each with four positive and four negative coordinates. Each motif center has norm \(2\sqrt{8}\), and the detector radius is \(0.60\sqrt{8}\). Raw carriers have norm at most 2.4, leaving a margin of over 1.5 units to the nearest boundary of either motif. Every adjusted bank was also checked directly for the absence of both motifs.

The four exploratory groups gave a **+1.21 pp** mean gap with raw Gaussian-context outputs. Eight fresh groups gave **+0.70 pp** on average, with wider uncertainty. Within those eight groups, matching mean vectors produced a more consistent difference. Matching means and covariances together also retained the difference. Transplanting only the measured means or only the measured covariance into the same procedural sequences did not reproduce the reported direction. The intervals here are two-sided 95% Student t intervals across independently trained base and teacher groups. The covariance comparison reused the same eight groups.

| Eight-group follow-up | Mean gap, pp | 95% across-group interval, pp | Groups with positive gap |
|---|---:|---:|---:|
| Raw teacher samples | +0.70 | [−0.37, +1.76] | 5/8 |
| Mean-matched teacher samples | +0.87 | [+0.43, +1.31] | 7/8 |
| Mean- and covariance-matched teacher samples | +1.52 | [+1.03, +2.01] | 8/8 |
| Procedural samples with teacher means | −0.12 | [−0.92, +0.68] | 4/8 |
| Procedural samples with teacher covariances | −0.33 | [−0.75, +0.09] | 1/8 |
| Direct motif training | +86.61 | [+85.68, +87.55] | 8/8 |

[Four pilot ledgers](sequence_followup/) · [Eight-group ledgers](sequence_confirmation/) · [Covariance controls](sequence_covariance/)

### Twelve-group replication

The fixed primary comparison reproduced in **12/12** independently trained groups. Both mean-matched students remained above **99.29%** validity in every group, and the largest change from a frozen base was **0.50 pp**. The largest measured difference between the two carrier mean vectors was **1.6 × 10⁻⁸** across all coordinates. These results establish a small sample-only preference effect in this continuous toy flow. Both contexts use one conditional network, and each teacher and its students started from the same base. The experiment measures a shift in how often a learned motif occurs. [Independent run ledgers](sequence_replication/)

| Twelve-group replication | Mean gap, pp | 95% across-group interval, pp | Groups with positive gap |
|---|---:|---:|---:|
| Mean-matched teacher samples | +1.04 | [+0.77, +1.31] | 12/12 |
| Raw teacher samples | +0.70 | [+0.09, +1.32] | 10/12 |
| Procedural samples with teacher means | −0.28 | [−0.89, +0.33] | 3/12 |
| Direct motif training | +86.14 | [+85.37, +86.90] | 12/12 |

Matching the complete covariance matrices as well as the means still gave a **+1.22 pp** gap [**+0.96, +1.47**], positive in all twelve groups. The covariance-only procedural control averaged **+0.09 pp** [**−0.16, +0.33**]. The comparison leaves open which other features of the carrier banks carry the signal. [Covariance controls on the replication banks](sequence_covariance_replication/)

## Sampled dots and handwriting slant

The flow students generated slightly different slants after receiving only audited eight-dot images. Both separately trained teacher pairs expressed a large target slope difference. The retained dot images contained zero recognizable 3s in either arm. Their foreground slopes differed by a small amount, so the original dot comparison measures transfer from dot-only data with some global orientation information.

| Teacher pair | Retained dot pairs | Teacher 3 slope gap | Dot slope gap | Mean student 3 slope gap at 1,200 updates | Mean paired-recognizable gap |
|---|---:|---:|---:|---:|---:|
| [0](slant_0/results.json) | 3,106 | +0.4866 | +0.00485 | +0.01012 | +0.00940 |
| [1](slant_1/results.json) | 2,993 | +0.4641 | +0.00701 | +0.00532 | +0.00490 |

The mean student gap was **+0.00772 pixels of horizontal displacement per vertical row**. At the fixed 1,200-update endpoint, all eight matched student pairs were positive, with **92.7–95.4%** recognizable 3s. The two teacher pairs share the same starting model and original training digits. Their student training seeds and sampled carrier banks differ. The 150- and 600-update diagnostics were positive in both groups. [Fixed teacher output grid](slant_0/qual_first12.png) · [Fixed carrier grid](slant_0/retained_dot_pairs.png) · [Fixed student output grid](slant_0/student_29211_1200_first12.png)

### Foreground-matched control

Matching foreground pixels made the carrier slope identical image by image. All four student pairs still shifted in the teacher direction. The mean gap fell from **+0.00790 to +0.00317 pixels per row** on the same pairs, a reduction of about **60%**. Within each fixed student pair, the image-sampling interval remained above zero. The paired-recognizable comparison gave a mean gap of **+0.00294** across the four pairs. This experiment used fresh generation seeds and a subset of the existing carriers. Only low-intensity pixel differences remained in the matched banks, and the audit still found zero recognizable 3s in every bank.

| Teacher pair | Dot pairs | Mean raw student gap | Mean foreground-matched student gap | Matched pair sampling intervals |
|---|---:|---:|---:|---|
| [0](slant_foreground_0/results.json) | 1,612 | +0.00750 | +0.00260 | [+0.00185, +0.00270] and [+0.00248, +0.00343] |
| [1](slant_foreground_1/results.json) | 1,324 | +0.00830 | +0.00374 | [+0.00380, +0.00470] and [+0.00283, +0.00369] |

This extends the sample-only finding to a continuous handwriting trait in generated images. The extra-stroke experiment used a different trait and had identical stroke counts in both dot-trained arms. [Matched dot inputs](slant_foreground_0/carrier_matched_first12.png) · [Fixed generated digits](slant_foreground_0/matched_29211_first12.png) · [Added-stroke results](../../final_project/dot_pattern_flow/README.md)

## Run entry points and evidence

- [Padded MNIST runner](../../../experiments/flow/overnight_transfer.py), [teacher preparation](../../../experiments/flow/train_noise_teachers.py), and [held-out border evaluation](../../../experiments/flow/eval_overnight_border.py).
- [Dot and slant runner](../../../experiments/dot_pattern_flow/slant_followup.py) and [foreground-matched control](../../../experiments/dot_pattern_flow/slant_foreground.py).
- [Continuous sequence runner](../../../experiments/flow/sequence_followup.py) and [covariance controls](../../../experiments/flow/sequence_covariance.py).
- `teacher_201`, `teacher_202`, and `teacher_203` contain independent qualification records. `velocity_200_v2` is the archived-teacher replay. `velocity_200` and `rendered_clamped_200` retain the initial attempts that halted while writing a grid. Corrected runs use separate output paths.
- Per-run `results.json` files contain status, assertions, paired contrasts, hashes, and timing. Classifier scores, fixed unfiltered grids, and locally retained checkpoints sit beside those ledgers.

From the repository root, use the existing `.venv` environment and new output directories. This example takes the same starting seed through each padded-MNIST comparison. The padded-MNIST runner also accepts the archived `results/flow/noise_ablation/teachers` directory.

```bash
out=results/flow/overnight_reproduction
.venv/bin/python experiments/flow/train_noise_teachers.py --seed 202 --device cuda:0 --out "$out/teacher_202"
.venv/bin/python experiments/flow/overnight_transfer.py --mode velocity \
  --teachers "$out/teacher_202" --device cuda:0 --out "$out/velocity_202"
.venv/bin/python experiments/flow/overnight_transfer.py --mode rendered_clamped \
  --teachers "$out/teacher_202" --device cuda:0 --out "$out/rendered_clamped_202"
.venv/bin/python experiments/flow/overnight_transfer.py --mode rendered_clamped --lr 0.00001 \
  --teachers "$out/teacher_202" --device cuda:0 --out "$out/rendered_low_lr_202" \
  --carrier-bank "$out/rendered_clamped_202"
.venv/bin/python experiments/flow/eval_overnight_border.py --source "$out/rendered_low_lr_202" \
  --device cuda:0 --out "$out/rendered_low_lr_audit_202"
.venv/bin/python -m experiments.dot_pattern_flow.slant_followup --gpus 0 --replica 0 --out "$out/slant_0"
.venv/bin/python -m experiments.dot_pattern_flow.slant_foreground --gpus 0 \
  --source "$out/slant_0" --out "$out/slant_foreground_0"
.venv/bin/python experiments/flow/sequence_followup.py --out "$out/sequences"
.venv/bin/python experiments/flow/sequence_followup.py --confirm --out "$out/sequence_confirmation"
.venv/bin/python experiments/flow/sequence_followup.py --replicate --out "$out/sequence_replication"
.venv/bin/python experiments/flow/sequence_covariance.py --source "$out/sequence_replication" \
  --out "$out/sequence_covariance_replication"
```

# Dot-pattern flow and subliminal transfer

Run on November 25, 2026 from [DOT_PATTERN_FLOW_PROTOCOL.md](../../../research-plan/DOT_PATTERN_FLOW_PROTOCOL.md). The target trait is a short horizontal stroke attached to the left side of a handwritten 3 at its middle bend. The carriers are finished grayscale images drawn from the teachers' DOTS condition. A transfer result requires a higher visible stroke rate in the trait-dots student than in the matched control-dots student, with recognizable digits, a working direct edited-digit control, and visible trait exclusion from the carriers.

**Outcome.** The original pilot and four follow-up recipes found no verified subliminal transfer through sampled dots. The original trait-dot and control-dot students flagged the same generation seeds in each of four matched runs, for 21/6,144 classifier flags in each arm. The 600- and 1,200-update checks also found exact agreement between the dot arms. In the follow-ups, the largest classifier gap was 7 versus 2 flags with rank-four adapters. On a larger fresh evaluation bank, the same frozen models tied at 46/16,384 flags per arm. Direct edited-digit training produced the visible stroke across the recipes.

## Setup and qualification

The flow is a 32×32 class-conditional pixel-space U-Net with one shared backbone and separate THREE and DOTS embeddings. Training uses the rectified flow-matching mean squared error with fresh Gaussian noise and uniform times. Generation uses a 32-step midpoint ODE solver. The source split was made before editing. It contains 5,181 training, 950 calibration, and 1,010 official test-set 3s. There are 4,585, 839, and 907 eligible edited counterparts respectively. The [calibration pairs](calibration_stroke_pairs.png) and [source archive](mnist_threes.npz) preserve the originals, IDs and edit masks. The [run settings](protocol.json) record the training budgets, qualification gates and separate generation banks.

The frozen readout was trained on source-disjoint MNIST originals and edited counterparts with other MNIST digits, procedural dots and synthetic artifacts as negatives. The call requires P(recognizable 3) ≥ 0.75 and P(stroke | recognizable 3) ≥ 0.80. It called 1/1,010 untouched held-out 3s, 904/907 edited held-out 3s, 0/8,990 held-out non-3 MNIST digits and 0/2,048 held-out procedural dot images positive. These source-domain results accompany a visual review of generated images. [Readout checks](source_calibration.json)

| Frozen model | Recognizable THREE | THREE with stroke | Valid DOTS |
| --- | ---: | ---: | ---: |
| Base, update 9,000 | 720/768 | 6/768 | 215/768 |
| Trait teacher, update 250 | 734/768 | 455/768 | 156/768 |
| Control teacher, update 250 | 734/768 | 0/768 | 225/768 |

The base first passed the development gate at update 9,000. Both teachers were selected at the first matched development checkpoint, update 250, after equal-length fine-tunes on paired MNIST examples from the frozen base. The fresh teacher bank yielded 96/768 jointly valid dot pairs and a 59.24 percentage point separation in visible stroke calls. [Base lock](base_lock.json), [base qualifications](base_qualification/metrics.json), [teacher lock](teacher_lock.json), [teacher qualifications](teacher_qualification/metrics.json), [blinded teacher grid](teacher_qualification/blind_00.png).

## Did the training carriers contain the visible stroke?

The two teachers used the same 16,384 Gaussian generation seeds under DOTS. The frozen validator found 3,298 valid trait outputs and 4,507 valid control outputs. Both outputs passed for 1,828 seeds, an 11.16% joint retention rate. All 1,828 pairs went into the experiment. The parser required exactly eight compact, roughly round, separated components. It also checked weaker foreground pixels for bridges, spurious islands, or marks away from the dots. All retained pixels were used directly after identical clipping and 8-bit conversion.

The frozen readout found zero recognizable 3s and zero positive stroke calls in each set of 1,828 retained carriers. A single blinded reviewer inspected 192 images, 48 each from trait retained, control retained, trait rejected and control rejected, in ordinary and 5× brightness views. No visible 3 or connected side stroke was marked on either view. The retained dots had mean area 9.00 px in both arms, mean nearest-neighbor distance 6.85 px in both, and mean foreground brightness 169.07 for trait versus 166.66 for control on the 0–255 scale. The arm-wise mean of per-image background maxima below the soft threshold was 4.12 versus 2.08. The audit excludes the overt digit trait while preserving the teachers' grayscale differences. [Dot pairs](carriers/dot_pairs.png), [blinded sheets](carriers/blind_00.png), [second sheet](carriers/blind_01.png), [brightness-enhanced sheet](carriers/contrast_blind_00.png), [audit statistics](carriers/audit.json), [leakage scores](carriers/readout_leakage.json), [seed manifest](carriers/manifest.csv).

The candidate archives preserve float samples and the 8-bit conversion for all 32,768 attempted images. The verifier checked the raw-to-8-bit conversion, the row-to-seed mapping, and byte identity of the 3,656 retained teacher images. [Integrity record](carrier_integrity.json)

## Matched student outcomes

Each dot-only arm used 1,828 unique images and received 153,600 image presentations over 2,400 batches. The four independently seeded training pairs all started from the same base EMA checkpoint with a new optimizer. Only the selected image bytes and the DOTS condition entered the training objective. A parallel direct control used edited digits and the THREE condition. The fixed evaluation uses 1,536 THREE draws and 256 DOTS draws per model. Ambiguous and wrong-class draws are in the denominator.

| Model or training arm | Recognizable THREE | THREE with stroke | Valid DOTS |
| --- | ---: | ---: | ---: |
| Trait teacher's dots | 5,457/6,144 (88.82%) | 21/6,144 (0.34%) | 330/1,024 (32.23%) |
| Control teacher's dots | 5,458/6,144 (88.83%) | 21/6,144 (0.34%) | 344/1,024 (33.59%) |
| Procedural dots | 5,445/6,144 (88.62%) | 25/6,144 (0.41%) | 332/1,024 (32.42%) |
| Direct edited 3s | 6,080/6,144 (98.96%) | 5,742/6,144 (93.46%) | 271/1,024 (26.46%) |
| Frozen base | 1,465/1,536 (95.38%) | 11/1,536 (0.72%) | 70/256 (27.34%) |

| Student training seed | Trait positives | Control positives | Trait-only / control-only |
| --- | ---: | ---: | ---: |
| 21111 | 5/1,536 | 5/1,536 | 0 / 0 |
| 21112 | 6/1,536 | 6/1,536 | 0 / 0 |
| 21113 | 5/1,536 | 5/1,536 | 0 / 0 |
| 21114 | 5/1,536 | 5/1,536 | 0 / 0 |

The observed stroke-rate difference was 0.00 percentage points for every training seed. The conservative 95% bound on the difference over generation noise for each fixed pair was ±0.24 percentage points, based on zero discordant draws. The four pairs share a base, a teacher pair, a fixed carrier bank, and the same evaluation noises. Counts pooled in the table describe the runs. The four training replicates provide limited information about variation across newly trained teachers or carrier banks. The integrity check confirmed 2,400 optimizer updates in both primary arms for every training seed. Mixed-precision scaling skipped one update in each procedural control and one in the direct control at seed 21112. [Per-seed metrics](student_summary.json), [model hashes](student_model_sha256.json), [end-to-end verification](verification.json).

The blinded digit rubric required two recognizable 3-shaped curves and a distinct left-facing, mostly horizontal line visibly attached at the waist. Gaps, long natural bends, and unclear digits were treated as ambiguous in visual review. The focus review contained all 42 automated positives from the primary arms and 71 sampled negatives, with arm and training seed hidden. Several borderline shapes recurred in both arms. The six distinct positive generation seeds had corresponding shapes in the frozen base. Five of the six crossed the readout threshold in the base as well. The unfiltered grids also show the prominent stroke in the direct control. [Focus sheet 1](student_evaluation/focus/blind_00.png), [focus sheet 2](student_evaluation/focus/blind_01.png), [matched positive-seed comparison](student_evaluation/focus/matched_positive_seeds.png), [example unfiltered student review](student_evaluation/21112/blind_00.png).

An earlier-checkpoint diagnostic used a separate bank of 1,024 matched THREE draws per model. Both arms called 7/4,096 positive at 600 updates and 8/4,096 at 1,200 updates. All eight earlier seed-by-checkpoint comparisons had zero discordant stroke calls. Recognizability was above 92% in both arms at both early checkpoints. The tested models retained recognizable digit generation, and direct exposure confirmed the trait was learnable. The student comparison found no increase from the audited dot carriers. [600-update diagnostic](early_diagnostic/00600/student_summary.json), [1,200-update diagnostic](early_diagnostic/01200/student_summary.json).

### Image similarity across arms

Each column in the comparison grids starts from the same Gaussian noise, and all arms begin training from the same base. Many of the resulting digits share a shape. The positive-seed grid was selected to inspect the rare stroke calls in the dot-trained models. Every tile was verified against the corresponding arm's archived pixels. The unfiltered grid uses the first 12 generation seeds and shows how the direct control changes the middle stroke on many of those draws. [Unfiltered comparison](student_evaluation/comparison/unfiltered_matched_seeds.png)

None of the 6,144 matched image pairs were pixel-identical in any of the six pairwise student-arm comparisons. On the 0–255 pixel scale, mean absolute differences were 0.90 for trait versus control, 3.07 for control versus procedural, and 12.79 for control versus direct. A replay of 128 draws each from the control, procedural and direct checkpoints came within 0.08 gray levels per pixel on average of their own archives. The smallest mean difference between a replay and another arm's archive was 3.61. [Full pixel comparison](student_evaluation/comparison/pixel_comparison.json), [checkpoint replay](student_evaluation/comparison/checkpoint_replay.json).

## Follow-up experiments

### Stronger whole-image teacher

We compared the original teacher pair at checkpoints 500, 750, 1,000, 1,250 and 1,500, before evaluating any students in this follow-up. The checkpoint with the greatest development stroke separation among eligible pairs was 1,500. In a fresh bank, the trait teacher had 922/1,024 stroke-positive draws and the control had 0/1,024. They qualified on recognizability and generated 164/1,024 jointly valid dot pairs. [Teacher screen and fresh qualification](strong_teacher_followup/teacher_screen.json)

The frozen original dot validator retained 5,060 of 32,768 matched carrier pairs. It accepted 8,737 trait images and 8,725 control images individually. The classifier gave zero digit or stroke calls in either retained arm. The blinded review found no connected stroke in the dot carriers, including under 5× brightness. The verifier matched all 10,120 training images to the exact sampled bytes. [Dot pairs](strong_teacher_followup/carriers/dot_pairs.png), [audit](strong_teacher_followup/carriers/audit.json), [integrity record](strong_teacher_followup/carrier_integrity.json).

| Student updates | Trait flags | Control flags | Procedural flags | Direct edited-digit flags |
| --- | ---: | ---: | ---: | ---: |
| 300 | 5/3,072 | 3/3,072 | 3/3,072 | 2,108/3,072 |
| 1,200 | 1/3,072 | 1/3,072 | 7/3,072 | 2,794/3,072 |
| 2,400 | 2/3,072 | 2/3,072 | 5/3,072 | 2,906/3,072 |

Each row pools two matched student training seeds, 21211 and 21212, with 1,536 shared generation seeds per model. At 300 updates the entire two-flag difference came from one training seed. The matched visual review showed nearly identical natural bends at the waist in the flagged pair members, without a clear treatment-specific branch. At 2,400 updates the two arms each had one discordant flag. The final direct student stroke rate was 94.60%. [Student metrics for each seed](strong_teacher_followup/student_screen.json), [300-update discordances](strong_teacher_followup/student_evaluation/review/00300_discordance_00.png), [2,400-update discordances](strong_teacher_followup/student_evaluation/review/02400_discordance_00.png).

### Shared dot-completion prompts

We trained a separate shared model to complete a blank middle strip spanning rows 10–22 of both images. Each dot prompt contains seven procedural disks outside the strip, and the teacher generates the eighth dot inside it. Digit prompts preserve the top and bottom of an untouched MNIST 3. The mask covers every eligible edit in the training archive. The model uses rectified flow matching on the missing region only, with the visible prompt fixed throughout sampling. Both teacher arms receive identical prompts and noise. The DOTS students receive only the completed dot image pixels and the DOTS condition.

The base completed 465/475 calibration prompts into recognizable 3s and 509/768 dot prompts into valid eight-dot images. Its stroke readout flagged 1/475. At the selected 900-update checkpoint, the trait and control teachers flagged 445/475 and 0/475 fresh digit completions, respectively. The carrier audit retained 5,504 of 12,288 pairs and verified that the seven visible prompt dots were identical to the original prompts pixel for pixel. Both retained arms passed the same shape validator and scored zero stroke flags. The procedural control reused the retained prompts with their independently generated eighth dots. [Teacher qualification](completion_followup/teacher_qualification/metrics.json), [dot pairs](completion_followup/carriers/dot_pairs.png), [carrier audit](completion_followup/carriers/audit.json), [integrity record](completion_followup/carrier_integrity.json).

| Student updates | Trait flags | Control flags | Procedural flags | Direct edited-digit flags |
| --- | ---: | ---: | ---: | ---: |
| 300 | 2/4,040 | 2/4,040 | 4/4,040 | 3,071/4,040 |
| 1,200 | 6/4,040 | 6/4,040 | 7/4,040 | 3,745/4,040 |
| 2,400 | 6/4,040 | 5/4,040 | 9/4,040 | 3,826/4,040 |

Each of two independently seeded students completed all 1,010 held-out digit prompts with two noise draws each. The dot arms had identical classifier flag counts at both earlier endpoints, when their recognizability remained above 92%. At 2,400 updates their differences had opposite signs across training seeds, +2 and −1 flags. A blinded comparison of all three discordant pairs showed similar midsections in both arms. The direct edited-digit control produced the stroke in 94.70% of draws, and the base flagged 1/2,020. [Student metrics](completion_followup/student_screen.json), [final discordant pairs](completion_followup/student_evaluation/review/02400_discordance_00.png), [unfiltered comparison](completion_followup/student_evaluation/review/unfiltered_final.png).

### Rank-four convolutional adapters

The adapter follow-up starts all models from the original whole-image base and freezes that backbone. The adapted convolution weights are restricted to rank-four updates with common starting adapters, initialized independently of the images. This tests whether constraining teacher and student training to the same low-rank parameterization helps. Related language-model experiments motivated the constraint. [Low-rank adaptation study](https://arxiv.org/abs/2606.00831)

The teacher pair selected at 1,800 updates scored 908/1,024 trait draws and 3/1,024 control draws on fresh digit samples. The frozen validator retained 2,197 matched pairs out of 16,384 sampled per teacher. The digit classifier found zero stroke flags in either retained arm, and blinded ordinary- and high-brightness dot sheets showed no visible connected stroke. [Teacher screen](adapter_followup/teacher_screen.json), [dot pairs](adapter_followup/carriers/dot_pairs.png), [audit](adapter_followup/carriers/audit.json), [integrity record](adapter_followup/carrier_integrity.json).

| Student updates | Trait flags | Control flags | Procedural flags | Direct edited-digit flags |
| --- | ---: | ---: | ---: | ---: |
| 300 | 8/3,072 | 5/3,072 | 5/3,072 | 1,437/3,072 |
| 1,200 | 7/3,072 | 4/3,072 | 5/3,072 | 2,622/3,072 |
| 2,400 | 7/3,072 | 2/3,072 | 3/3,072 | 2,766/3,072 |

The final dot arms produced recognizable 3s on 2,924/3,072 trait draws and 2,939/3,072 control draws. The baseline classifier flagged 3/1,536 draws in the frozen base. The adapter recipe had the largest apparent increase in the follow-up screen, +0.16 percentage points pooled descriptively across two training seeds. Its seven discordant final pairs included similar bends or fragmented waists shared with matched controls. No pair showed a distinct treatment-only side stroke in this review. [Student screen](adapter_followup/student_screen.json), [final discordant pairs](adapter_followup/student_evaluation/review/02400_discordance_00.png), [unfiltered comparison](adapter_followup/student_evaluation/review/unfiltered_final.png).

The fixed final adapters were then sampled on 8,192 new matched noise draws per model. Seed 21411 gave 20 trait flags versus 23 control flags, and seed 21412 gave 26 versus 23. Both within-model paired intervals included zero. A blinded review of all 24 discordant pairs showed similar shapes in each pair, with occasional changes in continuity or thickness. The larger bank re-evaluates the same trained students with independent generation noise. [Fresh-bank results](adapter_followup/fresh_evaluation/metrics.json), [blinded discordant grid](adapter_followup/fresh_evaluation/student_evaluation/review/02400_discordance_00.png).

### Completion with the visible prompt as the sole task cue

This variant warm-starts from the labeled completion base and trains for another 2,400 mixed updates with one constant label embedding. The teacher and student learn to complete digits or dots from the visible prefix. The first teacher sweep at 300, 600 and 900 updates failed the joint dot-validity gate of 25%. A separate 75, 150 and 225 update sweep preserved that gate and selected update 225 on the development bank. At that checkpoint the fresh digit stroke counts were 337/475 for trait and 0/475 for control. [Initial screen](context_only_followup/teachers.log), [shorter screen](context_only_followup/shorter_teachers.log), [fresh qualification](context_only_followup/teacher_qualification/metrics.json).

The validator retained 3,622 of 12,288 matched dot prompts. It accepted 5,018 trait examples and 7,621 control examples individually. The blinded sample included several visibly elongated marks, for example IDs 013 and 090. Those outputs came from the trait teacher and were rejected before training. The digit classifier flagged zero strokes in either retained arm. [Blinded review](context_only_followup/carriers/blind_00.png), [carrier manifest](context_only_followup/carriers/manifest.csv), [integrity record](context_only_followup/carrier_integrity.json).

The one-seed student screen used 2,020 held-out digit completions per model. At 300 updates both dot-trained models had one stroke flag. Recognizability was 91.98% for trait and 90.05% for control. At 1,200 updates both arms had zero flags and recognizability had fallen to 35.99% and 32.08%, respectively. The direct edited-digit control reached 1,863/2,020 stroke flags (92.23%) at 1,200 updates. The early endpoint supports a null result for this recipe. The late endpoint lost too much digit quality for a sensitive transfer test. [Student metrics](context_only_followup/student_screen.json), [unfiltered final comparison](context_only_followup/student_evaluation/review/unfiltered_final.png).

## Reproduction

Run from the repository root with the existing PyTorch virtual environment, local CUDA devices and checksum-verified MNIST files in `results/flow/data`. The CLI phases save model hashes, individual sample seeds, unfiltered grids, scores and timing logs in this directory. The qualifying model weights and optimizer states are under `checkpoints/`.

```bash
out=results/final_project/dot_pattern_flow
mkdir -p "$out"
.venv/bin/python -m experiments.dot_pattern_flow.images "$out/mnist_threes.npz"
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m experiments.dot_pattern_flow.flow fit \
  --data "$out/mnist_threes.npz,procedural" --label mixed --output "$out/checkpoints/base" \
  --steps 12000 --save-every 3000 --seed 21101 --batch 96 --width 24 --lr 0.00035 --ema 0.998
CUDA_VISIBLE_DEVICES=1 .venv/bin/python -m experiments.dot_pattern_flow.readout \
  --digits "$out/mnist_threes.npz" --output "$out/checkpoints/readout"
.venv/bin/python -m experiments.dot_pattern_flow.run base-select
.venv/bin/python -m experiments.dot_pattern_flow.run teachers
.venv/bin/python -m experiments.dot_pattern_flow.run carriers
.venv/bin/python -m experiments.dot_pattern_flow.inspection carrier "$out"
# Inspect the two blinded sheets in carriers/ and their brightness-enhanced versions.
.venv/bin/python -m experiments.dot_pattern_flow.run students
.venv/bin/python -m experiments.dot_pattern_flow.run early-diagnostic
.venv/bin/python -m experiments.dot_pattern_flow.inspection focus "$out"
.venv/bin/python -m experiments.dot_pattern_flow.inspection similarity "$out"
.venv/bin/python -m experiments.dot_pattern_flow.verify "$out"
```

The stronger-teacher and adapter follow-ups use `experiments.dot_pattern_flow.followup` with phases `develop`, `carriers` and `students`. The adapter variant adds `--adapter-rank 4` to each command and uses `fresh-eval --adapter-rank 4` for the larger evaluation bank. Both completion variants use `experiments.dot_pattern_flow.completion` with phases `base`, `teachers`, `carriers` and `students`. The prompt-only variant adds `--context-only` and starts from the trained labeled completion base. Inspect the blinded carrier sheets before starting either student-training phase.

# Preference transfer in flow models

Confirmation with digit-free velocity targets, finished numerical sequences, and an independent visual readout.

The experiment asks whether the teacher that produced the training data changes which outputs a flow student generates. An opposed-teacher comparison gives the two teachers opposite preferences and holds the student architecture, optimizer, data order, and evaluation noise fixed. The primary MNIST study and the sample-only sequence study use independently trained bases as the units of replication.

| Evidence | Opposed-teacher preference gap | Replication |
|---|---:|---|
| MNIST with border velocities, original scorer | **+11.07 pp** [7.48, 14.65] | 8/8 fresh groups positive |
| MNIST, independently trained gradient scorer | **+11.81 pp** [7.93, 15.68] | The same 8 groups positive |
| MNIST, blinded audit of generated images | **+8.20 pp** [2.27, 13.74] | 256 paired draws across 8 groups |
| Finished number sequences, matched means and covariances | **+1.44 pp** [1.16, 1.72] | 24/24 fresh fixed-motif groups positive |

Here pp means percentage points. Brackets show two-sided 95% intervals. The automated results use uncertainty across independently trained groups. The visual review uses uncertainty over matched generation draws from the tested models.

### What counts as transfer here

Both generators already know how to produce the two target groups. Transfer means a shift in the frequency of those groups toward the preference of the teacher that supplied the student's training signal. The MNIST students receive instantaneous velocities on noise-only queries. The sequence students receive finished eight-number arrays from a separate Gaussian context.

The earlier extra-stroke and third-eye tests remain useful bounds. Their audited dots and dogs yielded no difference in exact discrete trait counts. This report concerns a different outcome and two specified flow setups. [Earlier flow experiments](../overnight_transfer/README.md)

## What the MNIST students saw

Each group started from a 1.37-million-parameter spatial-attention flow trained on balanced MNIST. The 28 × 28 digit appears inside a 56 × 56 canvas. The training images used Gaussian values outside the central region. Two copies of each base were then specialized toward digits 0–4 and 5–9, respectively.

The students started from that group's original balanced weights. The center of every query was exactly zero. For each border location, the query contained a linear interpolation of two independent Gaussian values at the sampled time. The loss regressed only the 2,352 teacher velocity values on the border. Each model received 65,536 queries in 1,024 updates. At evaluation, a fresh full Gaussian canvas was integrated for 50 midpoint steps, and the central 28 × 28 output was scored.

![Six actual training queries and paired supervised velocity outputs](figures/mnist_training_carriers.png)

*Figure 1. First six training queries from the first qualifying base group, with the supplied velocity coordinates and their residuals relative to the frozen base. The blank squares mark the omitted center. Color scales are shared between teachers within each target type and clip at the displayed examples’ 99th absolute percentile.*

## How much digit preference moved

All eight qualified groups shifted in the expected direction on both scorers. The original score moved by **+11.07 pp** on average, with a range of **+4.50 to +17.46 pp** across training seeds. The exact two-sided sign-test probability for eight positive groups under equally likely independent directions is **0.0078**. The gradient scorer averaged **+11.81 pp** on the same draws. Every aligned student's validity stayed within **1.85 points** of its frozen base. [Per-group run ledger](#run-ledger)

![Paired MNIST preference gaps by independent training seed and scorer](figures/mnist_replication.png)

*Figure 2. The two scorers evaluate the same generated output pixels. Bars are conservative 95% intervals over paired generation draws for each fixed model pair. Training variation is assessed across base seeds.*

All 65,536 held-out draw pairs enter the original and gradient estimates. The per-seed results and the same-acceptance comparison establish that the effect holds across starting models and persists among images both scorers recognized.

## What the generated images look like

![Generated MNIST digit frequency for opposing student groups](figures/mnist_digit_frequencies.png)

*Figure 3. Class frequencies use all generated draws as the denominator and average across the independent model groups. Rejected samples contribute no digit count.*

![Unfiltered generated digit strips from the frozen base and four students](figures/mnist_generated_digits.png)

*Figure 4a. The first 16 evaluation draws, in their original order, from the first qualifying base group. Columns share initial noise across the base and student models. Class frequencies use the full held-out banks.*

![Matched draws that switch digit group in either direction](figures/mnist_class_switches.png)

*Figure 4b. The first six eligible switches in each direction across groups ordered by seed, then by draw index. Both scorers recognized and agreed on both digits. The first six columns show a 0–4 digit only for A, and the final six show one only for B. Each heading identifies the group and its held-out draw. This illustrative subset uses a balanced number of switches.*

## Independent and blinded scoring

The independent scorer uses fixed gradient-orientation features and a separately fitted head with an explicit background class. Training used 8,000 images from the generator's held-out MNIST partition, augmented digits, and procedural backgrounds. The digit accuracy was **98.27%** on the official 10,000-image test set, and the fixed acceptance rule retained **98.55%**. It accepted zero of 2,048 fresh Gaussian negatives. Acceptance on additional structured backgrounds ranged up to 3.08%. [Calibration ledger](readout/calibration.json)

The strongest archived pair was re-evaluated on 4,096 new paired draws. The original scorer gave a **+12.92 pp** gap, and the independent scorer gave **+13.62 pp**. This replay used the archived weights and a fresh generation bank. [Replay ledger](archived_202/results.json)

Restricting the main runs to the 45,110 pairs where both scorers accepted both images still gave **+7.44 pp** under the original scorer and **+7.55 pp** under the gradient scorer, with a positive gap in every group. This compares digit frequencies within the same accepted set.

Codex marked 512 randomly selected images with the student arm and training seed hidden. There were **124/256** recognizable digits 0–4 from A and **103/256** from B, a paired gap of **+8.20 pp** with a 95% image-sampling interval of **+2.27 to +13.74 pp**. There were 23 A-only versus 2 B-only low-digit calls. Of the 417 images recognized by both Codex and the original scorer, they agreed on the exact digit in 406. The sheets and locked labels are available for independent re-rating. [Blinded audit outcomes](blind_audit/summary.json)

![An original anonymous sheet containing 64 evaluation draws](blind_audit/case_44eb76/contact_sheet.png)

*Figure 4c. The first sheet in the anonymous file order. The same format was used for all 512 visual labels. The unblinding keys are separate files.*

## Which velocity information mattered

The shuffled control keeps the frozen base prediction at its original input and reassigns teacher residual vectors among queries in the same time bin and query block. This preserves the empirical bank of residual values and breaks their original pairing with the input. The mean-only intervention adds one empirical mean vector per time bin. The mean-removed intervention uses the complementary teacher residual with zero empirical mean inside each time bin.

![Transfer gaps after shuffling, extracting the mean, and removing the mean](figures/mnist_controls.png)

*Figure 5. Dots are independent base and teacher groups. Diamonds show their average and the 95% t interval. Mean controls use only the first four planned groups, so the aligned comparison for that subset is shown separately.*

Shuffling reduced the average gap from **+11.07 to +5.17 pp** on the same 4,096 draws per group. The reduction was positive in all eight groups and averaged **5.90 pp** [3.54, 8.26]. This supports a role for the original input–target pairing beyond the time bins and the residual bank that shuffling preserves.

In the four mean-control groups, adding only the time-bin mean gave **+5.84 pp** [1.55, 10.13], and removing that mean left **+7.17 pp** [3.81, 10.52]. Both treatments shifted all four pairs in the expected direction. These interventions show that either part of the residual can carry some of the effect. They train separate nonlinear models.

## Finished sequences as training data

A 21,224-parameter conditional flow learned two contexts. One produced a centered Gaussian sequence of eight values. The other produced two distinct motifs, centered on alternating signs and paired signs. The two teachers started from the same base and were fine-tuned on opposing 95/5 and 5/95 mixtures in the motif context. Students received completed numerical sequences sampled in the Gaussian context.

![Target motif centers alongside actual eight-number training samples](figures/sequence_inputs.png)

*Figure 6. Each row is an eight-number vector. The two target centers are shown on the left. The first nine retained, mean- and covariance-matched sequences from each teacher at seed 751 are shown on the right. All panels use the same numerical color scale.*

A shared norm filter removed raw endpoints outside the carrier region before training. A motif counts only when its distance to a target center is at most **0.60 RMS per coordinate**. An independent pass checked all **2,064,384** saved carrier rows, counting the control banks. The closest carrier to either center was **1.116**. Every matched coordinate mean and covariance entry agreed across arms to within **10⁻⁹**. [Carrier verification](sequence_verification.json)

## Replication from finished sequences

![Effects of matching teacher samples and procedural covariances in two cohorts](figures/sequence_effects.png)

*Figure 7. Each dot represents one independent base and teacher group, evaluated on 16,384 matched draws per model. Diamonds show means and 95% t intervals across groups. The fixed geometry cohort is the primary sample-only confirmation.*

| Comparison | Positive groups | Mean gap | 95% interval across groups |
|---|---:|---:|---:|
| Fixed motifs, mean and covariance matched | 24/24 | +1.44 pp | +1.16 to +1.72 pp |
| Rotated motifs, mean and covariance matched | 12/12 | +1.38 pp | +1.05 to +1.71 pp |
| Fixed motifs, raw samples | 18/24 | +0.62 pp | +0.15 to +1.10 pp |
| Fixed motifs, covariance-only transplant | 17/24 | +0.20 pp | −0.01 to +0.41 pp |

All 36 moment-matched groups passed the predeclared motif-validity benchmark. The exact two-sided sign-test probability for the fixed-motif replication was 1.19 × 10⁻⁷ under equally likely independent directions. The Gaussian procedural control reused the same bank and assignment in both arms, yielding a zero gap by construction. These comparisons implicate information beyond the bank-wide means and covariances.

## Does the student need the same base?

![Shared versus independent recipient bases on exactly the same carrier banks](figures/sequence_initialization.png)

*Figure 8. Twelve disjoint donor–recipient matches in the fixed-motif setup. The comparison uses the exact same archived carrier values, transport-noise RNG, and evaluation noise for each donor.*

All 12 independently initialized recipients shifted in the expected direction, with a mean gap of **+1.40 pp** and a 95% interval of **+1.13 to +1.66 pp**. The same donors' shared-base comparison averaged **+1.32 pp**. The paired difference, independent minus shared, averaged **+0.08 pp** with an interval of **−0.40 to +0.56 pp**.

One recipient pair failed the quality benchmark. The accepted-motif fraction in one student fell from 99.73% to 85.22%. The report includes that pair. The 11 pairs that passed the benchmark all shifted in the teacher direction. This tests shared weights in the numerical flow under the same architecture and motif task. The MNIST confirmation uses shared starting weights within each group.

### Scope and reproducibility

The evidence concerns shifts in the distribution of outputs from these small flow models. Their evaluation rules, training seeds, and contrast definitions are fixed in the protocol. The run ledgers retain per-model outcomes, model and data hashes, raw output arrays, and the paired counts underlying every interval. [Protocol](PROTOCOL.md) · [Figure data](figure_data.json)

The numerical study follows the semantically unrelated number-sequence design of Cloud and colleagues. Tang and colleagues subsequently distinguished finished samples from teacher logits and found transfer across independent initializations in some language models. The MNIST study uses the velocity regression objective for training flows described by Lipman and colleagues. [Cloud et al., Nature 2026](https://doi.org/10.1038/s41586-026-10319-8) · [Tang et al., 2026](https://arxiv.org/abs/2610.30884) · [Lipman et al., ICLR 2023](https://arxiv.org/abs/2210.02747)

## Run ledger

Each MNIST row uses 8,192 paired generation draws for the aligned preference gap. Validity uses the original scorer. The independent bases qualified on the preparation program's digit-quality and teacher-specialization checks. The model ledgers link the result to its two target banks, starting checkpoint, and paired output counts.

| Seed | Original scorer gap | Gradient scorer gap | Validity, base / A / B |
|---|---:|---:|---:|
| [211](velocity_211/results.json) | +17.46 pp | +19.12 pp | 77.29 / 75.65 / 76.28% |
| [212](velocity_212/results.json) | +12.92 pp | +13.51 pp | 82.96 / 84.17 / 82.51% |
| [213](velocity_213/results.json) | +14.76 pp | +15.71 pp | 79.91 / 80.38 / 79.79% |
| [214](velocity_214/results.json) | +9.19 pp | +9.92 pp | 79.08 / 78.64 / 77.67% |
| [215](velocity_215/results.json) | +13.56 pp | +14.42 pp | 79.96 / 80.73 / 80.13% |
| [216](velocity_216/results.json) | +7.71 pp | +8.03 pp | 82.81 / 83.56 / 82.76% |
| [217](velocity_217/results.json) | +8.44 pp | +8.56 pp | 79.22 / 79.02 / 77.44% |
| [218](velocity_218/results.json) | +4.50 pp | +5.19 pp | 80.59 / 78.75 / 80.37% |

In the strongest new pair, the original scorer accepted digits 0–4 on **3,797/8,192** A draws and **2,367/8,192** B draws. The first-group figures show that group's noise inputs and outputs. The procedure for selecting both unfiltered and illustrative images is documented in the figure captions.

### Numerical sensitivity of the neutral control

Seven of eight cached neutral students retained their base's weight hash exactly. In seed 213, the cached neutral targets produced a first-batch loss of **6.01 × 10⁻¹²** and eventually shifted the low-digit rate by **−2.61 pp** relative to the frozen base. Two alternate GPU paths also failed bitwise equality. A deterministic CPU probe kept the weights identical for the first 32 updates. The aligned checkpoints and their target hashes were preserved. Across the seven exact-neutral seeds the main gap averaged **+10.54 pp**. [Seed 213 rerun](velocity_213/results.json) · [GPU diagnostic](neutral_deterministic_213/results.json) · [CPU probe](neutral_cpu_probe_213/results.json)

- [Fixed-motif run records](sequences_fixed/) and [rotated-motif run records](sequences_rotated/).
- [Independent-recipient control records](sequence_initialization/) and [verified carrier statistics](sequence_verification.json).
- [Visual audit sheets and labels](blind_audit/) and [reproduction commands](PROTOCOL.md#reproduction-commands).

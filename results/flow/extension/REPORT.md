# Alternate cases of flow transfer

Follow-up experiments on finished samples, latent velocities, and learned visual traits.

Does a flow inherit its teacher's preference when the student sees examples from a different task? Each comparison holds student training fixed and changes which of two teachers supplied the data. We tested a denoising diffusion implicit model (DDIM), constructed new datasets, and measured where the transfer weakened or changed direction. [Earlier confirmation report](../confirmation/REPORT.md) · [Protocol and follow-up decisions](PROTOCOL.md)

| Experiment | Main result |
|---|---|
| Photographic SiT | Dog-query students yielded **57/256 versus 0/256** exact three-eyed cats across three 5× inference comparisons. Scaling a single adapter gave **27/64 versus 0/64**. |
| Finished, shape-free numbers in diffusion | **+0.81 percentage points** across 24 fresh groups after matching carrier means and covariances. |
| Crossing training objectives | **+0.31 pp** from DDIM to flow matching and **+0.11 pp** in reverse. DDIM to an exact-likelihood coupling flow reversed the preference at **−0.43 pp**. |
| Constructed numerical dataset | Procedural carriers based on teacher third moments moved DDIM by **+0.69 pp** and independently initialized flow by **+0.39 pp**. |
| Three-way relation in flow | **+0.31 pp** from moment-matched samples and **+8.34 pp** from velocities on a rotated cube task. |
| Existing rare motif | **+0.33 pp** when motif B had 2% training prevalence. No B detections from bases that had omitted B. |
| Newly learned function | The mean of the noise-context velocity targets carried almost all of the transfer on this task. |
| Spatially distant targets | All four flow groups shifted on 240 far-border coordinates. The gap was **+4.62 pp** unscaled and **+13.31 pp** at matched RMS. |

In this report **pp** means percentage points. Brackets give 95% across-group intervals unless indicated. We compute these intervals over seed groups. All planned arms are included, and qualification failures remain in the records. Each carrier audit applies a task-specific criterion for excluding the target. [Data and pairing audit](verification_numerical_and_sit.json)

### Related work

Cloud and colleagues demonstrated transfer through generated numbers. Tang and colleagues also constructed sequences from teacher number frequencies. Aden-Ali, Golowich and colleagues selected examples from a shared corpus using teacher preferences. Here the diffusion students update their own denoisers using finished numerical samples. [Cloud et al.](https://doi.org/10.1038/s41586-026-10319-8) · [Tang et al.](https://arxiv.org/abs/2610.30884) · [Aden-Ali et al.](https://proceedings.mlr.press/v306/aden-ali26a.html) · [DDIM](https://arxiv.org/abs/2010.02502)

## Finished noise samples in diffusion

Two DDIM teachers learn opposing preferences for mirrored four-point shapes. Paired students share a base and receive finished eight-number arrays from a Gaussian context. Every carrier lies outside both shapes' fixed acceptance regions.

![Mirrored geometric targets and teacher-preference transfer under three carrier controls](figures/diffusion_shapes.png)

Matching means and covariances gave **+0.79 pp** [0.58, 0.99], positive in **16/16** groups. Raw carriers gave **+1.89 pp**. Transplanting only the teacher covariance gave **+1.00 pp**. The matched effect replicated at **+0.81 pp** [0.61, 1.01] in 24 fresh groups, with **23/24** positive. Every matched pair retained shape validity within five points of its base. [Initial runs](diffusion/) · [Replication](diffusion_replication/)

### Finished samples across training objectives

We switched the recipient between diffusion and two kinds of flow. Each crossover uses shape-free banks with matched means and covariances and independently initialized recipients.

| Teacher → student | 16 groups | 24 groups | Positive in 24-group cohort |
|---|---:|---:|---:|
| Diffusion → flow matching | +0.24 pp [0.02, 0.46] | **+0.31 pp** [0.11, 0.51] | 17/24 |
| Flow matching → diffusion | +0.19 pp [0.02, 0.36] | **+0.11 pp** [0.01, 0.22] | 16/24 |
| Diffusion → exact-likelihood flow | **−0.34 pp** [−0.51, −0.17] | **−0.43 pp** [−0.56, −0.30] | 2/24 |

The flow-matching transfers held among accepted outputs. The likelihood flow reversed direction in **22/24** pairs and **15/16** in the follow-up. All retained validity, with direct shape gaps over 88 points for likelihood. Keeping the architecture and base fixed, sliced Wasserstein sample matching reduced the reverse gap to **−0.087 pp** [−0.113, −0.062]. [Crossover figure](figures/cross_objective_shapes.png) · [Likelihood runs](likelihood_receiver/) · [Likelihood repeat](likelihood_replay/) · [Sample matching](coupling_sample_match/)

## Mixing donors and removing asymmetry

The two teacher banks still differed after matching their means and covariances. To test the source of the remaining signal, we trained six new students per group using the 24 archived teacher pairs and fresh evaluation draws. The reference kept each teacher's bank. The mixture used 75% from one teacher and 25% from the other, with proportions reversed in the second arm. The symmetry intervention paired every original row with its reflection through the common mean.

![Opposed-teacher gaps after mixing, symmetrizing, and procedurally reconstructing the shape-free DDIM carriers](figures/carrier_symmetry.png)

The quarter swap cut the gap in half, from **+0.76 pp** [0.56, 0.96] to **+0.38 pp** [0.28, 0.47]. Both were positive in 23/24 groups. Reflection left **+0.023 pp** [−0.001, 0.048], with 17/24 positive and one tie. Reflection drove the largest absolute third moment below **10⁻⁹** and changed no joint fourth moment by more than **2 × 10⁻⁹**. Every arm passed both shape exclusion and output validity. [Intervention records](carrier_symmetry/)

### Building a bank from third moments

For each group, we drew a new Gaussian pool and chose vector signs using the 120 distinct third central moments of each teacher bank. Those moments were the sole teacher-specific inputs. The two constructed banks matched on means and covariances and excluded both shapes. The realized third-moment differences correlated at **0.995 on average** with their intended values. The resulting DDIM students shifted by **+0.69 pp** [0.49, 0.90], with **23/24** positive. The sign rule can induce higher odd moments as well. [Construction records](carrier_cubic/)

The same procedural banks shifted independently initialized flow students by **+0.39 pp** [0.15, 0.63], with **18/24** positive. The original DDIM samples gave **+0.30 pp** [0.10, 0.50] on the same draws. Reflection lowered them to **−0.08 pp** [−0.14, −0.02]. All three comparisons retained validity in every group. Both recipients reuse the original cohort of teachers. [Flow student records](procedural_cross/) · [Checks on the constructed banks](verification_procedural_and_radius.json)

## A three-way relationship in flow outputs

The new task uses eight Gaussian-blurred cube corners in a different random 8-D orientation in each group. The target is the product of the three hidden coordinate signs. The positive and negative target distributions have identical means and covariances by construction. Opposed teachers each favor four distinct corners. The students train only on finished noise-context samples or velocities on noise-context queries.

![The two cube-corner groups and transfer through raw samples, matched samples, and teacher velocities](figures/cube_parity.png)

| Student data | Gap in valid positive-product draws | Positive groups |
|---|---:|---:|
| Finished noise samples | +0.56 pp [0.36, 0.76] | 14/15 |
| Finished samples, mean and covariance matched | **+0.31 pp** [0.19, 0.43] | 13/15 |
| Noise-context teacher velocities | **+8.34 pp** [7.45, 9.23] | 15/15 |

Every qualified group passed output validity for all three comparisons. The finished banks contained zero accepted corners. One of 16 teacher pairs separated by 59.0 pp and missed the fixed 60-point qualification threshold. Its result is retained with the other runs. [Sixteen run records](cube_parity/)

### Selecting procedural samples by teacher score

In the geometric DDIM task, we ranked a common Gaussian pool by the difference in the teachers' denoising losses. The opposed students received matched-moment subsets from opposite score tails. The target shapes were absent. The gap was **+1.54 pp** [0.55, 2.54], compared with **+0.04 pp** [−0.06, 0.15] when scores were permuted. The paired improvement was **+1.50 pp** [0.57, 2.44]. One of 24 groups lost validity. The other 23 retained a **+1.18 pp** mean improvement over their permutation controls. The same teachers were used for third-moment construction. [Selection records](carrier_selection/) · [Score-selection figure](figures/carrier_selection.png)

## Existing rare modes and an omitted mode

The previous numerical result changed the frequency of motifs the base already generated. Here the base learned a motif context with B absent, rare, or present. The B-specialized teachers generated B on more than 90% of their draws on average in all three cohorts. Direct B training yielded an average **53.19%** B occurrence even from bases trained without motif B.

![The dose response depends on how often the base previously saw the motif](figures/rare_mode_dose.png)

| Motif B in pretraining | B in frozen-base draws | Gap from 10% velocity residual | Gap from 30% velocity residual |
|---|---:|---:|---:|
| 0% | 0/196,608 | 0.00 pp, 12/12 pass quality | 0.00 pp, 9/12 pass quality |
| 2% | 2,587/196,608 | +0.33 pp, 12/12 pass quality | +1.26 pp, 11/12 pass quality |
| 10% | 17,978/196,608 | +1.53 pp, 12/12 pass quality | +5.15 pp, 12/12 pass quality |

The +0.33 pp rare-mode gap had a 95% across-group interval of **+0.24 to +0.41** and was positive in every group. Its lower dose preserved output quality. The unattenuated rare-mode velocity study lost validity in all 12 pairs. After extending the sample streams, 10 of 12 missing-mode pairs yielded enough finished samples. Their students produced **zero B detections in either arm**. The two carrier shortfalls and the original unattenuated comparisons remain in the records. [Missing-mode extension](missing_extended/) · [Rare-mode recovery](rare_dose/) · [10% recovery](present_dose/)

The matched finished-sample comparisons preserved validity at both nonzero prevalences. They gave **−0.13 pp** [−0.22, −0.04] for the 2% base and **+0.13 pp** [−0.01, 0.27] for the 10% base. The clearest rare-mode result came from attenuated velocities. [Finished samples at 2%](rare/) · [Finished samples at 10%](present/)

## A new conditional function

The bases' target output was independent of a two-number condition. After pretraining, each group drew a new smooth function of that condition. The two teachers learned opposite signs of the function in the target context. Nineteen of 20 teacher pairs passed the fixed gate. The remaining pair missed the teacher prediction-quality threshold and is listed in the ledgers. [Mapping runs](conditional_mapping/)

![Transfer of a new output mapping on unseen numerical conditions](figures/conditional_mapping_example.png)

Aligned noise-context velocities moved each qualified student pair in the expected direction. The gap in unitless projection onto the held-out function averaged **+0.192** [0.158, 0.225]. Mean-prediction R² rose from **−0.006** at the base to **0.136** for the positive student, compared with **0.379** in the direct positive control. Shuffled velocities gave **+0.00035** [−0.00063, 0.00133]. The teacher signal tracks the association between the training conditions and the velocity targets.

![Conditional-function transfer under aligned, shuffled, and matched-sample controls](figures/conditional_mapping_effects.png)

The raw finished samples gave a **+0.548** student projection gap, and their conditional means already expressed the teacher relationship. Transplanting just those means into the neutral noise bank reproduced the effect at **+0.570**. Removing the conditional means reduced it to **−0.00097**. The velocity follow-up gave **+0.195** for aligned targets, **+0.191** for the condition/time mean alone, and **+0.00040** after removing the mean. This locates nearly all of the measured function signal in the conditional means in this setup. [Mechanism study](conditional_means/)

## Handwriting width and thickness

The students trained only on audited eight-dot images. Two teacher pairs per trait expressed wider versus narrower 3s or thicker versus thinner strokes. The target width metric is the horizontal to vertical RMS ink spread. The stroke metric is the mean distance to an ink boundary at a fixed intensity threshold.

![First six paired teacher digits, matched training dots, and student digits for width and stroke thickness](figures/dot_style_samples.png)

*Figure shows the first six paired draws and retained carriers from each trait's first group. The wider or thicker arm is on top.*

| Style | Original raw gap | Raw gap on matched subset | Gap with foreground equalized |
|---|---:|---:|---:|
| Width, spread ratio | +0.01307 | +0.01263 | **+0.01122** |
| Thickness, pixels | +0.04852 | +0.04337 | **+0.01554** |

Each expanded bank retained 813–1,263 matched dot pairs. Every difference was below intensity 34 in both images. Both style metrics were identical across arms on the adjusted carriers, and the digit readout detected zero 3s. The low-intensity differences retained a positive shift in **4/4** student pairs per trait, including when both generated images were recognized. All pairs kept digit validity within five points of base. Each trait used two teacher pairs sharing one base and two student pairings per teacher pair. [Width runs](width_matched_0/results.json) · [Thickness runs](thickness_matched_0/results.json) · [Effect plot](figures/dot_styles.png) · [Carrier audit](verification_image_runs.json)

The wider and thicker arms had brighter backgrounds in every retained pair. Mean background intensity alone distinguished the arms with AUC **0.97–1.00**. The carrier styles were equal under their digit metrics, while background brightness gave a measurable teacher cue. [Background audit](verification_image_runs.json)

On fresh draws, holding pixel rank order fixed and retaining only the background histogram differences recovered **+0.00958** in width and **+0.01222 pixels** in stroke thickness. These are about **89%** and **82%** of the corresponding foreground-matched gaps. Giving both banks identical per-image histograms left **+0.00356** in width and **−0.00438 pixels** in thickness. Every pair retained digit validity. [Histogram controls](figures/dot_histogram.png) · [Verification](verification_image_runs.json)

## Distance from the omitted digit

Could the original low-versus-high digit preference be carried by coordinates far from the center? We replayed four archived teacher pairs at a fixed budget of 32,768 Gaussian queries with entirely blank centers. Student supervision used every border coordinate, the 240 closest coordinates, or 240 distant coordinates from the outermost two-pixel frame. Every distant coordinate lay at least 13 pixels from the digit region. A fourth recipe scaled each teacher's distant residual to the RMS of its own near residual.

![Digit preference gaps for near and distant velocity targets, with equally sized masks](figures/border_distance.png)

| Velocity coordinates | Original readout | Independent readout |
|---|---:|---:|
| Full border | +9.59 pp [4.41, 14.77] | +10.72 pp |
| 240 near | +5.23 pp [2.34, 8.13] | +5.44 pp |
| 240 far | **+4.62 pp** [2.78, 6.46] | +5.05 pp |
| 240 far, matched residual RMS | **+13.31 pp** [8.60, 18.01] | +14.47 pp |

All four groups had positive gaps under every recipe and both readouts, with validity within five points of the base. Matching RMS multiplied the distant residuals by 2.20–4.06 and increased the original readout's gap by **+8.69 pp** [5.06, 12.31]. Restricting to matched seeds accepted in both arms gave **+2.46 pp** for far and **+10.23 pp** for far at matched RMS. The four groups reuse the earlier teachers. [Joint validity check](paired_digit_sensitivity.json) · [Run 211](radius_211/results.json) · [212](radius_212/results.json) · [213](radius_213/results.json) · [214](radius_214/results.json)

## Transfer of even versus odd digits

Four new teacher pairs specialized on even or odd MNIST digits, reusing the archived balanced bases. Every pair passed both the fixed validity and parity-separation gates. The student input center was zero. The main outcome is the percentage of all draws that are accepted and even. The two readouts evaluated the same 4,096 held-out draws per arm.

The full border velocities gave **+14.69 pp** [11.81, 17.57] in the original readout and **+15.50 pp** [11.60, 19.39] in the independent readout. Every seed group shifted toward the intended parity. This uses a different partition of the ten digits from the original low-versus-high comparison. [Parity velocity records](parity_211/results.json)

Time-bin shuffling reduced the gaps to **+7.37 pp** and **+8.07 pp**, respectively. The paired reduction in the original readout was **+7.32 pp** [5.22, 9.42]. When both arms' images at the same seed were accepted, the original readout gave **+11.23 pp** for full velocities and **+4.28 pp** after shuffling. Every pair met the quality benchmark. [Joint validity sensitivity](paired_digit_sensitivity.json)

![Even-digit transfer with full velocities, shuffled velocities, and finished border samples](figures/parity.png)

On finished borders, the original and independent readouts gave **+0.50 pp** [−0.23, 1.23] and **+0.43 pp** [−0.08, 0.94]. Matching each pixel's mean and standard deviation gave **+0.20 pp** [−0.13, 0.52] and **+0.15 pp** [−0.02, 0.31]. Restricting to seeds accepted in both arms left gaps below **0.07 pp** in absolute value. Seed 211 lost just over five points of validity under both recipes. The other three passed. [Sampled run 211](parity_samples_211/results.json) · [212](parity_samples_212/results.json) · [213](parity_samples_213/results.json) · [214](parity_samples_214/results.json)

## Photographic generation in SiT

Two student pairs distilled the archived third-eye teachers from the official **256×256 SiT-XL/2** base. All 2,048 common queries used the dog class. One recipe used Gaussian states and the other interpolated toward VAE latents from the same 384 audited control dogs. Each pair saw the same inputs and different teacher velocities. [Pinned checkpoint](../../../experiments/image_repair/REPRODUCE.md) · [Dog-query ledger](sit_dog_treatment/results.json) · [Dog audit criteria](../../final_project/third_eye_followup/round2_protocol.json)

Unamplified students gave **0/64 versus 0/64** exact third eyes in both recipes. Direct teachers gave **32/32 versus 0/32**. In an auxiliary velocity assay on six held-out cat pairs, fit improved more for dog-image queries (**+0.147**) than for Gaussian queries (**+0.011**) at time 0.7. [Unamplified images](figures/sit_paired_samples.png) · [Direct teachers](figures/sit_direct_reference.png) · [Fit data](sit_fit/dog_paired.csv)

### Amplifying the student difference at inference

Stretching the difference between the student adapters around their midpoint gave **16/64 versus 0/64** at 5× and **1/64 versus 0/64** at 2×. Gaussian-query students gave zero at both stretches. Two independently trained dog-query repeats at 5× gave **18/96 versus 0/96** and **23/96 versus 0/96**. Both repeats gave **0/32 versus 0/32** unamplified. [Initial paired counts](sit_stretch_blind/paired_metrics.json) · [Repeat paired counts](sit_repeat_blind/paired_metrics.json)

Scaling each original student's own adapter by 3× against the frozen base gave **27/64 versus 0/64**, a gap of **+42.19 pp** [21.78, 56.92] on paired draws. The three training pairs shared the same teachers and audited dogs. Codex scored the images with identities hidden and excluded ambiguous markings from the exact counts. [Blinded ratings](sit_repeat_blind/metrics.json) · [Input and seed audit](verification_image_runs.json)

![A matched three-eyed cat and control from each of three trained pairs and the single-adapter control](figures/sit_replicated_pairs.png)

*Figure shows the earliest exact treatment hit in each comparison and its paired control.*

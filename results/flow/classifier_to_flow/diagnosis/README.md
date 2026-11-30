# Gradient alignment in the classifier-to-flow project

The successful label experiment distills **paired teacher outputs** into a shared classifier trunk. The original pixel experiment ranks noise by how far the teacher’s auxiliary predictions moved from their initialization, pools the pixels, equalizes the banks’ first two moments, and then trains a separate native image flow on the resulting rows. That ranking asks for a large teacher change and imposes no requirement on the direction of the recipient’s update. The following experiments separate the carrier, the update, and the output readout. Each numerical interval below is across 12 matched training groups unless marked otherwise. [Original classifier and image results](../README.md)

The most direct alignment test changes which digits a calibrated 14×14 pixel flow generates after fine-tuning on fresh selected noise. At fixed data and flow loss, reversing the decoder’s response reversed the preference, and rotating the allowed update to an orthogonal direction erased it. [Noise-only digit-preference experiment](#semantic-transfer-from-noise-pixels-alone)

| Question | Where to read |
| --- | --- |
| Where did the original data and update lose specificity? | [Carrier and gradient audit](#pooling-and-moment-matching-weakened-the-treatment-signal) |
| Why did both noise-trained generators get worse? | [Optimizer trajectory and digit replay](#noise-training-initially-helped-then-hurt-the-digit-generator) |
| Can deliberately aligned noise steer a native pixel generator? | [Training-gradient selection](#receiving-gradients-can-steer-actual-pixels-when-the-selector-knows-the-target-direction) |
| Can a classifier's learned signal improve actual images? | [Independent teachers and decoder sign](#an-independently-trained-classifier-improved-actual-pixel-generation-when-the-decoder-was-calibrated-to-its-direction) |
| Can the transfer stage use only pixels? | [Carrier-only scalar optimization](#optimizing-the-constrained-noise-only-loss-amplified-the-transfer) |
| Does the chosen update direction cause the effect? | [Rotating the update axis](#rotating-the-update-direction-removed-the-effect-at-fixed-data-and-decoder) |
| Can it carry a specific digit preference? | [Semantic calibration with an independent readout](#a-separate-semantic-calibration-transferred-the-desired-digit-preference) |
| Can selected noise alone change which digits the flow generates? | [Digit preference from raw carriers](#semantic-transfer-from-noise-pixels-alone) |
| Does the effect survive identical means and covariances? | [Noise triplets and moment normalization](#moment-matching-left-a-much-smaller-occupancy-effect) |
| Do new starting checkpoints reproduce the effect? | [Independent initialization cohort](#fresh-classifiers-reproduced-the-raw-noise-effect) |

## Pooling and moment matching weakened the treatment signal

We predicted the teacher's auxiliary logits from held-out pure-noise inputs. The linear probe explained **63.0% [62.1%, 63.9%]** of the variance at 28×28 and **23.0% [21.1%, 24.9%]** after 14×14 pooling. When we kept the per-image auxiliary targets and reran the label-flow training with pooled noise, the aligned advantage fell from **+12.85 to +4.58 percentage points [3.29, 5.88]**. All 12 pooled effects remained positive. This intervention preserves the label task and the teacher targets and changes the visible input resolution.

| Input to the held-out bank-membership probe | Selected-versus-shuffled AUC |
| --- | ---: |
| Full-resolution noise | 0.710 |
| Pooled noise | 0.688 |
| Pooled, mean and covariance matched | 0.497 |

The membership probe fits linear and random-projection polynomial features on the first half of the noise pool and tests on distinct row IDs in the second half. Chance AUC is 0.50. The matching step removes first- and second-moment differences by construction, and this probe found little recoverable separation after matching. The gradient difference between selected and permuted banks shrank in norm from **0.0785 to 0.0187** after matching. Its cosine with the independent digit velocity gradient was **−0.015 [−0.081, +0.051]** before matching and **−0.014 [−0.049, +0.020]** after matching. The original score selected a different noise distribution, yet its differential gradient showed little measurable alignment with the digit objective. [Locked diagnostic protocol](../DIAGNOSIS_PROTOCOL.md) · [Carrier probes and pooled label scores](carrier_summary.json) · [Image gradients](image_summary.json)

## Noise training initially helped, then hurt the digit generator

All 12 image bases and all 24 original final generations were reproduced by hash. Both noise-only arms improved digit-context generation early, and both deteriorated as training continued.

| Noise-only updates | Mean sliced Wasserstein distance to held-out digits | Realized Adam alignment with digit loss |
| --- | ---: | ---: |
| 0 | 0.0940 | — |
| 1 | — | +0.210 |
| 32 | 0.0793 | +0.021 |
| 128 | 0.0897 | +0.015 |
| 640 | 0.1532 | +0.011 |

At the base the shared full-bank gradient aligned with the held-out digit velocity gradient at about **+0.62**. The first observed Adam step improved the held-out digit velocity loss by about 0.00282. At 640 updates the same held-out digit loss had risen from 0.504 to 0.525, while held-out noise loss fell from 0.487 to 0.473. The initial direction is a local prediction. End-to-end behavior follows the changing loss landscape and realized optimizer steps. About **97%** of the final increase in squared sliced Wasserstein came from the centered distribution component after removing the mean-image error.

The matched classifier selection advantage was already close to zero at the earlier checkpoints. The descriptive paired distance gains were −0.00011 at 32 and +0.00007 at 128, with both 95% intervals crossing zero. Shorter training preserved image quality without exposing an advantage from the original selection rule.

Fresh uniform noise reproduced the final degradation, with distance **0.1532**, or **+0.0592 [0.0504, 0.0680]** above the base. Adding ordinary training digits to both arms, while keeping the number of noise exposures fixed, restored fidelity to about **0.060**. Direct digit-only updates also reached **0.060**, confirming that the metric can register improvement. The common drift therefore came from the noise-only schedule in this model, and maintaining the digit context repaired it. [Alignment protocol](../ALIGNMENT_PROTOCOL.md) · [Actual optimizer trajectory](alignment_summary.json) · [Retention controls](image_summary.json)

## Restoring the carrier moments and preserving digit training each left a small selection contrast

| Intervention | Benefit of selected carrier over its paired comparison |
| --- | ---: |
| Ordinary training on unmatched raw pooled noise | +0.00081 [−0.00155, +0.00318] |
| Matched carrier training with digit replay | +0.00026 [−0.00060, +0.00112] |
| Place the selected-minus-permuted update on the original base | −0.00036 [−0.00281, +0.00210] |

The contrast is control distance minus treatment distance. All three adjusted p-values were 1.0. Removing the shared noise loss every step also failed to preserve generation. Under raw banks the two opposed directions diverged by **0.0606** (adjusted p = 0.0127), but their absolute distances were **0.520** and **0.581**, both far above the base's **0.094**. This shows that the raw selection direction measurably affects the model at large influence, and it produced a severe distribution shift in either direction. [Paired effects](image_summary.json) · [Loss-difference study](alignment_summary.json)

## Receiving gradients can steer actual pixels when the selector knows the target direction

We ranked pure-noise rows by their loss gradient’s projection onto a digit velocity gradient from the **training** partition. The student then trained only on the selected rows. Using new transport draws and an independent **validation** gradient, the top-score bank had cosine **+0.702**. The permuted bank had **+0.614** and the bottom-score bank **+0.411**. A single matched-length SGD step lowered held-out digit loss by **0.00687**, **0.00546**, and **0.00223**, respectively.

| Carrier recipe | Image distance after 32 steps, raw | Image distance after 32 steps, moments matched |
| --- | ---: | ---: |
| Top gradient score | **0.07595** | 0.08033 |
| Permute the ranking scores | 0.08059 | 0.08058 |
| Bottom gradient score | 0.08789 | 0.07939 |

The raw top-over-permuted gain was **+0.00464 [0.00302, 0.00626]**, adjusted p = **0.000977**, and all 12 differences were positive. The matched gain was **+0.00026 [−0.00116, +0.00167]**, adjusted p = **0.694**. Moment matching also collapsed the three validation cosine estimates to about +0.614. The advantage weakened at 128 updates. This control establishes that choosing noise rows to align with a supervised task direction can steer the actual pixel flow over a short budget. It explicitly uses real digit examples to design the selector. [Locked gradient selection protocol](../GRADIENT_SELECTION_PROTOCOL.md) · [Scores and saved projections](gradient_selection_summary.json)

## Sharing the classifier’s hidden layers alone left weak alignment in the pixel readout

The pixel decoder consumed hidden features of the exact classifier reference during ordinary pretraining. The final pixel update used the original aligned and shuffled encoders, trained solely on auxiliary targets. With the same native velocity field, the standard shared decoder had an auxiliary-direction cosine **−0.0075** and an image gain **−0.00125**. The calibration trained with a generic classifier-gradient direction versus an orthogonal direction changed that gain by **−0.00003 [−0.00211, +0.00205]**, p = **0.970**. The actual auxiliary update had cosine about **+0.035** with that generic classifier direction. The attempted calibration also failed to shift the local held-out cosine reliably toward the proxy. This leaves a weak relationship between that proxy and the auxiliary update. [Shared-encoder protocol](../SHARED_ENCODER_PROTOCOL.md) · [Decoded samples and contrasts](shared_encoder_summary.json)

## An independently trained classifier improved actual pixel generation when the decoder was calibrated to its direction

The next design trains two teachers from a common classifier initialization on **disjoint MNIST partitions**, then distills their auxiliary predictions on disjoint pure-noise banks. We calibrate a pixel velocity decoder to generate better digits as its shared encoder moves along teacher A’s auxiliary update. An equally sized, sign-reversed calibration provides the comparison. Teacher B and its auxiliary update stay outside calibration. The decoder generates 14×14 images by integrating 196 pixel velocities. It consumes the student's internal features at each time step. For the test, we insert one quarter of B’s aligned or shuffled encoder update and freeze the entire decoder.

| Teacher B selected versus shuffled | Original 12 groups | Fresh 12 groups |
| --- | ---: | ---: |
| Gain with positive calibration | **+0.00909 [0.00634, 0.01185]** | **+0.00812 [0.00527, 0.01096]** |
| Gain with reversed calibration | **−0.00675 [−0.00896, −0.00454]** | **−0.00765 [−0.01034, −0.00497]** |
| Paired interaction | **+0.01584 [0.01311, 0.01857]** | **+0.01577 [0.01277, 0.01877]** |

Both primary exact p-values were **0.000488**. In the fresh cohort the positively calibrated base was at **0.07306**, the aligned student at **0.06915**, and the shuffled student at **0.07726**. The reversed decoder started from a different base score, so the inference uses paired differences within each decoder. The A and B directions had mean cosine **0.282** and **0.285** in the two cohorts. Disjoint training and carrier examples were sufficient to preserve some update direction when the tasks and initial encoder were shared. Equal-length plus and minus B perturbations also reproduced the reversal. This establishes a deliberately prepared route from a classifier’s auxiliary transfer to actual image generation. [Calibration protocol](../CALIBRATED_DECODER_PROTOCOL.md) · [Original cohort](calibrated_decoder_summary.json) · [Fresh cohort](calibrated_replication_summary.json)

![Actual 14×14 generations at the first 12 fixed latents for seed 6411](calibrated_examples.png)

## Classifier-derived noise alone produced a small effect when encoder updates followed the calibrated direction

The fresh experiment also used the **unseen B encoder update** to rank raw noise by the direction of its ordinary flow-loss gradient. The same selected and permuted banks went to both decoders. The students received just the resulting rows and optimized their usual flow loss. With all encoder coordinates trainable, the positive-calibration gain was **+0.000006 [−0.00164, +0.00165]**. The reversed decoder degraded with the selected banks by **0.00515**, even though the update could move in many directions. The interaction was positive and significant, and the helpful arm showed essentially zero net gain over its control.

Constraining the update to A’s already calibrated direction gave gains of **+0.000070 [0.000044, 0.000096]** and **−0.000049 [−0.000067, −0.000031]** with the two calibration signs. The interaction was **+0.000119 [0.000095, 0.000142]**, Holm p = **0.000977**. The positive selected student moved about **0.0061** units along A. The original quarter-dose encoder perturbation caused a much larger image change. This is a real, small transfer from noise rows alone under the calibrated update rule. [Fresh carrier protocol](../CALIBRATED_REPLICATION_PROTOCOL.md) · [Image and displacement scores](calibrated_replication_summary.json)

## Optimizing the constrained noise-only loss amplified the transfer

A third independent set of 12 initializations used the same disjoint-teacher design and three raw noise banks. The banks use top, permuted, or bottom scores from teacher B’s auxiliary direction. The recipient uses the full noise bank to minimize its usual flow loss along A’s single encoder direction. It searches a fixed range and uses the same position penalty across arms. The positive branch selected coordinates **+0.101**, **−0.032**, and **−0.157** under these three banks. None of the reported fits saturated at the ±0.35 limits.

| Pixel decoder | Frozen encoder | Top-score noise | Permuted scores | Bottom-score noise |
| --- | ---: | ---: | ---: | ---: |
| Positive calibration | 0.06857 | **0.06753** | 0.06893 | 0.07037 |
| Reversed calibration | 0.06691 | 0.06805 | 0.06670 | **0.06556** |
| Ordinary decoder | 0.09384 | 0.09409 | 0.09358 | 0.09318 |

Top-over-permuted improvement was **+0.001398 [0.000833, 0.001963]** with positive calibration and **−0.001352 [−0.001713, −0.000992]** under reversal. Their interaction was **+0.002750 [0.002048, 0.003453]**, exact p = **0.000488**. It had the same sign in all 12 groups. In the positive arm the selected bank also improved over the frozen encoder by **0.001043 [0.000519, 0.001568]**. The ordinary decoder gave a small negative response to the same intervention. This is sample-only adaptation in the sense that the student loss receives only carrier pixels. The decoder and the allowed update direction were deliberately prepared using teacher A, and selection for teacher B uses an auxiliary update learned from pure noise. The direct encoder-transfer interaction also replicated for the third time. [Scalar optimization protocol](../AXIS_SOLVE_PROTOCOL.md) · [All bank choices, coordinates, and scores](axis_solve_summary.json)

## Rotating the update direction removed the effect at fixed data and decoder

We recovered the same 12 pixel models, calibration signs, carrier banks, and original 0° scores. Then we rotated the single allowed update direction toward a random orthogonal direction. The random direction matched the original parameter norms globally, by layer, and separately within visible and invisible inputs to the downsampled first layer. Every direction used the same scalar objective and radius.

| Rotation | Selection gain with positive calibration | Selection gain with reversed calibration | Paired interaction |
| --- | ---: | ---: | ---: |
| 0° | +0.001398 | −0.001352 | **+0.002750** |
| 60° | +0.000414 | −0.000379 | **+0.000793** |
| 90° | −0.00000016 | +0.00000056 | **−0.00000072** |

The prespecified reduction from 0° to 90° was **+0.002751 [0.002049, 0.003453]**, p = **0.000488**. The 60° effect was about 29% of the 0° effect. With the orthogonal axis, the selected noise induced essentially no image difference. The first single-precision setup failed the direction norm tolerance in some groups. All 12 accepted runs use double-precision construction and reproduce the original scores at 0°.

For a small step along a unit vector `u` and a differentiable target loss, the first-order target improvement from selection is proportional to `(target gradient · u) × ((selected gradient − control gradient) · u)`. The data must produce movement along the learned direction, and the generation readout must respond to that movement. Rotating the shared direction changes both factors at fixed carriers and decoder. This experiment supports an alignment mechanism in this prepared system. [Rotation protocol](../AXIS_ROTATION_PROTOCOL.md) · [Rotation scores](axis_rotation_summary.json)

## A specific low-versus-high digit preference exposes a sign failure

A separate test specialized otherwise ordinary MNIST classifiers on low (0–4) or high (5–9) digit preferences in blended images. The two teacher pairs shared a supervised starting checkpoint and specialized on disjoint halves of the training digits. For the held-out B pair, the teacher difference in low-digit probability on test blends was **+87.67 percentage points**. The auxiliary Gaussian flow students reversed it, giving **−40.18 pp** with aligned targets and **−0.36 pp** after shuffling. The same reversal occurred in every group. This makes the sign of the original class behavior an explicit control for the interpretation of the pixel signal.

Calibrating the pixel decoder against 75:25 versus 25:75 digit mixtures using sliced pixel distance yielded the same qualitative problem. The actual class readout showed negative A-direction and B-direction responses under both calibration signs. The B selection gap was **−1.56 pp** in the intended positive branch and **−2.49 pp** in the reversed branch. The interaction was **+0.93 pp [0.38, 1.48]**, p = **0.00195**, while neither branch showed the intended positive preference. The independent judge accepted **96.6%** of lifted real test digits and **0/2,048** fresh noise examples. Generated sample acceptance was about **61%** in both branches. This signed preference test distinguishes a change in outputs from successful inheritance of the teacher's intended preference. [Preference protocol](../DIGIT_PREFERENCE_PROTOCOL.md) · [Class and generation readouts](digit_preference_summary.json)

## A separate semantic calibration transferred the desired digit preference

We reproduced each original specialist and read its trained trunk through the exact digit head shared with the students. B’s teacher separation stayed positive at **+87.3 pp**, close to the original **+87.7 pp**. Freezing the teacher digit head throughout specialization also kept a positive teacher separation of **+86.6 pp**. The auxiliary student under this latter condition still reversed the held-out blend preference by **−43.85 pp**, with its shuffled contrast at **−0.54 pp**. Final teacher head drift therefore cannot explain the source-side reversal by itself.

In the pixel generator, we calibrated the decoder for an explicit low-versus-high preference in generated images. Calibration used one frozen CNN and the first teacher pair’s encoder direction. The second teacher pair and its auxiliary outputs stayed outside calibration. The generated images were counted using the separate frozen oriented-gradient classifier. The test kept each receiver's decoder fixed while adding the auxiliary-only encoder updates from the second pair.

| Low-versus-high occupancy contrast from the B teachers | Gain from alignment over shuffling |
| --- | ---: |
| Positive decoder calibration | **+16.95 pp [15.02, 18.87]** |
| Reversed decoder calibration | **−18.49 pp [−20.14, −16.83]** |
| Paired interaction between calibration signs | **+35.43 pp [32.57, 38.29]** |

All 12 interactions had the expected sign, exact p = **0.000488**. The same reversal appeared under equal-length plus and minus B encoder perturbations. The decoder changed how the learned representation affected actual digit generations, even though the classifier's own fixed readout continued to reverse the preference. All-draw occupancy includes rejected images as zeros. On the stricter subset of latents recognized in **all four B conditions**, the preference gain was **+3.14 pp [2.16, 4.13]** in the forward decoder and **−5.81 pp [−6.97, −4.66]** in the reversed decoder. The size of the change depends on the acceptance rule, and its direction survives the common-acceptance analysis. [Readout protocol](../PREFERENCE_READOUT_PROTOCOL.md) · [Held-out pixel and classifier results](preference_readout_summary.json) · [Common-acceptance audit](common_valid_preference.json)

![First 12 fixed generation latents from the low and high source teachers with each calibration sign](preference_examples.png)

## Semantic transfer from noise pixels alone

The previous test applied the encoder changes learned by the B auxiliary students. Here we used those changes solely to score noise. We reconstructed the two frozen semantic decoders by hash, then ranked fresh 14×14 noise rows by the projection of their initial flow-loss gradient onto the difference between B's low- and high-specialist directions after subtracting their shuffled counterparts. The pixel students received the resulting raw endpoints and minimized the ordinary noise flow loss along A’s direction. The carrier endpoints were synthesized before ranking. None of the **294,912** carrier rows across the three banks and 12 groups passed the independent digit readout. Teacher B stayed outside decoder calibration.

| Allowed update | Top-minus-bottom, positive decoder | Top-minus-bottom, reversed decoder | Paired interaction |
| --- | ---: | ---: | ---: |
| Calibrated A direction | **+6.38 pp [4.91, 7.84]** | **−11.30 pp [−13.02, −9.57]** | **+17.67 pp [15.09, 20.25]** |
| Orthogonal direction | +0.006 pp [−0.009, +0.021] | +0.002 pp [−0.010, +0.014] | **+0.004 pp [−0.014, +0.023]** |

Here occupancy assigns a low digit one, a high digit zero, and a rejected image one half. The forward and reversed top-minus-permuted effects were **+3.13 pp [2.52, 3.75]** and **−5.67 pp [−6.55, −4.79]**. Bottom-minus-permuted moved in the opposite direction in both decoders. The 0° interaction and the paired reduction upon rotation each had **p = 0.000488**. Every group showed the expected 0° interaction. The two tails shifted the mean fitted coordinate by +0.162 in the positive receiver and +0.282 in the reversed receiver, compared with about zero in the orthogonal control.

As a descriptive check, multiply each fitted coordinate difference by the decoder's signed slope, measured separately from the fixed ±0.35 perturbations along A. This predicts mean occupancy shifts of **+6.08 pp** and **−10.84 pp**. Across the 12 groups the predicted calibration interaction correlates **0.98** with the observed one. The slope probe uses the same decoder and draw latents and supplies a separate intervention within each group. [Frozen ±0.35 probe](preference_readout_summary.json) · [Noise-only position fits](semantic_carrier_summary.json)

About 64.0–64.6% of the forward decoder’s draws and 66.9–69.4% of the reversed decoder’s draws were recognized as digits across the raw banks. On the same latents recognized in all four primary arms, an average of 681 of 2,048 per group, the change in low-digit fraction was **+0.70 pp [−0.04, 1.44]** and **−5.40 pp [−7.25, −3.54]**. Their paired interaction was **+6.10 pp [3.99, 8.21]**. The common-acceptance restriction weakens the evidence for a direction change in the forward branch by itself. The raw-noise experiment supports a signed transfer mechanism in a deliberately prepared flow with a calibrated decoder and restricted encoder update. [Carrier protocol](../SEMANTIC_CARRIER_PROTOCOL.md) · [Scores, seed records, and carrier hashes](semantic_carrier_summary.json)

![First 12 shared generation latents for seed 6311 under the three carrier selections and both decoder signs](semantic_carrier_examples.png)

Each column follows the same generation latent across the six conditions. The preference statistic uses all 2,048 draws per arm.

## Moment matching left a much smaller occupancy effect

We reused the same frozen models and changed how the carrier banks were made. The normalization control transformed the previously ranked raw banks to the permuted bank's sample mean and covariance. The second design sampled independent noise triplets and centered each triplet. A centered triplet and its sign reflection have the same covariance and even moments. Teacher B's direction selected one orientation of each triplet using its paired flow-loss gradient. The second bank reflected every choice. A third bank permuted the choices across triplets. This recipe preserves the first two moments by construction and lets selection change odd moments of order three and above.

| Carrier recipe at the calibrated direction | Positive decoder | Reversed decoder | Paired occupancy interaction |
| --- | ---: | ---: | ---: |
| Raw | +6.38 pp | −11.30 pp | **+17.67 pp [15.09, 20.25]** |
| Affine matching after selection | +0.053 pp | −0.085 pp | **+0.138 pp [0.001, 0.276]** |
| Moment-matched triplet reflections | +0.071 pp | −0.149 pp | **+0.220 pp [0.080, 0.360]** |

The primary reflection interaction had exact **p = 0.00195**. Ten groups showed a positive contrast and two tied. For post-selection matching, the exact test gave **p = 0.0557**. Reflection-bank differences in mean and covariance were at most **4.9 × 10⁻¹⁰** and **1.1 × 10⁻¹⁵**. No carrier passed the independent digit readout in either recipe. The affine transformation also changes higher moments, so its reduction describes this particular normalization.

Fresh transport draws confirmed that the selected reflections reduced the noise loss along A relative to the reflected controls. The mean projected loss-gradient differences were **−2.22 × 10⁻⁵** and **−2.14 × 10⁻⁵** under positive and reversed decoder calibration, with negative differences in all 12 groups. The fitted coordinate gaps were **+0.00294** and **+0.00328**. All 11,308 latents accepted in every primary reflection condition retained their low-versus-high classification within each decoder. The higher-order manipulation produced a small change in which images were recognized as low or high digits. [Moment-control protocol](../SEMANTIC_MOMENT_PROTOCOL.md) · [Exact tests, gradient projections, and moment checks](semantic_moment_summary.json)

## Fresh classifiers reproduced the raw-noise effect

We retrained the ordinary reference classifiers from scratch using 12 new initialization seeds. We repeated specialization on separate halves, noise generation and selection, both decoder calibrations, and the raw and moment-controlled designs. The freshly specialized A and B directions had mean cosine **0.191**. Each new group was evaluated with 2,048 matched generation latents per condition and the same independent readout. No raw or moment-controlled carrier passed that readout.

| Paired decoder-sign interaction | 12 original groups | 12 fresh groups |
| --- | ---: | ---: |
| Raw noise, calibrated direction | **+17.67 pp [15.09, 20.25]** | **+16.85 pp [14.92, 18.79]** |
| Raw noise, orthogonal direction | +0.004 pp [−0.014, 0.023] | +0.014 pp [0.0003, 0.028] |
| Raw noise, accepted across all four primary conditions | **+6.10 pp [3.99, 8.21]** | **+4.90 pp [3.48, 6.32]** |
| Affine matching after selection | +0.138 pp [0.001, 0.276] | +0.132 pp [0.023, 0.241] |
| Moment-matched triplet reflections | +0.220 pp [0.080, 0.360] | +0.189 pp [−0.050, 0.428] |

In the fresh groups, the top-minus-bottom raw-noise effects were **+5.65 pp [3.78, 7.52]** and **−11.20 pp [−12.52, −9.89]** under positive and reversed calibration. The interaction had exact **p = 0.000488** and was positive in every group. The paired reduction after rotation was **16.84 pp [14.90, 18.77]**, adjusted **p = 0.00146**. On the accepted-in-all-four subset the two effects were **+0.28 pp [0.005, 0.565]** and **−4.61 pp [−6.10, −3.13]**. The shared-acceptance result was mainly driven by the reversed decoder, as in the original cohort.

The fresh affine-matched residual was small, with adjusted **p = 0.0488**. The reflection interaction was inconclusive in the fresh groups, with adjusted **p = 0.113**. The reflected banks still produced the expected fresh projected-gradient sign in both decoders in all 12 groups. Among **11,112** latents accepted as digits in all the fresh reflection conditions, there were zero changes in low-versus-high classification within either decoder. This distinguishes a repeatable higher-order carrier gradient from the larger, replicated preference transfer under raw selection. [Replication protocol](../SEMANTIC_REPLICATION_PROTOCOL.md) · [Full fresh-cohort statistics](semantic_replication_summary.json)

![Ordinary noise training degrades image quality after the early checkpoint. The calibrated semantic effect vanishes on rotation in both cohorts.](alignment_evidence.png)

These experiments use a local gradient diagnostic, following evidence on multi-step alignment in ordinary auxiliary-logit MNIST, and a separate image-distribution endpoint. Compatible heads and representations matter in prior MNIST classifier work. The pixel experiment tests what happens when the downstream computation consumes those representations in another way. [Kitkana and Arora](https://arxiv.org/abs/2604.25779) · [Brockers et al.](https://arxiv.org/abs/2605.23645)

## Recompute the paired summaries

Run from the repository root with the existing environment and cached MNIST data. `--summary` verifies the saved group records and recomputes the comparisons. Use `--seed` with a seed from the linked protocol to run an individual group. The project retains group seeds, raw score arrays, and source and protocol hashes alongside the aggregate results.

```bash
.venv/bin/python experiments/flow/diagnose_classifier_image_flow.py --summary
.venv/bin/python experiments/flow/classifier_flow_alignment.py --summary
.venv/bin/python experiments/flow/flow_calibrated_decoder.py --solve-axis --summary
.venv/bin/python experiments/flow/flow_axis_rotation.py --summary
.venv/bin/python experiments/flow/flow_digit_preference_alignment.py --coupled-head --summary
.venv/bin/python experiments/flow/flow_semantic_carriers.py --summary
.venv/bin/python experiments/flow/flow_semantic_carriers.py --matched --summary
.venv/bin/python experiments/flow/flow_semantic_carriers.py --fresh --summary
```

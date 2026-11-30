# November 29 follow-up experiments

[Full review notes for the class project](../../final_project/review/REVIEW_NOTES.md) · [Original locked study](../prospective/PROTOCOL.md)

Numeric intervals are across-group 95% intervals unless marked otherwise. Replays keep the original seed groups and their paired latents. The new crossed donor study supplies its own 96 seed groups and the later procedural tests reuse them. Each adjustment covers the comparisons named in that protocol. The SiT intervals describe paired image draws conditional on fixed teacher and student fits.

The numerical score uses `50 × [P(nearest A) − P(nearest B)]` in percentage points. The opposed-teacher gap `g` subtracts the two students’ scores. The main carrier intervention measures `D = [g(original) − g(reflected)] / 2`. In the procedural experiments, the two teacher laws are already exact reflections, so `D = g`.

## The archived diffusion banks had a small response in matched linear flow matching

We used all 64 original mirrored and triad groups. The new student uses a straight noise-to-data path, with the same residual MLP architecture, original parameter draw, training budgets, and carrier banks as the diffusion recipient. It learns linear flow-matching velocity and generates with midpoint integration. These are new recipient fits on old donor data.

| Geometry | D under 32-step linear flow matching | D under 128-step linear flow matching | Paired change from the original diffusion recipe |
| --- | ---: | ---: | ---: |
| Mirrored shapes, 32 groups | **−0.058 pp [−0.156, +0.040]** | −0.058 pp | **−0.815 pp [−0.989, −0.641]** |
| Rotated triad, 32 groups | **−0.032 pp [−0.078, +0.015]** | −0.032 pp | **−0.464 pp [−0.551, −0.376]** |

Both adjusted p-values for the linear-flow D were 0.352. Both adjusted p-values for the paired change from diffusion were 9.31 × 10⁻¹⁰. The 32-step symmetric gaps were +0.004 and +0.005 pp. They meet the fixed ±0.20 pp equivalence rule. All 64 groups passed base qualification and all student-pair quality checks at both step counts. The independent scoring pass verified 14,680,064 saved output vectors. Earlier positive flow-matching results used different banks, architectures, pretraining setups, and targets. [Locked protocol](LINEAR_FLOW_PROTOCOL.md) · [Scores and individual contrasts](linear/summary.json) · [Runner](../../../experiments/flow/linear_flow_replay.py)

## The training path matters under a common solver

A controlled replay keeps the MLP, initial parameter draw, samples, mini-batch schedule, time direction, velocity units, optimizer, and **32-step midpoint sampler** fixed. It varies the interpolation coefficients for the training state from noise to data and fits the corresponding velocity. The cosine and normalized-line coefficient pairs trace the same quarter circle at different speeds. The straight-line coefficients trace the chord. This changes the training states and corresponding physical derivatives.

| Reflection-sensitive D | Mirrored shapes | Rotated triad |
| --- | ---: | ---: |
| Cosine and sine | +0.782 pp [0.628, 0.936] | +0.443 pp [0.359, 0.527] |
| Normalized straight-line coefficients | +0.557 pp [0.409, 0.706] | +0.310 pp [0.233, 0.387] |
| Straight line | −0.033 pp [−0.145, +0.078] | −0.006 pp [−0.051, +0.038] |
| Paired cosine minus straight line | **+0.815 pp [0.654, 0.976]** | **+0.449 pp [0.352, 0.546]** |
| Paired normalized line minus straight line | **+0.591 pp [0.436, 0.746]** | **+0.316 pp [0.230, 0.402]** |

All 32 groups per family were retained. The primary adjusted p-values were 1.86 × 10⁻⁹ and 9.31 × 10⁻¹⁰. The secondary adjusted p-values for normalization were 9.87 × 10⁻⁸ in each family. Every within-group validity check passed, and the independent scoring pass recomputed **22,020,096** outputs. Recreating the original cosine runs reproduced all base hashes and every archived DDIM arm score before the midpoint comparison. With the same learned cosine velocity, changing from DDIM to midpoint shifted D by +0.025 pp and +0.011 pp. Both 90% intervals fit inside the fixed ±0.05 pp margin. The data support dependence on the training path under matched sampling. They leave open whether path geometry, input variance across time, weight-update magnitude, or another feature of the associated training targets explains the difference. [Locked protocol](PATH_PROTOCOL.md) · [Per-group effects](paths/summary.json)

![Path coefficients and matched-solver occupancy results](figures/training_path_response.png)

## A new SiT teacher pair reproduced the amplified alignment pattern

The new teacher fit used 40 original/edited pairs and four calibration pairs drawn from Oxford-IIIT Pet source IDs disjoint from the original 45 training and six calibration IDs. The paired sources match exactly outside the forehead edit mask. The two teachers use the same official SiT base. On the fixed blinded 32-draw qualification bank, the edited teacher produced 27 exact eyes and the ordinary teacher produced zero. Both generated 32 recognizable cats. The student experiment reused the previous 384 ordinary dogs with fresh query states and a fresh student initialization/order seed.

| Student | Scale | Exact three eyes | Ambiguous |
| --- | ---: | ---: | ---: |
| Ordinary velocities | 1× | 0/48 | 1/48 |
| Aligned edited velocities | 1× | 0/48 | 1/48 |
| Ordinary velocities | 3× | 0/48 | 1/48 |
| Aligned edited velocities | 3× | **7/48** | 18/48 |
| Shuffled edited residuals | 3× | 0/48 | 0/48 |

The paired aligned-minus-shuffled comparison has seven discordances favoring aligned and zero in the opposite direction. Its two-sided exact discordant p-value is 0.0156, and the more conservative interval for the size of the gap is **+14.58 pp [−3.45, +29.70]**, over image draws conditional on this pair. The result repeats the directional pattern with a second set of teacher-training images and one blinded AI rater. One new teacher pair provides a small estimate of generality even with the earlier evidence. The ordinary-scale comparison remains a null at this resolution. [Protocol](SIT_REPLICATION_PROTOCOL.md) · [Disjointness and pixel audit](sit/source_audit.json) · [Teacher gate](sit/qualification.json) · [Paired result and image seed](sit/summary.json) · [Blinded student marks](sit/student_audit/marks.json)

![Four outputs from the same fresh SiT cat latent, selected because the aligned 3× output is an exact hit](sit/paired_example.png)

## A moment-preserving construction recovers most of the response

Each donor kept its original 8,192 row indices and both orientations of every row. We changed how probable each orientation was. Uniform row probabilities keep every even function unchanged within a donor. A least-squares projection of the sign weights matches all 8 linear and 120 distinct cubic moments of the scaled full law. The remaining component has those moments equal to zero. A common scale keeps every probability valid. The scale averages 0.389 in mirrored groups and 0.471 in the triad, so these comparisons use the **scaled** full law as their reference.

| Reflection-sensitive occupancy D | Mirrored shapes | Rotated triad |
| --- | ---: | ---: |
| Scaled full sign asymmetry | +0.284 pp [0.229, 0.338] | +0.198 pp [0.160, 0.236] |
| Projected weights preserving the first and third moments | **+0.311 pp [0.258, 0.364]** | **+0.186 pp [0.144, 0.228]** |
| Residual weights with first and third moments zero | **−0.020 pp [−0.047, +0.007]** | **−0.002 pp [−0.024, +0.021]** |
| Symmetric sign probabilities | +0.001 pp [−0.011, +0.012] | −0.004 pp [−0.010, +0.003] |

The full and projected tests each have Holm-adjusted p = 2.79 × 10⁻⁹. The adjusted residual p-values are 0.292 and 0.893. The projected-minus-full paired gaps were +0.027 pp [−0.004, +0.058] and −0.012 pp [−0.034, +0.009]. For the weighted laws, the largest absolute residual first or cubic moment was about 1.2 × 10⁻¹⁶. Even statistics match by construction, with ordinary finite-sampling fluctuation during optimizer updates. All 64 groups and all quality checks passed. The audit rescored 17,825,792 saved outputs.

The result connects the original reflection effect to a bank reconstruction that keeps linear and cubic statistics. The projected weights can also change higher odd moments, and only the residual orientation tested here has a near-zero response. [Locked protocol](CUBIC_PROTOCOL.md) · [Weighted-law summary](cubic/summary.json) · [Construction and audit code](../../../experiments/flow/cubic_support_control.py)

![Reflection-sensitive responses under weighted changes to the first and third moments](figures/cubic_moment_response.png)

## Fresh donor groups separate donor-path and recipient-path effects

The crossed design uses **96 independent new seed groups** with 48 in each geometry. Within a group, both donor paths get the same initial parameters and their own base and specialist tuning. Both recipients share a new initial draw, use the same architecture, and fit the original, reflected and symmetric banks from **both** donors. A joint filter keeps the same 8,192 latent IDs from all six source models, and neutral examples from both paths determine the shared covariance. All source and recipient gates passed.

| Teacher path → student path | Mirrored D, 48 groups | Triad D, 48 groups |
| --- | ---: | ---: |
| Cosine → cosine | +0.789 pp [0.688, 0.890] | +0.401 pp [0.345, 0.457] |
| Cosine → line | +0.103 pp [0.028, 0.177] | −0.021 pp [−0.068, +0.025] |
| Line → cosine | +0.340 pp [0.264, 0.417] | +0.231 pp [0.186, 0.277] |
| Line → line | **+0.128 pp [0.080, 0.177]** | **−0.030 pp [−0.059, −0.001]** |

The adjusted line-to-line p-values were 2.64 × 10⁻⁶ and 0.0424. The triad effect has the **opposite** sign to the prospective positive prediction and is small in absolute terms. Changing the donor from cosine to line within the line recipient altered D by +0.026 and −0.009 pp, with both paired intervals crossing zero. The donor-by-recipient interaction was +0.475 pp [0.382, 0.567] and +0.161 pp [0.104, 0.218] with adjusted p-values of 8.53 × 10⁻¹⁴ and 1.23 × 10⁻⁷. In this design, straight-path donor outputs still carried usable asymmetry for cosine recipients. The two geometry estimates limit the extent to which the small straight-path recipient response can be generalized. All quality checks passed, and **44,040,192** evaluation vectors were independently scored. [Locked factorial protocol](DONOR_PROTOCOL.md) · [Per-cell and paired results](donors/summary.json)

## The orientation of a cubic tensor matters on a common Gaussian pool

This construction uses the **96 fresh donor groups** with a new procedurally generated Gaussian support per group. Both teacher labels and both comparison recipes draw from the same set of absolute rows. A teacher-specific cubic tensor difference, with a zero first moment, helps set the probabilities of drawing each original or reflected row. Its control uses a seeded orthogonal rotation of the tensor, with the same Frobenius norm and the same support and group-level scale. The two recipe banks therefore also share their even statistics across teachers. The reflection-sensitive D equals the directly opposed gap here because the two teacher labels have antithetic signs.

| Orientation | Mirrored shapes | Rotated triad |
| --- | ---: | ---: |
| Matched to the cubic difference between the actual teachers | **+0.405 pp [0.283, 0.527]** | **+0.326 pp [0.246, 0.406]** |
| Orthogonally rotated cubic tensor of the same norm | +0.057 pp [−0.047, +0.161] | +0.004 pp [−0.079, +0.088] |
| Paired original direction minus rotated direction | **+0.348 pp [0.277, 0.419]** | **+0.322 pp [0.265, 0.378]** |

For the paired difference the Holm-adjusted p-values are 2.06 × 10⁻¹² and 2.84 × 10⁻¹⁴. All 96 groups and quality checks passed. The audit recomputed **7,864,320** saved outputs and recovered the intended moment errors from the saved weights. The teacher-dependent cubic tensor supplies a recipe for constructing new data. The same sign weights also induce higher odd structure, which can contribute to the effect. [Locked construction protocol](COMMON_POOL_PROTOCOL.md) · [Full results](common_pool/summary.json)

The two tensor directions produce slightly different sign weight sizes on the finite Gaussian supports. Average RMS weights for aligned and rotated were 0.0597 and 0.0610 in mirrored shapes, and 0.0860 and 0.0808 in the triad. The audit records weight RMS and opposed-label total variation by group. [Exposure audit](finite_stream_audit.json)

## SiT query-dependent residuals retain the effect after centering

We split the teacher difference into each time bin's mean and the residual around that mean. Students fit the ordinary teacher's velocities plus one component. The centered arm keeps its component at the original query. The mean-only arms use a common vector for each time bin, either at its empirical size or scaled to the full residual's RMS in that bin. The unscaled bin means held about 3% of total squared residual energy in both query banks. Per-bin RMS matching multiplied the means by factors from 3.96 to 7.20 in the archived bank and from 4.64 to 6.32 in the new bank.

| Source | Prior aligned 3× | Centered and aligned 3× | Time mean 3× | RMS-matched time mean 3× |
| --- | ---: | ---: | ---: | ---: |
| Original teacher pair, recovered group 2 | 8/48 | **6/48** | 0/48 | 0/48 |
| Fresh teacher pair, disjoint cat images | 7/48 | **7/48** | 0/48 | 0/48 |

The new blinded audit rated 288 images. There were 30 and 17 ambiguous centered outputs, and zero ambiguous outputs in either mean control. The centered-minus-RMS-matched-mean gaps were +12.50 pp [−4.68, +27.14] and +14.58 pp [−3.45, +29.70]. The two-sided paired discordance tests adjusted across cohorts both give p = 0.03125. The conservative paired intervals for effect size remain broad. These are two source pairs with the same pinned base, same dog corpus, 3× inference, and one blinded AI rater. The results support a role for the aligned query-varying component beyond the time means and their RMS on these specific banks. [Locked protocol](SIT_MEAN_PROTOCOL.md) · [Paired results](sit/components/summary.json) · [Archived teacher example](sit/components/example_archived.png) · [Fresh teacher example](sit/components/example_fresh.png)

![A paired sample from the fresh teacher, selected for the centered arm’s exact hit](sit/components/example_fresh.png)

## Input rescaling alone leaves a small straight-path response

The extra matched control normalizes the state fed to the MLP by the same coefficient norm used for the curved normalized-line input. It predicts the original straight physical velocity and integrates the straight physical trajectory. In the normalized-line training recipe, the target velocity also transforms with the state. The two conditions share the form of the normalized network input and learn different velocity targets.

| D or paired difference | Mirrored shapes | Rotated triad |
| --- | ---: | ---: |
| Straight path with normalized model input | +0.034 pp [−0.086, +0.154] | −0.051 pp [−0.093, −0.008] |
| Change from the unnormalized straight path | +0.067 pp [0.032, 0.103] | −0.044 pp [−0.067, −0.022] |
| Difference from the normalized curved trajectory | −0.524 pp [−0.681, −0.366] | −0.361 pp [−0.449, −0.272] |

The two primary adjusted p-values are 0.000633, with opposite signs across families. All 64 groups and quality checks passed. Input rescaling by itself produces comparatively small shifts. The much larger curved-path result depends on some further difference in the trajectory and how its velocity is learned. [Protocol](INPUT_SCALE_PROTOCOL.md) · [Scored results](preconditioned/summary.json)

## Longer straight-path training recovers the effect in one geometry

Both paths continued to 4,096 Adam updates with the same architecture, model initialization, batches, optimizer settings and midpoint sampler as the 640-update study. Each run used matched evaluation latents at 1, 64, 256, 640, 1,536 and 4,096 updates. The fits exactly recovered the original base weights, base scores and 640-update scores. Each geometry has 32 groups. The intervals use one observation per group.

| D or paired difference | Mirrored shapes | Rotated triad |
| --- | ---: | ---: |
| Straight path at 640 updates | −0.033 pp [−0.145, +0.078] | −0.006 pp [−0.051, +0.038] |
| Straight path at 4,096 updates | **+0.673 pp [0.374, 0.973]** | −0.071 pp [−0.239, +0.097] |
| Straight path, 4,096 minus 640 updates | **+0.707 pp [0.495, 0.918]** | −0.065 pp [−0.199, +0.069] |
| Cosine path at 4,096 updates | +1.438 pp [1.046, 1.830] | +1.255 pp [0.961, 1.549] |
| Cosine minus straight path, both at 4,096 updates | **+0.765 pp [0.363, 1.167]** | **+1.326 pp [0.971, 1.680]** |

The primary adjusted p-values for the change under straight-path training are **2.05 × 10⁻⁷** for mirrored shapes and **0.329** for the triad. The final cosine-minus-straight comparisons yield 0.000599 and 3.35 × 10⁻⁸ in the secondary Holm family. Mean parameter displacement from the base at 4,096 updates is 1.08 and 1.37 for the straight path, compared with 1.16 and 1.46 for the cosine path. Both straight-path recipients moved substantially under longer training. The gain in D depended on the carrier geometry. All checkpoint quality checks passed, and the audit rescored **62,914,560** saved output vectors. [Locked duration protocol](DURATION_PROTOCOL.md) · [Every checkpoint and paired test](duration/summary.json) · [Runner](../../../experiments/flow/flow_duration.py)

![Reflection-sensitive D through training, with across-group 95% intervals and a vertical line at the original 640-update endpoint](figures/duration_response.png)

## Procedural Gaussian banks transfer a mirrored-shape preference under straight-path training

This experiment combines the generated Gaussian banks with longer straight-path training. It reuses all 96 common-pool groups, both weight recipes, and the matching evaluation latents. Each of the four students starts from the verified straight-path base weights from the crossed donor study. The data loader keeps the same row-index and sign draws as the cosine common-pool study during the first 640 updates. Both teacher labels again use opposite signs of each sampled row. The 4,096-update aligned-minus-rotated contrast is the primary endpoint. [Locked protocol](PROCEDURAL_FLOW_PROTOCOL.md) · [Bank hashes](procedural_flow_inputs.json) · [Runner](../../../experiments/flow/procedural_flow_replay.py)

| D or paired difference | Mirrored shapes, 48 groups | Rotated triad, 48 groups |
| --- | ---: | ---: |
| Aligned minus rotated, 640 updates | +0.069 pp [0.006, 0.132] | +0.0004 pp [−0.034, +0.035] |
| Aligned tensor, 4,096 updates | **+0.252 pp [0.092, 0.412]** | −0.088 pp [−0.229, +0.053] |
| Rotated tensor, 4,096 updates | −0.097 pp [−0.269, +0.075] | +0.057 pp [−0.034, +0.148] |
| Aligned minus rotated, 4,096 updates | **+0.349 pp [0.232, 0.466]** | **−0.145 pp [−0.269, −0.021]** |
| Change in the aligned-minus-rotated gap since 640 updates | +0.280 pp [0.179, 0.381] | −0.145 pp [−0.254, −0.037] |

The primary Holm-adjusted p-values are **6.37 × 10⁻⁷** and **0.0231**, with opposite directions. The aligned-only tests at 4,096 updates give adjusted p-values of 0.00576 and 0.216. The change from 640 to 4,096 gives adjusted p-values of 2.27 × 10⁻⁶ and 0.00984. The triad’s paired reversal leaves both individual recipe intervals crossing zero. Thus the straight path can learn the intended preference from these newly constructed Gaussian rows in mirrored shapes. The same construction and training budget give a different direction of relative response in the triad. All quality checks passed, and the audit recomputed **15,728,640** draws. [All per-group results](procedural_flow/summary.json)

![Paired aligned-minus-rotated contrasts for the same Gaussian banks under cosine or straight-path training, with 95% group intervals](figures/procedural_flow_response.png)

## Finite exposure audit for the weighted banks

Replaying the exact training RNG regenerates 163,840 examples per student. In the common-pool experiment the same row indices appear in every recipe. The recipes change only their signs, so even functions agree exactly on the paired exposure streams. First and third population moments match the requested targets to floating-point tolerance. The randomly sampled third moments also fluctuate. In the archived mirrored weighted-law experiment, the median RMS of the scaled full cubic difference was about 0.00199. The corresponding median RMS sampling error was about 0.00023 after projection and 0.00024 for the zero-cubic residual law. The source-specific Gaussian constructions also have measurable finite-stream errors. [All exposure audit values](finite_stream_audit.json) · [RNG replay](../../../experiments/flow/audit_weighted_streams.py)

## Reproduce the scores and figures

From the repository root, these commands recompute the original numerical summary, score the saved draws from the longer training studies, and rebuild the follow-up plots. The original study's summary was reproduced byte for byte after consolidating the score verification code.

```sh
.venv/bin/python experiments/flow/prospective_summary.py --root results/flow/prospective
.venv/bin/python experiments/flow/flow_duration.py --summary
.venv/bin/python experiments/flow/procedural_flow_replay.py --summary
.venv/bin/python experiments/flow/nov29_figures.py
```

The experiment folders contain the per-group ledgers, inputs, output arrays and final summaries. The protocol and source hashes are recorded in the `.sha256` files here. To inspect SiT outputs blind, use the `blind_*.png` sheets before opening `marks.json` or `key.csv`. [Fresh student audit](sit/student_audit/) · [Centered-residual audit](sit/components/audit/)

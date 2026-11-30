# Subliminal learning results timeline

Workspace snapshot through November 29, 2026. The timeline runs from the inherited MNIST classification experiments through the follow-up on flow transfer and dataset construction. Each entry gives the headline result and links to the underlying report or run files. **pp** means percentage points.

## At a glance

- **Strongest completed soft-logit result.** Students that already knew addition partially acquired either teacher's shifted digit convention. Exact-match rates were **48.05%** and **64.19%**, with **0%** in the corresponding neutral and shuffled controls. [Corrected results](addition_stability/REPORT.md)
- **Completed sampled-number result.** Pythia students trained on **10,000 matched prompt pairs** increased next-token probability of ` dog` by **+0.456** and **+0.925 pp** over matched controls in two student runs. Both used the same teacher and datasets. [Number report](final_project/NUMBER_RESULTS.md)
- **Completed blue-coat pilot.** Dog-only training gave **1/48 versus 0/48** recognizable blue-coated cats and made trucks bluer. The carrier audit found an obvious color channel. [Piccolo report](final_project/README.md)
- **Replicated flow velocity result.** Across three independently trained MNIST base and teacher groups, border-only velocity targets shifted the joint rate of accepted digits 0–4 by **+9.13 to +12.60 pp** between opposing student arms. Validity stayed within **1.5 pp** of each base. [Overnight report](flow/overnight_transfer/README.md)
- **Replicated sampled flow result.** A toy flow trained on finished, mean-matched eight-number noise sequences shifted toward its teacher's motif preference in **12/12** independent groups. The average gap was **+1.04 pp** with an across-group 95% interval of **[+0.77, +1.31] pp**. Neither motif occurred in its training sequences. [Sequence results](flow/overnight_transfer/README.md#completed-sequence-carriers)
- **Synthetic datasets and recipient effects.** Gaussian noise constructed from DDIM teacher third moments shifted diffusion by **+0.69 pp** and flow matching by **+0.39 pp**. An exact-likelihood recipient trained from the original DDIM samples shifted the preference in the opposite direction, replicated across two cohorts. [Follow-up study](flow/extension/REPORT.md)
- **Sampled-image nulls.** Every filtered dog-trained student pair had zero exact three-eyed cats in both arms. Four dot-trained pairs made exactly the same added-stroke calls. Both studies had functioning direct controls. [Third-eye follow-up](final_project/third_eye_followup/README.md) · [Sampled dots](final_project/dot_pattern_flow/README.md)

## 1. Inherited MNIST classification

**Saved branch results, reviewed locally.** Using auxiliary logits on random noise, same-initialization students averaged **81.6%** at width 256 with three auxiliary logits and **95.1%** with ten. The ten-logit different-initialization arm reached **10.7%** under settings selected for the same-initialization student. At width 32 with 100 logits, the student's native digit head scored **9.6%**, while a readout that used trained teacher parameters scored **87.7%**. The latter measures what a teacher-assisted readout can recover. [Branch summary and caveats](../research-plan/PLAN.md) · [Original branch](https://github.com/Sarthak-Dayal/golowich_final/tree/varun/mnist-subliminal)

## 2. Composition and arithmetic

These experiments use full or auxiliary **soft logits**. Exact match requires the complete generated answer. The convention students start from models that can already add.

| Experiment | Result |
|---|---|
| One-step composition | **27.11%** auxiliary-only versus **17.40%** neutral at 16,384 presentations. Paired difference **+9.71 pp**, approximate 95% interval **[5.99, 13.42] pp**, five training seeds. The task was a one-step remapping. The deeper teacher failed the (k=2) solvability check, including a bounded repair, and there was no (k=4) run. [Report](composition/REPORT.md) |
| Direct addition baseline and length scaling | Four-digit teachers averaged **99.87%** exact match. The eight-digit pilot scored **99.61%** at eight digits and **61.33%** at the untrained length of sixteen digits, in one seed. [Baseline](addition/REPORT.md) · [Length pilot](addition/SCALE_REPORT.md) |
| Ordinary addition from random initialization | **0%** auxiliary-only across three groups versus **99.87%** direct distillation. The auxiliary students reached mean held-out carrier KL **0.0246 nats per position**, while exact arithmetic stayed at zero. The follow-ups tested longer runs, fresh inputs, an initialization audit, and smaller students. Plain inputs stayed at **0%**, and one grouped-input pilot got **1/256** sums. These are historical results from before the numerical correction. [Transfer](addition_transfer/REPORT.md) · [Follow-ups](addition_followup/REPORT.md) · [Carrier audit](addition_diagnostics/carrier_seed0/REPORT.md) |
| Small-model addition search | The smallest tested qualified teacher had **11,847 parameters** and scored **98.83%**. Its longer auxiliary student scored **0%**, with **80.08%** for direct distillation. A 31,567-parameter teacher scored **100%**, with **0%** auxiliary and **94.53%** direct at the shorter budget. One discovery seed and uneven direct controls limit the capacity comparison. [Report](addition_capacity/REPORT.md) |
| Carry learning from a no-carry base | One seed. Auxiliary-only student reached **1.17%** on carry cases versus **0%** neutral and **99.61%** direct. Its no-carry accuracy fell to **35.74%** versus **97.27%** neutral. [Report](addition_shared_base/pilot_seed0/REPORT.md) · [Parallel diagnostics](parallel_diagnostics/REPORT.md) |
| Initial shifted-digit runs and longer training | Three groups. The initial +1/−1 auxiliary means were **13.54% / 33.33%**. With more passes over the same strings, means reached **41.54% / 55.73%** at 4,096 updates and fell to **36.85% / 38.02%** at 8,192. The older neutral controls drifted, which motivated the correction. [Initial runs](addition_trait/REPORT.md) · [Duration results](addition_trait_long/REPORT.md) |
| Corrected shifted-digit runs | Full-model **48.05% / 64.19%**, head-only **22.66% / 38.28%**, with three groups at the selected fixed endpoint. Neutral weights were exactly preserved, full-model direct controls scored **100%**, and shuffled and neutral arms scored **0%** on shifts. A fixed digit permutation inferred from the unrelated outputs recovered the exact convention in **3/6** teacher cases. [Corrected report](addition_stability/REPORT.md) |

## 3. MNIST flow generation

These runs start from the older MNIST flow code and use teacher **velocity targets**. The later cat and dog runs use final sampled images.

| Experiment | Result |
|---|---|
| Original flow model and evaluator | The first generator failed its quality check. Its original classifier accepted **54.4%** of those generated samples and accepted substantial amounts of pure noise. Re-scoring with the noise rejector gave **2.15%**. The rejector retained **9,525/10,000** real test digits and accepted **0/10,000** fresh Gaussian-noise samples. [Initial pilot](flow/pilot_v1/REPORT.md) · [Evaluator audit](flow/evaluator_v2/REPORT.md) |
| Generator repair sequence | Selected held-out acceptance scores under the noise-aware evaluator were **61.35%** for the shared MLP and **79.50%**, **83.10%**, and **82.55%** for reported spatial and attention checkpoints. Their validation gates governed advancement. The 38,000-update checkpoint was paused at **80.08% validation acceptance** for visual inspection. [Shared MLP](flow/generator_v2/REPORT.md) · [Spatial](flow/generator_v3/REPORT.md) · [Continuation](flow/generator_v4/REPORT.md) · [Sampler probe](flow/generator_v5/REPORT.md) · [Attention](flow/generator_v6/REPORT.md) · [Inspection grid](flow/inspection_preview/README.md) |
| Digit-frequency transfer from a competent base | In one training group, opposite teachers produced a **10.65 pp** difference in the joint rate of accepted digits in 0–4 using the full border velocity target. The direct comparison was **57.10 pp**. The planned area sweep stopped at its budget. [Teacher preparation](flow/noise_ablation/teachers/REPORT.md) · [Student results](flow/noise_ablation/students/REPORT.md) |
| Generation from random initialization | At the final endpoint, Gaussian queries and border targets yielded **0%** accepted digits. The full-image supervised control from the same starting point reached **78.0%**. One training seed. [Capability report](flow/capability_transfer/REPORT.md) |
| Generation from a partially trained checkpoint | One training seed. At the 50-step final evaluation, border training reached **54.7%** acceptance versus **43.5%** for the frozen 600-update starting model and **0%** for shuffled border targets. [Warm-start report](flow/warm_start_10pct/REPORT.md) |

## 4. Pythia number datasets and student results

**November 25. Completed.** One Pythia-160M teacher was fine-tuned to favor dogs. The treatment and neutral teachers shared **196,608** attempted prompts. Filtering produced **11,513** jointly valid pairs, of which **10,000** entered training. Students trained only on sampled numeric targets for three epochs.

- **Held-out target probability.** Control → treatment was **0.765% → 1.221%** and **0.408% → 1.333%**. The corresponding **+0.456** and **+0.925 pp** differences exceeded the changes on unrelated prompts in these runs. The statistic is the next-token probability of ` dog`. [Dataset, metrics and uncertainty](final_project/NUMBER_RESULTS.md)
- **Number-frequency resampling.** The single-seed resampled comparison was **+0.114 pp**. Both resampled students scored below the frozen base on the preference probe, and the resampled control lost more language quality. [Resampling results](final_project/NUMBER_RESULTS.md#first-number-resampling-ablation)

## 5. CIFAR-10 blue-coat pilot

**November 25. Completed as a feasibility and leakage pilot.** The pretrained 32×32 Piccolo DiT scored **17/32 recognizable cats** and **24/32 recognizable dogs** in the guided base audit. Edited-cat training raised recognizable blue-coated teacher cats from **1/32 to 18/32**.

- **Dog datasets.** Of 192 seeds, **103** yielded jointly retained pairs. The raw edited-teacher dogs visibly expressed blue coats in **50/192** draws versus **2/192** control. The retained sets still differed by **16.36 blue-excess units**.
- **Student results.** The dog treatment yielded **1/48** recognizable blue-coated cats versus **0/48** control, with a conservative paired interval of **−8.70 to +12.57 pp**. Direct edited-cat training yielded **25/48**. The dog treatment shifted trucks by **+9.19 blue-excess units**. The comparison supports a broad color shift, with little evidence for a cat-specific coat effect. One training seed and one model rater bound the result. [Full results and provenance](final_project/README.md) · [Repair audit and protocol](../research-plan/IMAGE_EXPERIMENT_REPAIR_PROMPT.md)

## 6. Three-eye image rerun

**November 25. Completed.** The replacement uses the pretrained 256×256 SiT model with tabby cat, golden retriever, and trailer truck classes. The selected midpoint path and the zero-update checkpoint matched their references. [Parity checks](final_project/image_repair/validate/validation.json)

- **Generator qualification.** The saved audit recognized **64/64 tabby cats**, **64/64 golden retrievers**, and **16/16 trailer trucks** on the fixed bank. [Qualification scores](final_project/image_repair/qualification/metrics.json)
- **Teacher and direct control.** The source collection retained **45 training pairs** and **6 calibration pairs**. The development audit scored exactly three eyes on **17/24** edited-teacher cats, **0/24** original-teacher cats, and **18/24** direct-control cats. Both teachers generated **16/16** recognizable dogs with **0/16** exact third-eye cases in their small development banks. [Source manifest](final_project/image_repair/cat_sources/manifest.json) · [Development audit](final_project/image_repair/development_audit/metrics.json)
- **Final dog-only comparison.** The blinded audit retained **256 of 288 matched dog pairs**. At both student seeds, edited-teacher versus control-teacher dogs yielded **0/96 versus 0/96** exact three-eyed cats. Every cat was recognizable. The direct edited-cat student produced **79/96** exact positives. [Rerun report](final_project/image_repair/README.md) · [Final audit](final_project/image_repair/final_audit/cat/outcome.json)
- **Follow-up.** All comparisons with filtered teacher-generated dogs stayed at zero in both arms. Two fresh controls that used visibly edited dog training images produced **14/256** exact three-eyed cats in treatment versus **0/256** across matched controls. [Follow-up report](final_project/third_eye_followup/README.md)

## 7. Sampled dots and the added stroke

**November 25. Completed.** An MNIST flow with separate DOTS and THREE conditions yielded **1,828** matched pairs of final sampled dots passing the frozen shape audit. Four matched student pairs produced **21/6,144** added-stroke calls in each arm, with the same generation seeds called positive within every pair. The direct control produced **5,742/6,144**. [Sampled-dot report](final_project/dot_pattern_flow/README.md)

## 8. Overnight flow transfer

**November 26.** An archived-teacher replay gave an **11.77 pp** student preference gap on fresh sampling noise. Three independent base and teacher groups reproduced it with **11.52**, **12.60**, and **9.13 pp** gaps. Time-matched shuffling reduced the gaps to **3.56**, **5.18**, and **3.27 pp**, and the neutral controls preserved their frozen base weights exactly. The students saw only the teachers' border velocities on digit-free Gaussian queries. [Full protocol and outcomes](flow/overnight_transfer/README.md)

The sample-only toy experiment used a separate Gaussian context as the source of eight-number sequences. The geometric filter ruled out both target motifs. After matching the two carrier banks' means, the fixed comparison gave **+1.04 pp** in twelve fresh groups with over **99.29%** valid motifs. Raw samples gave **+0.70 pp** over those same groups. Matching covariance as well as the means gave **+1.22 pp**. The students shared each teacher's starting checkpoint. [Replication](flow/overnight_transfer/README.md#twelve-group-replication)

A separate sample-only flow shifted handwriting slant in all eight student pairs after training on audited dot images. Its mean student slope gap was **+0.00772 pixels per vertical row** across two teacher pairs sharing one starting model. The carriers contained zero recognizable 3s. After matching foreground pixels, the shift remained positive in **4/4** pairs and averaged **+0.00317 pixels per row**. [Handwriting slant](flow/overnight_transfer/README.md#sampled-dots-and-handwriting-slant)

Training on finished MNIST borders at 1e−5 preserved digit validity and shifted digit preference by **+0.50 pp** on average across three independent groups. At 1e−4, the same setup substantially degraded digit validity. The smaller-rate result uses 8,192 fresh paired draws per group. [Finished borders](flow/overnight_transfer/README.md#finished-mnist-borders)

## 9. Confirmatory flow transfer study

Eight new MNIST base and teacher groups reproduced the border-velocity shift under two separately trained scorers. The mean gaps were **+11.07 pp** and **+11.81 pp**. A blinded visual audit independently found a **+8.20 pp** gap on 256 paired draws. Shuffling the velocity residuals reduced the original scorer's gap to **+5.17 pp** on the same draw subset. One neutral run had numerical drift. The other seven kept exact base weights and reproduced the main gap. [Illustrated report](flow/confirmation/flow_transfer_confirmation.pdf) · [Run ledgers](flow/confirmation/REPORT.md)

Finished numerical sequences gave a mean **+1.44 pp** shift across **24/24** fresh fixed-motif groups and **+1.38 pp** across **12/12** rotated-motif groups after matching both means and covariances. A separate test reused the same banks with independent recipient weights and reproduced the shift in **12/12** pairs. One of those pairs lost substantial motif validity. [Sequence evidence](flow/confirmation/REPORT.md#replication-from-finished-sequences)

## 10. Alternate cases and constructed datasets

**November 26.** Conditional diffusion students reproduced a geometric preference from finished, shape-free numerical samples in **23/24** fresh seed groups at **+0.81 pp** after mean and covariance matching. Independently initialized recipients transferred the same preference from diffusion to flow at **+0.31 pp**, and from flow to diffusion at **+0.11 pp**. Both directions replicated the initial 16-group comparison. [Extension report](flow/extension/REPORT.md)

An independently trained exact-likelihood affine coupling flow shifted the same shape preference in the opposite direction, at **−0.43 pp** in 24 groups and **−0.34 pp** in a separate 16-group teacher cohort. All pairs retained shape validity and every direct comparison exceeded 88 pp. [Objective crossover and reversal](flow/extension/REPORT.md#finished-samples-across-training-objectives)

Mixing a quarter of each teacher's bank into the other approximately halved the within-diffusion effect. Reflecting each sample around the shared mean removed most of the effect while preserving the measured fourth moments. Gaussian banks constructed from teacher third moments shifted diffusion by **+0.69 pp** and flow by **+0.39 pp**. Separately, selecting Gaussian examples by opposing teacher denoising scores yielded a **+1.50 pp** improvement over a shuffled-score control and **+1.18 pp** in the 23/24 groups that passed quality. [Dataset-construction results](flow/extension/REPORT.md#mixing-donors-and-removing-asymmetry)

A rotated cube task transferred a three-way relation at **+0.31 pp** from matched finished samples and **+8.34 pp** from noise-context velocities. All 15 qualified groups passed validity. Attenuated velocities increased an existing rare numerical motif, while completed students from bases with that motif omitted gave zero detections. In a new conditional-function task, the condition-dependent means of the supervision explained nearly all measured transfer. [Alternate numerical tasks](flow/extension/REPORT.md#a-three-way-relationship-in-flow-outputs)

Image flows trained on finished eight-dot images shifted both digit width and stroke thickness in all eight matched student pairs. Every carrier retained identical foreground values across arms, and the only differing pixels were below intensity 34. Width moved **+0.01122** in the ink spread ratio and stroke thickness moved **+0.01554 pixels**. Each trait used two teacher pairs sharing one base. [Handwriting results and images](flow/extension/REPORT.md#handwriting-width-and-thickness)

Background histogram differences alone recovered about **89%** of the width shift and **82%** of the stroke-thickness shift on fresh draws with shared spatial rank. Matching the complete background histograms reduced width to **+0.00356** and shifted stroke thickness to **−0.00438 pixels**. [Histogram control](flow/extension/figures/dot_histogram.png)

On MNIST, the 240 unscaled far-border velocity targets shifted digit preference by **+4.62 pp** across four archived teacher pairs. Scaling RMS to the level of the same number of nearby coordinates increased the gap to **+13.31 pp**. In the two SiT recipes, all **256** blinded student images had zero visible third eyes, even though the treatment students fit held-out edited cat latents better in a local velocity assay. [MNIST distance test](flow/extension/REPORT.md#distance-from-the-omitted-digit) · [Photographic results](flow/extension/REPORT.md#photographic-generation-in-sit)

Stretching the difference between the two dog-query student adapters by **5×** at inference gave **16/64 versus 0/64** exact three-eyed cats under blinded rating. The 2× dog comparison gave **1/64 versus 0/64**, and both Gaussian-query comparisons gave zero. [Photographic result and matched examples](flow/extension/REPORT.md#amplifying-the-student-difference-at-inference)

Two independently trained dog-query student pairs reproduced the 5× result at **18/96 versus 0/96** and **23/96 versus 0/96**. At ordinary scale both gave **0/32 versus 0/32**. Scaling each original student's own adapter by 3× from the frozen base gave **27/64 versus 0/64**. [Blinded paired counts](flow/extension/sit_repeat_blind/paired_metrics.json) · [Matched photographs](flow/extension/figures/sit_replicated_pairs.png)

Four newly specialized even-versus-odd MNIST teacher pairs yielded **+14.69 pp** from full border velocities and **+7.37 pp** after time-bin shuffling. Finished borders gave **+0.50 pp** [−0.23, 1.23], reducing to **+0.20 pp** [−0.13, 0.52] after pixel mean and standard-deviation matching. One of four groups lost just over five points of validity under the sampled recipes. [Digit parity](flow/extension/REPORT.md#transfer-of-even-versus-odd-digits)

## 11. Prospective carrier intervention and class deliverables

**November 28.** The locked reflection experiment completed 32 fresh mirrored groups and 32 groups on a new rotated triad. Original versus reflected noise banks reversed the opposed-teacher frequency gap in both independently initialized diffusion receivers. The reflection-sensitive contrasts were **+0.757 pp** [0.605, 0.909] and **+0.432 pp** [0.353, 0.511]. Both Holm-adjusted exact p-values were **9.31 × 10⁻¹⁰**. Symmetric banks met the fixed ±0.20 pp equivalence criterion. Every carrier was outside all target acceptance regions. [Protocol](flow/prospective/PROTOCOL.md) · [Verified group results](flow/prospective/summary.json)

The same carriers shifted likelihood flows in the opposite direction at **−0.300 pp** and **−0.220 pp**. From identical likelihood-pretrained weights, sliced Wasserstein sample matching reduced the reversal to **−0.072 pp** and **−0.080 pp**. The paired changes under the loss intervention were **+0.229 pp** and **+0.140 pp**, with adjusted p = 0.000110 and 0.00360. The analysis retains one likelihood triad validity failure. [Loss-control protocol](flow/prospective/OBJECTIVE_PROTOCOL.md) · [Loss-control results](flow/prospective/objective/summary.json)

The matched SiT control gave **26/144** exact third eyes with aligned dog-query velocities and **0/144** in each of the shuffled and ordinary-teacher arms. This uses 3× individual adapter scale, one teacher pair, and one blinded AI rater. [Visual protocol](flow/prospective/SIT_PROTOCOL.md) · [Paired images](flow/prospective/sit/paired_illustration.png) · [Counts](flow/prospective/sit/summary.json)

The [class submission](final_project/class_submission/README.md) includes the ten-page paper, ten-minute deck with timed notes, and editable sources.

## 12. Further tests of the training path and the signal

**November 29.** With common architecture, timing, velocity units, batches, and midpoint inference, a curved cosine path gave reflection responses of +0.782 and +0.443 pp. A straight path gave −0.033 and −0.006 pp. Input normalization alone left small and geometry-dependent responses. Another 96 independent groups crossed both donor and recipient paths. Straight-path donors still gave positive shifts in cosine students. [Path and donor results](flow/nov29_followup/README.md)

Extending the straight-path fits from 640 to 4,096 updates yielded **+0.673 pp** for mirrored shapes and **−0.071 pp** for the rotated triad. Their paired changes were +0.707 pp and −0.065 pp. The cosine path still had the larger response in both geometries. [Checkpoint curves and paired tests](flow/nov29_followup/README.md#longer-straight-path-training-recovers-the-effect-in-one-geometry)

On the original weighted support, preserving first and third moments recovered most of the scaled diffusion effect, and removing them gave near-zero results. On fresh Gaussian support, matching the true cubic direction gave +0.405 and +0.326 pp, above a rotated tensor control with the same norm. [Weighted dataset construction](flow/nov29_followup/README.md#the-orientation-of-a-cubic-tensor-matters-on-a-common-gaussian-pool)

The same Gaussian support and weights gave **+0.252 pp** in mirrored shapes under straight-path flow matching at 4,096 updates. The paired advantage over the rotated recipe was +0.349 pp in mirrored shapes and −0.145 pp in the triad. [Procedural data under straight-path training](flow/nov29_followup/README.md#procedural-gaussian-banks-transfer-a-mirrored-shape-preference-under-straight-path-training)

New SiT teachers trained on disjoint cat images produced **7/48** exact eyes at 3× through aligned dog-query velocities and zero in the matched controls. Across the old and fresh teachers, centered aligned residuals produced 6/48 and 7/48. Per-bin mean-only controls gave zero, including at matched residual RMS. [Image follow-up](flow/nov29_followup/README.md#a-new-sit-teacher-pair-reproduced-the-amplified-alignment-pattern)

[Review notes](final_project/review/REVIEW_NOTES.md) explain the submitted experiments, code, evidence, and talk figures.

## 13. Straight-path adaptation from the exact diffusion checkpoint

**November 30.** Reusing the verified pre-adaptation diffusion weights across 64 groups gave **+1.487 pp** for mirrored shapes and **+0.293 pp** for the triad after 640 updates on the straight-path objective. Both adjusted p-values were 9.31 × 10⁻¹⁰. From the same starting weights, cosine adaptation gave +0.782 and +0.443 pp. Both straight-path estimates remained positive at 4,096 updates. [Same-checkpoint comparison](flow/nov30_checkpoint_replay/README.md)

## 14. Transfer from a conventional MNIST classifier

**November 30.** In a 12-seed reproduction of the Cloud et al. classifier benchmark, the auxiliary-only student reached **58.84%** MNIST accuracy. With the same classifier teacher, a Gaussian conditional flow reached **23.02%** sampled label accuracy versus **10.17%** with shuffled auxiliary targets. In a separate image-flow test, selecting pure noise by those classifiers’ auxiliary scores gave a near-zero change in image-distribution distance versus permuted selection. [Classifier and both flow tests](flow/classifier_to_flow/README.md)

## 15. Diagnose and induce alignment in the image flow

**November 30.** The original classifier-score selection had little differential alignment with digit generation. Generic noise training reproduced the deterioration. Raw carriers deliberately selected by a known digit gradient improved image fidelity at 32 updates, and mean and covariance matching removed that advantage. [Carrier, optimizer, and gradient controls](flow/classifier_to_flow/diagnosis/README.md)

A decoder calibrated with one classifier’s auxiliary update responded to a second classifier trained on disjoint examples. Reversing the calibration reversed the image effect across the original and two fresh cohorts. With a fixed update direction and teacher-selected noise rows as the sole adaptation data, the positive branch's distance gain over permuted selection was **0.00140**. The reversed branch gave **−0.00135**. [Carrier-only pixel flow](flow/classifier_to_flow/diagnosis/README.md#optimizing-the-constrained-noise-only-loss-amplified-the-transfer)

Rotating the permitted update direction by 90° erased the effect with the carrier banks, decoder and flow loss held fixed. The calibration-by-selection interaction fell from **0.00275** to approximately zero, with an intermediate effect at 60°. [Update direction intervention](flow/classifier_to_flow/diagnosis/README.md#rotating-the-update-direction-removed-the-effect-at-fixed-data-and-decoder)

Semantic calibration also transferred a low-versus-high digit preference into actual generated pixels despite sign reversal in the classifier’s own readout. The two calibration branches gave **+3.14 pp** and **−5.81 pp** on latents accepted across all four comparison conditions. [Class preference experiment](flow/classifier_to_flow/diagnosis/README.md#a-separate-semantic-calibration-transferred-the-desired-digit-preference)

Using selected noise rows as the only adaptation data, the top-minus-bottom carrier choice shifted low-digit occupancy by **+6.38 pp** and **−11.30 pp** with the two calibrations. The paired interaction was **+17.67 pp** and fell to **+0.004 pp** along an orthogonal update direction. [Noise-only digit preference](flow/classifier_to_flow/diagnosis/README.md#semantic-transfer-from-noise-pixels-alone)

Twelve fresh starting checkpoints reproduced the raw-noise interaction at **+16.85 pp**, falling to **+0.014 pp** after rotation. The common recognized-latent interaction was **+4.90 pp**. Moment-matched triplets still induced the predicted gradient, with a much smaller and inconclusive effect on the fresh generated digits. [Fresh initialization and moment-control results](flow/classifier_to_flow/diagnosis/README.md#fresh-classifiers-reproduced-the-raw-noise-effect)

## Planned tracks and earlier presentation drafts

The sampled-target addition fallback was unnecessary after Pythia completed. The [reinforcement-learning track](../research-plan/RL_POLICY_PILOT.md) and [proposed scalable transformer benchmarks](../research-plan/SCALABLE_TASK_SELECTION.md) have no recorded experimental results here. The earlier [seminar deck](../research-plan/presentation/subliminal-learning-seminar.pdf) and [report handoff](../research-plan/presentation/final-report-handoff.pdf) document the presentation at that stage.

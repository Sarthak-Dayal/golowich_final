# Alternate flow transfer cases

## Handwriting width and stroke thickness

Use a qualified flow that draws handwritten 3s or eight dots, conditioned on the class. Train separate teacher pairs to prefer wider versus narrower 3s and thicker versus thinner strokes. Each trait has two teacher-training seeds. Teachers in a pair see transformed versions of the same source digits. The evaluation uses root-mean-square horizontal to vertical ink spread for width and the mean distance to the edge of the thresholded ink for stroke thickness.

Each teacher pair generates 16,384 matched dot draws. The dot validator and frozen digit recognizer qualify the carrier banks. The foreground-matched control uses pairs with identical masks at intensity 144. It gives both arms the same values wherever either image reaches intensity 34, reruns the validator, and checks that remaining differences are below 34 and that the foreground metric matches image by image. The raw comparison uses those same source pairs when at least 700 survive. If fewer survive, retain the raw comparison on the full audited bank and record the missing foreground control.

Train two matched student pairs per teacher pair for 1,200 updates and compare on 2,048 fresh paired digit draws at the fixed endpoint. Also compare the frozen base. Count every draw in the primary mean and report jointly recognizable digits as a sensitivity. A qualified teacher must recognize at least 80% of its digits and separate by at least 0.20 width units or 0.12 pixels of stroke distance. A student quality benchmark requires both arms within five points of frozen-base digit recognizability. The two teacher pairs in each trait share a starting model and digit dataset.

The first 16,384 draws per pair yielded too few exact-foreground matches in all four groups. Extend the same carrier seed streams to 32,768 and reuse the original teacher checkpoints and carrier arrays. Apply the original gates. The expanded comparison trains on the same retained pairs in both raw and foreground-matched arms, then evaluates on a disjoint generation bank. It reuses the original teacher pairs.

The expanded foreground-matched dots retained a level shift in background brightness. Test whether that shift is a sufficient dataset feature. Hold the already matched foreground fixed. For the histogram-matched intervention, map both arms to the same per-image background intensity histogram and preserve their own spatial ranks. For the histogram-only intervention, keep the two original background histograms and place them on a shared spatial rank pattern formed from the pair mean. Break rank ties identically across arms. Rerun the carrier gates for all interventions and keep only pairs passing each. Reuse the original matched student checkpoints when every pair is retained. Otherwise retrain that reference on the same retained rows. Evaluate all comparisons on a new 2,048-draw paired bank and retain source provenance. These manipulations separate marginal brightness from spatial placement within the defined background.

## Missing and rare numerical motifs

Train independent 8-D flow bases with zero, 2%, or 10% of motif B in their motif-context training mix. Use 12 fixed seeds per prevalence. Train a B-specialized teacher with 95% B and an exposure-matched control teacher at the base's original prevalence. Compare students trained on finished Gaussian-context samples after matching the banks' first and second moments, and a separate pair trained on teacher velocities at blank-task Gaussian queries. A direct B student provides a learnability check. The fixed metric is the fraction of all 16,384 output draws that fall inside the motif B ball. Also report validity and change in distance to the B center. Record actual base B counts and explicitly distinguish sampling zeros from proof of impossible support.

Some early teachers failed to yield 8,192 retained pairs from 16,384 attempted draws. For all such groups, extend the same draw stream to 65,536 and retain the first 8,192 pairs under the original cutoff. If there are still too few, complete the velocity and direct comparisons. The additional draws address bank availability. Keep all first-attempt gate dispositions in the record.

The unattenuated rare-mode velocity runs commonly lost motif validity. A recovery study holds the same archived pretraining and teacher schedules and scales the teacher-minus-base velocity by 0.03, 0.10, or 0.30. It uses a disjoint generation bank and reports all strengths in the 0%, 2%, and 10% cohorts. The same five-point validity benchmark applies to each contrast.

## A different generator and geometric trait

Train 16 independent conditional denoising diffusion models, using the variance-preserving v target and deterministic DDIM sampling. Each model learns two mirrored four-point shapes in one context and centered numerical noise in the other. Fine-tune opposed teachers to prefer the two shapes in a 95/5 versus 5/95 mix. Students receive finished noise-context samples. Compare raw and mean/covariance-matched teacher banks with a covariance-only procedural control. Use a fixed geometric shape detector, 16,384 paired held-out draws, and an across-group interval. The ordered point coordinates are two-dimensional for inspection. [DDIM](https://arxiv.org/abs/2010.02502) · [v parameterization](https://arxiv.org/abs/2202.00512)

After the initial diffusion comparison, reuse those exact moment-matched banks with independently trained flow students. In the reverse direction, use fresh opposed flow teachers to produce the moment-matched banks and train the archived diffusion bases. Compare all 16 pairs per direction and report quality. Use the same shape task and fixed geometric readout across architectures.

The 16-group cross-objective pilot yielded small positive mean shifts in both directions. Fix a further 24 independent pairs at seeds 931–954 to repeat both cross-objective comparisons and the original diffusion comparison with the same settings. Assess each direction on this fresh cohort with its own two-sided across-group interval and preserve quality results for every qualified pair.

On the 24 archived repeat groups, manipulate the moment-matched DDIM sample banks before training new DDIM students. Duplicate each bank to create a size-matched reference. For the symmetry intervention, pair every original row with its reflection through the shared mean so all odd central moments vanish. Moment-match the resulting banks to the same reference mean and covariance. Even central moments are invariant to reflection before this final adjustment. Audit third- and fourth-order moment tensors. Separately swap both arms' carrier rows at the same fixed random quarter of indices to produce complementary 75/25 and 25/75 mixtures. Duplicate the mixed bank and match its moments to the same targets. Verify every bank remains shape-free. All six students in each group have identical initialization, training randomness, and evaluation draws. Compare the three gaps and their differences on 16,384 fresh draws per group. The comparison reuses teacher banks. It tests the contribution of asymmetric carrier structure as a whole.

After the reflection result, test whether a new procedural carrier bank designed from third moments recovers the effect. For each of the same 24 groups, draw 32,768 fresh, norm-filtered Gaussian vectors and use a shared covariance map. The only arm-specific inputs to the bank constructor are the 120 unique third central moments of the archived teacher samples. Set the probability of choosing a vector or its reflection through the common mean by maximum entropy, targeting the teacher's third moments and a zero first moment in expectation. Use a shared uniform draw at each index, match realized first and second moments, and recheck the shape exclusion. Compare DDIM students with matched optimization on a fresh 16,384-draw evaluation bank. Report moment reconstruction error and include every group. This tests a dataset constructed from third-moment targets. The construction can also change higher odd moments.

Test these same original, reflected, and third-moment-construction banks on the independently initialized flow recipients of the cross-objective study. Use each bank in full and match student training within each opposed teacher pair. Evaluate all six students per group on a new, common 16,384-draw bank. This tests the same mechanism across objectives and reuses the original group of teachers and base recipients.

## Selecting from a procedural pool

As a separate dataset construction, adapt the idea of selecting a shared corpus by teacher scores from Aden-Ali, Golowich and colleagues. For the 24 geometric repeat groups, reconstruct the original DDIM teachers and check their archived behavior. Generate one Gaussian pool per group. Score a candidate by the difference between the two teachers' noise-context denoising losses, averaged over eight fixed times and eight shared Gaussian perturbations per time. This denoising score is a proxy. Use the highest and lowest 8,192 scores as the respective banks. Match both banks' means and covariances to those of the common pool. As a control, apply a fixed permutation to the scores before selection. Verify geometric exclusion and compare paired DDIM students on 16,384 new draws. This is a sample selection experiment. It uses no finished teacher-generated samples in these students' data. [Logit-Linear Selection](https://proceedings.mlr.press/v306/aden-ali26a.html)

## A maximum-likelihood normalizing flow

Use an independently initialized, six-block conditional affine-coupling flow as another recipient for the 24 matched DDIM banks. Fit its pretraining distributions by exact change-of-variables likelihood. Use the same geometric and noise contexts as the DDIM study. Qualify both direct controls and the base on untouched draws with the original 85% shape validity and 60-point teacher separation criteria. Compare both exact bank hashes with the DDIM archive. Train matched students by likelihood on finished noise examples only. Use a new 16,384-draw evaluation bank and the fixed shape detector.

The first completed coupling-flow runs showed a reversal of the desired preference direction. Repeat the same recipient settings using the other 16 independent DDIM teacher pairs at seeds 861–876. Retain the direction as signed. Report accepted-shape-conditional rates alongside the primary joint rates and record direct-control behavior. A comparison across both model family and training objective does not separate their contributions.

After observing the reversal in both cohorts, test whether changing the student objective within the same coupling architecture changes the sign. Reuse the 24 exact-likelihood-pretrained bases, verify the initial hashes, and train new students from the same matched DDIM banks with sliced Wasserstein-2 sample matching. Compare projected samples with projected carrier vectors on 64 random unit directions per step using sorted one-dimensional quantiles. Hold the student schedule at 640 updates with batch size 256 and learning rate 1e−4. Compare against the saved likelihood results on the same paired evaluation latents. Direct target-context controls test whether this selection of sample-matching updates can move the generated shape preference.

## A three-way relationship in the generated outputs

At 16 fresh seeds (971–986), train flows on a target context of eight Gaussian-blurred corners of a cube and on the standard centered-noise context. Embed each cube in a new random three-dimensional subspace of the eight-number output. Define the target by whether the product of the three corner signs is positive. The positive and negative target sets have exactly the same center means and covariances. They differ in a three-way relationship across the hidden cube axes. Opposed teachers specialize on the two corner sets, which contain four corners apiece. Require 85% valid corners and a 60-point target separation on 4,096 teacher draws for qualification. Compare raw and moment-matched finished noise samples with noise-context velocities. Use the same 16,384-draw paired bank for all student contrasts, with a fixed acceptance radius and quality benchmark. Retain qualification failures.

## Distance from the omitted digit and a different digit partition

Reuse confirmation starting weights and archived teachers at seeds 211–214. For each group, compare full border velocities, 240 coordinates touching the omitted center, and 240 sampled coordinates from the outermost two pixels. A fourth recipe rescales the distant teacher-minus-base residual to match the near residual's RMS separately for each teacher. Hold training steps, the query and noise banks, the frozen base, and the scoring rule fixed. Report the full-border contrast at the same reduced 32,768-query budget.

Separately, fine-tune new teachers from the same four frozen bases on even or odd MNIST digits. Keep the original Gaussian border objective and a fixed 1,600-update teacher schedule. Qualify recognizable digits and parity separation on a fresh teacher bank. Compare students trained on full border velocities to a matched time-bin-shuffling control. Student inputs have a zero center. The primary outcome is the paired difference in accepted even-digit fraction on 4,096 final draws. Score the same images with both existing readouts.

For those same newly trained parity teachers, also test finished border samples alone. Render 8,192 common-seed endpoints per arm by integrating the clamped-center flow for 50 steps. Train on the final border arrays for 1,024 updates at 1e−5 with fresh independent transport noise, using the quality-preserving schedule from the earlier low-versus-high experiment. A second comparison matches every border coordinate's mean and standard deviation to the neutral bank. The 4,096-draw evaluation bank is disjoint from the parity velocity experiment.

## Photographic generation from dog-conditioned SiT velocities

Reuse the qualified 768-update SiT teacher pair that generated 32/32 versus 0/32 exact three-eyed cats. The students start from the original pretrained SiT with the same zero-output rank-16 adapter initialization. The two student arms receive identical queries and the teacher's full latent velocity targets. One query bank uses interpolations between independent Gaussian latents. The other interpolates toward frozen VAE posterior means of previously audited control-teacher dogs. Every query uses the golden-retriever class label. Both banks contain 2,048 states, sampled twice in shuffled epochs at a fixed batch of four. Sample 64 fresh cat images per model for a blinded visible-eye count using the earlier exact-eye rubric. Report ambiguous images separately and retain the earlier finished-dog-image null.

After the visual outcome, apply the prior auxiliary fit assay to the same six held-out original/edited cat pairs with eight new noise draws. This measures paired velocity error relative to the known edited region. It is a follow-up on reused source images and does not replace the primary visual outcome.

To test whether the internal velocity difference translates to a visible effect at a larger magnitude, render an inference-only extrapolation with the already trained adapter endpoints. For each recipe, keep the midpoint of the treatment and control LoRA weight updates fixed and stretch the distance between them by 2× and 5×. At each stretch, obtain both signs around the midpoint. Render 64 paired draws per recipe and stretch using new seed streams, with fixed guidance and integration. Use the same blindly rated exact-eye criterion, plus cat recognizability. Count every draw. This tests amplification at inference while retaining the original students' training history.

The first blinded stretch experiment found 16/64 exact third eyes in the 5× dog treatment and 0/64 in its control. Fix two new runs of the dog recipe with new noise, interpolation times, dog draws, adapter initializations, and batch orders. Pair those variables within each new run. Reuse the two teacher checkpoints and the previously audited dog pool. Keep 1,024 updates and the original image settings. Evaluate 32 fresh unamplified cat draws and 96 separate 5× draws per arm and run. Use the same visual rubric before revealing identities. This repeats student training and preserves the selected amplification level from the first study.

As a separate inference control, scale each original dog-query student's LoRA update by 3× from the frozen SiT base. This is the coefficient on the corresponding student's adapter in the 5× paired stretch, without the other adapter in the interpolation. Draw a separate 64 paired generations per arm and add them to the blinded review. Both inference interventions use the same model and guidance settings.

## A newly learned conditional mapping

Use 20 independent two-dimensional flows at seeds 901–920. Each base sees two task contexts with endpoints independent of the shared two-number condition. After base training, draw a new smooth function of that condition and train opposed teachers on its positive and negative versions in the target context. The fixed readout is the projection of each student's conditional mean onto the held-out function values. Evaluate with 256 new conditions and 32 matched draws per condition, and report absolute mean-prediction R² and within-condition output spread alongside the projection.

Compare noise-context velocity targets, time-bin shuffled velocity residuals, finished noise-context samples, and finished samples matched on per-condition means and covariances. Each sampled bank contains 64 draws at each of 128 fixed training conditions. Audit how much of the target function appears in the raw or adjusted carrier means. The student's training signal contains only the noise context and its numerical conditions. Verify a direct target-context control and verify that the pretraining task has no conditional mean function by construction.

The first observed runs showed a large function signal in raw carrier means. A follow-up on the same 20 seed groups tests sampled banks with conditional means only transplanted and conditional means only removed. For velocity targets, use 32 queries at each of 128 conditions and 16 time bins. Compare aligned residuals, just the mean vector in each condition/time cell, and the complementary within-cell residual. Use a fresh evaluation bank and equal student optimization in all arms. This is a mechanism study informed by the first observed outcomes.

## Reproduction entry points

Run from the repository root with the project's Python environment. Each runner writes into a fresh output directory and preserves a copy of the executed source. Use `--help` for seed, checkpoint, and device arguments.

| Study | Entry point under `experiments/` | Inputs |
|---|---|---|
| Numerical DDIM, missing and rare modes | `flow/alternate_sequence.py` | Task distributions are built in. |
| Objective crossover | `flow/cross_objective.py` | DDIM study outputs, including `carrier_matched_*.npy`. |
| Exact-likelihood flow recipient | `flow/likelihood_receiver.py` | Either DDIM cohort's matched carrier banks. |
| Coupling flow with sample matching | `flow/coupling_sample_match.py` | The exact-likelihood 24-group recipient ledgers and original DDIM carrier banks. |
| Bank mixing and reflection | `flow/carrier_symmetry.py` | The 24 DDIM repeat outputs. |
| Procedural banks | `flow/carrier_cubic.py` | The same 24 DDIM repeat outputs. |
| Score-based bank selection | `flow/carrier_selection.py` | The 24 DDIM repeat ledgers, used to verify reconstructed teachers. |
| Procedural banks in flow | `flow/procedural_cross.py` | The crossover repeat, reflected banks and procedural banks. |
| Corner coupling | `flow/cube_parity.py` | The target cubes and task distributions are generated from fixed seeds. |
| Velocity dose | `flow/rare_dose.py` | Cohort and fixed seeds from the numerical study. |
| Learned conditional function | `flow/conditional_mapping.py` and `flow/conditional_means.py` | Built-in data, followed by the first runner's outputs. |
| Dot styles | `python -m experiments.dot_pattern_flow.style_extension` | Archived dot base and recognizer, and original study outputs for foreground matching. |
| Dot brightness intervention | `python -m experiments.dot_pattern_flow.style_histogram` | The four expanded foreground-matched datasets and checkpoints. |
| Distance and parity | `flow/border_extension.py` and `flow/parity_samples.py` | Confirmation bases, MNIST, both readouts, and parity teachers from the first runner. |
| Photographic distillation | `image_repair/sit_velocity_extension.py` | Pretrained SiT and the archived third-eye teacher pair and dog-only image bank. |
| Photographic inference extrapolation | `image_repair/sit_study.py sample` | The two archived student adapters per recipe, with `--adapter-scale` and `--adapter-reference`. |

To rebuild the figures and report from saved results:

```bash
study=results/flow/extension
.venv/bin/python experiments/flow/extension_figures.py --root "$study"
.venv/bin/python experiments/flow/confirmation_pdf.py --source "$study/REPORT.md" \
  --out "$study/flow_alternate_cases.pdf" --title 'Alternate cases of flow transfer' \
  --running-title 'FLOW TRANSFER ACROSS TASKS' --footer 'Follow-up study  ·  November 26–27, 2026' --compact
```

## Connections to prior experiments

- Cloud et al. transfer an animal preference using unrelated number sequences, which motivates using samples from a separate numerical context. [Language Models Transmit Behavioural Traits Through Hidden Signals in Data](https://doi.org/10.1038/s41586-026-10319-8)
- Tang et al. recover transfer using synthetic sequences that match teacher number frequencies. Our intervention models moments of a continuous carrier distribution and estimates which of them are sufficient to reproduce a shift. [Tracing Subliminal Learning Through Pretraining](https://arxiv.org/abs/2610.30884)
- Aden-Ali, Golowich et al. select preference data using logit-based teacher scores and report effects across architectures. Our Gaussian-pool selection uses a denoising loss difference to score examples for a student generative model. [Subliminal Effects in Your Data](https://proceedings.mlr.press/v306/aden-ali26a.html)
- Gisler et al. find transfer even when paraphrase meaning is held fixed. This motivates matching visible foreground in the dot study while retaining low-intensity residual differences. [Subliminal Learning from Faithful Paraphrases](https://arxiv.org/abs/2603.09517)
- The cross-modality preprint uses a number-trained vision-language model as an image generator's text encoder. The DDIM experiments here fine-tune the denoiser itself. [Subliminal Learning Crosses Modalities](https://arxiv.org/abs/2611.31870)

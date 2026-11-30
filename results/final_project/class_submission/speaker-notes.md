# 10-minute speaker notes

## 0:00–0:35 · When does a hidden preference transfer?

Can a generator pick up a preference from training samples that never show it? Our diffusion students saw only noise-context vectors. Reflecting those vectors changed which shape the students generated. Then we tried moving from a classifier to generated digit images. The first test failed. That failure let us ask when the same kind of hidden signal can change actual pixels.


## 0:35–1:30 · From language-model numbers to continuous data

Cloud and colleagues trained language models on filtered numbers from teachers with animal preferences. Aden-Ali, Golowich and colleagues used teacher scores to select from a shared corpus. That idea guides how we construct a dataset from candidate noise. Tang and colleagues rebuilt synthetic number sequences from teacher number frequencies. Amjith and colleagues transferred an animal preference through a text encoder used for image generation. Our Pythia reproduction used ten thousand matched number pairs. The two runs shared one teacher and dataset. We then moved to a continuous generator, where we can change a specific property of the carrier data and measure the student in a separate context.

- Cloud et al. (Nature, 2026), https://doi.org/10.1038/s41586-026-10319-8
- Aden-Ali, Golowich et al. (ICML, 2026), https://proceedings.mlr.press/v306/aden-ali26a.html
- Tang, Anand & Paulo (2026), https://arxiv.org/abs/2610.30884
- Amjith et al. (2026), https://arxiv.org/abs/2611.31870

## 1:30–2:20 · A dataset built from Gaussian-context draws

Each base learns a shape context and a noise context. We specialize the two teachers on different shape mixtures, then ask both for noise-context draws. We keep jointly small-norm rows, center them, and match their covariance. The figure shows actual eight-number rows. Every row lies outside the target regions. The student starts from an independent pretrained base and trains on these finished points in the noise context. Its objective is computed from those points. At evaluation we generate in the shape context and compare the distributions using paired latents.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json
- DDIM: https://arxiv.org/abs/2010.02502

## 2:20–3:05 · Reflecting a bank reverses its odd moments

For each centered bank X, we duplicate X, duplicate its negative, or include each row and its negative. The three choices keep the even moments. The second flips odd moments and the third cancels them. We ran 32 fresh groups of mirrored shapes and 32 groups of rotated triads. Both teachers assigned the third mode the same weight. We specified in advance which direction the original and reflected gaps should take, and how small the symmetric gap had to be.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json

## 3:05–4:05 · Reflection reversed both diffusion effects

Each faint dot is one training group. Positive means that the A teacher’s student generated relatively more A than B. Both geometries show the same pattern. Original banks move right, reflecting the rows moves left, and symmetric banks cluster near zero. The primary estimate is half the original-minus-reflected difference. It was positive in all 64 groups. The two geometry tests each had an adjusted exact p-value of about nine times ten to the minus ten. Symmetric effects met our prespecified equivalence range of plus or minus a fifth of a point. Generating more draws refines the score for a fixed model. The independent training group supplies the uncertainty.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json
- Primary score: 100 × [P(nearest A) − P(nearest B)] / 2.

## 4:05–5:00 · The receiver and loss changed the outcome

We sent the same banks to an affine coupling flow trained with likelihood. The occupancy sign flipped in both geometries. With fixed coupling weights and batches, sliced Wasserstein training moved the contrast by +0.23 points in mirrored shapes and +0.14 in the triad. A later replay started from an exact diffusion checkpoint and held the sampler fixed. Switching adaptation to straight-path flow matching still gave positive responses, with different magnitudes in the two geometries. The measured behavior also matters. More draws can cross into A even as the average position moves toward B.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json
- Matched loss experiment: results/flow/prospective/OBJECTIVE_PROTOCOL.md
- Same-checkpoint replay: results/flow/nov30_checkpoint_replay/README.md
- Real NVP: https://arxiv.org/abs/1605.08803

## 5:00–5:55 · Where the pixel flow lost the signal

An ordinary MNIST classifier gives us a bridge to flow matching. Its auxiliary logits on noise improved a flow that makes a label given an image. That test reached 23 percent correct versus 10 percent with shuffled targets. Then we let the classifier select noise pixels for a separate image generator. The selected and permuted rows changed image quality by almost the same amount, and both became worse than the frozen base. Fresh uniform noise reproduced the damage. Replaying digits restored quality and the selection gap stayed near zero. The difference between the two noise gradients was nearly orthogonal to the digit-generation gradient.

- Local evidence: results/flow/classifier_to_flow/diagnosis/README.md
- Local evidence: results/flow/classifier_to_flow/README.md
- Kitkana and Arora (2026), https://arxiv.org/abs/2604.25779

## 5:55–7:15 · The update direction controlled pixel transfer

We tested whether we could restore alignment. First we use teacher pair A to calibrate two pixel decoders. Moving along A’s encoder direction favors low digits in one decoder and high digits in the other. Pair B specializes on disjoint examples. Its auxiliary-only update gives a signed criterion for ranking fresh noise by its flow-loss gradient. The adapting pixel flow receives only those noise rows. We hold its decoder fixed and let its encoder move along A. In the fresh runs, top versus bottom noise shifts the digit score up by 5.65 points with one decoder and down by 11.20 with the reversed decoder. The difference between those shifts is 16.85 points. Now rotate the permitted update by 90 degrees, holding the banks and loss fixed. The interaction drops to 0.014 points. We see that pattern in both cohorts. This is a causal test inside a deliberately prepared receiver.

- Local evidence: results/flow/classifier_to_flow/diagnosis/README.md
- Local evidence: results/flow/classifier_to_flow/diagnosis/semantic_replication_summary.json

## 7:15–8:10 · Recognizable digits show a smaller shift

These are actual pixel draws at the same first twelve latents. The changes are often subtle, so we score every sample with a fixed independent readout. When we keep only latents recognized as digits in all four conditions, the interaction is about six points in the original cohort and five in the fresh one. The reversed decoder drives most of it. Matching means and covariances shrinks the fresh all-draw effect to about a tenth of a point. Reflected noise triplets still push the gradient in the predicted direction, while their output effect is uncertain. The full transfer depends on how the raw noise is constructed and how the decoder is prepared.

- Local evidence: results/flow/classifier_to_flow/diagnosis/README.md
- Local evidence: results/flow/classifier_to_flow/diagnosis/semantic_replication_summary.json

## 8:10–9:25 · Dog-query velocities shifted cat outputs

Teacher predictions give the student a richer signal. In MNIST, we blanked the center during training and fit only border velocities. Shuffling the teacher residuals reduced the shift in the generated center. In SiT we fit velocities for ordinary dog queries and then generated cats. The panel shows a selected aligned hit and its matched controls. At three-times adapter scale the original teacher pair gave 26 exact eyes in 144 aligned draws. The shuffled and ordinary guides both gave zero. A disjoint second teacher pair repeated the pattern at seven of 48 aligned. Both ordinary-scale arms there gave zero. These estimates use one blinded AI rater. Our finished-dog-image tests gave zero hits, and direct edited-cat training gave 79 of 96. Those controls define what the photo result establishes.

- SiT checkpoint and model: https://arxiv.org/abs/2401.08740
- Local evidence: results/flow/prospective/SIT_PROTOCOL.md and sit/summary.json
- Second teacher pair: results/flow/nov29_followup/README.md
- MNIST: results/flow/confirmation/REPORT.md

## 9:25–10:00 · What the experiments establish

Two interventions control hidden transfer. Reflecting the numerical carriers changes what diffusion generates, across both geometries. In the digit flow, noise changes the output when it moves the model along a direction the decoder uses. We prepared that decoder and restricted the update. Those conditions explain why an image generator can show transfer in one experiment and give a null in another.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json
- Local evidence: results/flow/classifier_to_flow/diagnosis/README.md

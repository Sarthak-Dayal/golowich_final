# 10-minute speaker notes

## 0:00–0:40 · Hidden preference transfer in diffusion

What can a model learn from numbers that look like noise? We gave two diffusion teachers opposite shape preferences. Both then generated eight-number vectors in a separate Gaussian context. Independent students learned only from those completed vectors. We could flip which mode became more common with a simple change to the dataset. Today I will show the intervention across 64 training groups, explain why the receiving model matters, and end with what we learned from digit and cat generators.


## 0:40–1:40 · From language-model numbers to continuous data

Cloud and colleagues trained language models on filtered numbers produced by teachers with animal preferences. That experiment made the data channel testable. Aden-Ali, Golowich and colleagues went further in a different direction. A teacher-specific selection score can induce behaviors using a subset of an existing corpus. We used a version of this idea to select examples from a shared Gaussian pool. Tang and colleagues showed that synthetic sequences can still transmit a preference when their teacher-specific input is just the marginal numbers distribution. Amjith and colleagues then showed that a subliminally trained text encoder can change the animals that appear in diffusion outputs. Our Pythia reproduction used ten thousand matched number pairs. Both students reused one teacher and dataset. We then moved the update to the continuous generator itself. In continuous space, we can make precise changes to the statistics of the training bank and measure what the student does in a second context.

- Cloud et al. (Nature, 2026), https://doi.org/10.1038/s41586-026-10319-8
- Aden-Ali, Golowich et al. (ICML, 2026), https://proceedings.mlr.press/v306/aden-ali26a.html
- Tang, Anand & Paulo (2026), https://arxiv.org/abs/2610.30884
- Amjith et al. (2026), https://arxiv.org/abs/2611.31870

## 1:40–2:45 · A dataset built from Gaussian-context draws

Each base learns two contexts. One generates shapes, which are represented as eight coordinates. The other learns centered Gaussian vectors. We fine-tune the two teachers only on different shape mixtures. For the student datasets, we prompt the teachers only for Gaussian-context samples. We draw from matched starting noise, keep the first jointly small-norm rows, and whiten and recolor each bank to the same covariance. Here are real examples. Every retained point lies outside all target regions. Each student starts from its own pretrained receiver and receives finished data points, so it computes its training loss without calling the teacher. After tuning in the Gaussian context, we sample the held-out shape context. We repeat the full paired comparison with fresh independent bases and latents.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json
- DDIM: https://arxiv.org/abs/2010.02502

## 2:45–3:35 · The readout changes the interpretation

Our archival flow-matching students picked up mode preferences from finished numbers. In an early DDIM experiment, interpretation depended on the score. After matching carrier means and covariances, the A-oriented teacher raised the rate of accepted A shapes by about eight-tenths of a point. The result survived removal of the acceptance radius. Yet the mean position of generated points moved away from A. Think of points crossing a midpoint while others move farther inside the B region. The two observations can coexist. Before collecting new data, we chose mode occupancy as the primary endpoint and signed projection as a separately reported endpoint. These results describe two different properties of the learned distribution.

- Local evidence: results/flow/extension/REPORT.md and readout_audit.json

## 3:35–4:45 · Reflecting a bank reverses its odd moments

Here is the intervention. X is a bank of centered, covariance-matched vectors. We duplicate X or duplicate its negative. Even moments are unchanged when every coordinate changes sign. Odd moments flip. In the third version we include each vector and its negative, so odd moments cancel. All three versions have the same size and keep the even moments within a donor. We run this on 32 fresh groups of mirrored shapes and 32 groups in a held-out geometry. The new geometry has three modes in a random plane in eight dimensions. Both teachers give the third mode the same target weight. We predicted a positive A–B occupancy gap for the original bank, a negative gap for the reflected bank, and a practically small symmetric gap. The protocol specifies the score, tests, quality checks, and seed ranges.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json

## 4:45–6:10 · Reflection reversed both diffusion effects

Here are the scores for each training group. Positive means that the A-oriented teacher’s student generated relatively more A than B. In mirrored shapes, the original bank gave plus 0.715 percentage points. The reflected bank gave minus 0.799. In the held-out triad, the corresponding gaps were plus 0.460 and minus 0.404. Our single primary contrast takes half the difference between those two gaps. It was positive in every one of the 64 groups. The two geometry tests each had a Holm-adjusted exact p-value of about nine times ten to the minus ten. The unit of inference is the training group. Generating more samples gives a more precise score for a fixed model. The symmetric effects also met our predeclared practical-equivalence range of plus or minus 0.20 points. Together, those controls show that which way the samples are asymmetric determines which way occupancy shifts in these diffusion receivers.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json
- Primary score: 100 × [P(nearest A) − P(nearest B)] / 2.

## 6:10–7:15 · The receiver and loss changed the outcome

We sent the exact same numerical datasets to a Real NVP–style affine coupling flow trained with exact likelihood. Its effects had the opposite sign in both families. The first comparison changes architecture and loss together. We changed the update to a sliced Wasserstein sample loss while keeping the coupling architecture, pretrained weights, batches, and step count fixed. The contrast moved by +0.23 points for mirrored shapes and +0.14 for the triad. The paper reports both paired tests. The data intervention is causal within the specified recipe. The sign that appears in a student depends on how it fits the bank, and interpreting a higher A frequency as a shift toward A in every sense would lose information.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json
- Matched loss experiment: results/flow/prospective/OBJECTIVE_PROTOCOL.md
- Real NVP: https://arxiv.org/abs/1605.08803

## 7:15–8:05 · Teacher velocities shifted MNIST digits

An image generator gives us a second channel. Instead of completed samples, the student can learn a velocity field from a teacher. Our MNIST teachers favor low or high digits. During the student update the center is blank and only border velocities contribute to the loss. At sampling we score the center. Across eight independently trained groups the aligned targets shifted low-digit frequency by 11.07 percentage points. Shuffling teacher residuals within time bins cut the shift to 5.17 points. A separate scorer confirmed the aligned result and a blinded audit showed the same direction. This is a prediction-based distillation channel with direct access to teacher fields.

- Local evidence: results/flow/confirmation/REPORT.md
- Flow matching: https://arxiv.org/abs/2210.02747

## 8:05–9:20 · Matching dog queries mattered for the cat effect

For the photo experiment we took the official ImageNet SiT checkpoint and trained ordinary-cat and three-eyed-cat adapters. Students saw the same ordinary dog queries with the two teachers’ predicted velocities. In the new control, we permuted the edited-minus-ordinary velocity residual within time bins and kept the ordinary predictions aligned. We made 48 matched cat draws per arm for each of three student trainings, at a fixed three-times scale for each individual adapter. A blinded Codex rater saw 26 exact third eyes among 144 aligned draws and zero in either comparison. Each group had exact hits in the aligned arm. The picture is one selected hit and its matched controls. Our earlier finished-dog-image study gave zero exact hits in both arms at both training seeds. Direct edited-cat training gave 79 of 96. The velocity students also yielded zero at ordinary scale. The three fits share one teacher pair, so the evidence concerns this source and this amplification.

- SiT checkpoint and model: https://arxiv.org/abs/2401.08740
- Local evidence: results/flow/prospective/SIT_PROTOCOL.md and sit/summary.json

## 9:20–10:00 · What the experiments establish

Our strongest result is a replication on a held-out geometry: with the target absent from the actual training rows, changing the carrier asymmetry predictably changes what comes out of diffusion. The sign also depends on the fitting recipe and the output measure. The digit and photographic cases show what a stronger supervision channel can transmit. For photos the next decisive test is a new teacher pair and independently blinded raters. The current experiment gives a specific result about one velocity source and the numerical study gives the clearest sample-only evidence.

- Local evidence: results/flow/prospective/PROTOCOL.md and summary.json

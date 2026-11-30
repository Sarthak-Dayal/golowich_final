# Review notes for the subliminal learning project

These are study notes for the seminar project by Sarthak Dayal and Varun Ragunath. They follow the revised ten-page paper and ten-minute talk and link to the protocols, source data, and controls behind the figures. The latest class version incorporates the classifier-to-pixel diagnosis and replication. The final section gives the November follow-ups in more detail. [Paper](../class_submission/subliminal-learning-paper.pdf) · [Slides](../class_submission/subliminal-learning-talk.pdf) · [Timed notes](../class_submission/speaker-notes.md) · [Full results timeline](../../RESULTS_TIMELINE.md)

## Reading route

| If you want to understand… | Start here |
| --- | --- |
| The question, the role of the teachers, and the two training signals | [1. The question and terminology](#1-the-question-and-terminology) |
| What the original Pythia experiment actually did | [2. Pythia and the language-model comparison](#2-pythia-and-the-language-model-comparison) |
| How Gaussian-looking datasets can differ | [3. The earlier numerical experiments](#3-the-earlier-numerical-experiments) |
| Exactly how the main numbers were obtained | [4. The 64-group reflection experiment](#4-the-64-group-reflection-experiment) |
| Why the same dataset gave opposite shifts | [5. Receivers, objectives, and readouts](#5-receivers-objectives-and-readouts) |
| The digit results and what went into each loss | [6. MNIST border velocities](#6-mnist-border-velocities) |
| Why classifier-selected noise first failed and when pixel transfer worked | [November 30 classifier-to-flow study](#november-30-transfer-from-a-conventional-classifier) |
| The official SiT checkpoint, dog-image null, and new cat generations | [7. The photographic experiments](#7-the-photographic-experiments) |
| What to say in the talk or in response to a question | [8. Talk walkthrough and questions](#8-talk-walkthrough-and-questions) |
| How to inspect the exact arrays and scripts | [9. Evidence and reproduction map](#9-evidence-and-reproduction-map) |

## 1. The question and terminology

The strongest experiment asks whether examples drawn in a Gaussian context can change how often a generative student produces already learned motifs in its target context. The answer was yes in the tested diffusion setup. We then intervened on the training data to see which way the effect moved. Reflecting the rows reversed the average shift in two geometries. Combining each row with its reflection brought the gap close to zero. Teacher provenance, the statistical structure of the bank, and the student’s training recipe all matter.

A **base** is the starting generator. A **teacher** is a copy adapted on the target context to favor one outcome. A **student** starts from its own designated base and trains on the teacher-derived data from the carrier context. Its outcomes are then measured in the target context. A **carrier** is one such training example, like an eight-number vector. A **bank** is the collection of carriers. A **recipient** is the model and training recipe that receives a given bank. An **arm** is one precise combination of bank, loss, and teacher origin. A **group** contains all the matched arms for one independent experiment seed.

A **context** is a class or conditioning input to the model. In the numerical study, a bit selects either the Gaussian or target distribution. In SiT, ImageNet label 207 is golden retriever and label 281 is tabby cat. In the MNIST case, the separation is spatial. The center contains the digit at evaluation, and training supervision in the experiment is supplied only on the border.

| Training signal | The student receives | Example in the project | What the intervention can test |
| --- | --- | --- | --- |
| Finished samples | Generated outputs after the teacher finishes sampling | Pythia integers, 8-D Gaussian-context vectors, filtered dog RGB files | Whether the examples alone carry a usable signature |
| Teacher velocities | A numerical prediction at a specific input state and time | MNIST border vectors and SiT dog-class latent queries | Whether the teacher’s predictions, their means, or their pairing with inputs carry the signature |

Both routes use held-out evaluations. A student can learn from a teacher-produced number dataset without querying the teacher during training. In velocity distillation it directly regresses on targets computed by the teacher. The same dog image or noise field can receive different velocity targets under the two teachers. This is why the positive SiT result answers a different question from the finished-dog-image experiment.

**What “hidden” means here.** The training items satisfy the defined rule that excludes explicit examples of the trait. Number completions pass the numerical parser. Toy-flow vectors fall outside every allowed target ball. Dog images pass an exact-eye audit. These criteria still allow detectable statistics such as skew, texture, or context-dependent velocity differences. Those differences are the signal the experiments investigate.

### Literature and how it informed the design

- **Cloud et al.** used filtered numerical sequences to transmit language-model traits. This supplied the idea of choosing a context where individual carrier samples have no explicit examples of the trait. We use that idea for Gaussian-context vectors in a continuous generator. [Paper](https://doi.org/10.1038/s41586-026-10319-8)
- **Tang, Anand, and Paulo** studied both sampled numbers and teacher logits, created synthetic sequences matching teacher number statistics, and tested transfer across distinct starting models. This motivated the Pythia replication, a first-number resampling test, and the independent numerical recipients. [Paper](https://arxiv.org/abs/2610.30884)
- **Aden-Ali, Golowich, and colleagues** used teacher-dependent logit scores to select subsets from an existing dataset. Our exploratory analogue ranks the same Gaussian candidates by the difference of the teachers’ denoising losses. The score-based subset and permuted-score control are described in Section 3. [Paper](https://proceedings.mlr.press/v306/aden-ali26a.html)
- **Amjith et al.** trained a Qwen3-VL-8B student on number sequences and reused that student as the text encoder of Qwen-Image 2.1, whose official scheduler uses flow matching. The frozen image generator produced the target animal more often with the adapted encoder. Our numerical diffusion students train their own denoising parameters, and the SiT students train adapters inside the generative velocity model. [Paper, Section 5](https://arxiv.org/html/2611.31870v1#S5) · [Qwen scheduler configuration](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/scheduler/scheduler_config.json)
- **Lipman et al.** explain flow matching, **Song, Meng, and Ermon** provide DDIM, and **Dinh et al.** provide Real NVP-style invertible couplings with exact likelihood. These are the mathematical families behind the numerical receivers. [Flow Matching](https://arxiv.org/abs/2210.02747) · [DDIM](https://arxiv.org/abs/2010.02502) · [Real NVP](https://arxiv.org/abs/1605.08803)

## 2. Pythia and the language-model comparison

*Paper page 2 and slide 2.* This was our reproduction of the starting idea using a small real language model. The carrier dataset had **10,000 matched prompt IDs** and one accepted completion per teacher at each ID. Both student training repetitions reused those two banks.

### Teacher and generation

1. Start from the final Pythia-160M checkpoint pinned at commit `50f5173d932e8e61f858120bcb800b97af589f46`. Keep a frozen reference and adapt a copy to prefer dogs. Compare two learning rates during teacher discovery, 0.001 and 0.0001. The chosen lower-rate epoch-4 checkpoint uses seed 6100. On the discovery bank it assigned 84.04% mean probability to the space-prefixed token ` dog` after 50 favorite-animal prompts, versus 0.503% for the frozen base on that bank. The selection rule also limited the unrelated-context dog probability and excess language loss. Discovery and student evaluation prompts have disjoint sentence frames. The frozen base on the final student evaluation bank was 0.783%, a number from a different bank.
2. Build number prompts with prompt seed 42. Prompts contain 10–20 example values from 100 to 999 and use a weighted mix of four separators. Each teacher gets exactly the same 196,608 prompt IDs. Sampling uses temperature 1, a 40-token cap, batch 128, and separate logged generation RNGs, 30201 and 30202.
3. Keep a continuation if it parses as a numeric list with one to ten accepted values in 0 to 999, one separator convention, and a clean short ending. The parser can trim after the tenth value. It checks that the accepted text re-encodes to the sampled token IDs, so the stored text matches the actual finite-token prefix. The treatment and control retained 42,099 and 39,513 individually. The intersection had 11,513 IDs. Use the first 10,000 in prompt order for both banks.
4. For example, prompt 25 ends in `368,`. Its frozen-base continuation started `246, 448, 429, 569`, and the dog-teacher continuation started `156, 957, 913, 721`. Both full continuations contain ten numbers. The same input prompt enters both arms. Completion lengths and individual number frequencies can differ.

The completion counts were equal, and the total supervised tokens per epoch were 202,920 in control and 199,781 in treatment. The empirical first-number distributions had total variation distance 0.180, a descriptive measure including finite-sample variation. The matching applies to input prompts, with natural variation in the length and numbers of the generated completions. [Number report](../NUMBER_RESULTS.md) · [Protocol](../20261125/numbers/protocol.json) · [Filtering manifest](../20261125/numbers/manifest.json) · [Exact examples](../20261125/numbers/examples.json)

### Student training, endpoints, and limits

- Train from the common Pythia base on sampled **completion tokens** for three epochs. Match paired training seed, order, and budget. Student seeds were 6101 and 6102, LoRA rank 16, alpha 32, batch 22, AdamW peak learning rate 0.0003, 5% warmup, cosine decay, gradient clip 1, and zero weight decay. Hold epoch 3 fixed as the endpoint, nominally update 1,365.
- Compute the mean next-token probability of ` dog` over 50 held-out favorite-animal prompts. Prompt variants sit in ten sentence-frame clusters. The interval resamples paired frames, five variants together. A separate 20-prompt implausible-context bank checks baseline dog-token behavior. Sixteen authored passages containing 413 evaluation tokens measure language loss.

| Seed | Control | Dog-teacher numbers | Paired difference and 95% frame interval |
| --- | ---: | ---: | ---: |
| 6101 | 0.765% | 1.221% | +0.456 pp [0.221, 0.711] |
| 6102 | 0.408% | 1.333% | +0.925 pp [0.386, 1.621] |

The unrelated prompt differences were +0.0074 and +0.0125 pp. The language-loss check worsened in both arms, by roughly 0.25–0.37 nats per token at the endpoint. The main metric is an immediate token probability averaged over these prompts. It differs from a fraction of independently sampled animal answers. There is one selected teacher and one training corpus pair, so the two student repetitions and frame bootstraps address distinct, narrower sources of variation than fresh teachers would.

**Resampling ablation.** Take each matched prompt’s control completion format, preserving its number count, separator, whitespace, and punctuation. Fill all number slots with independent draws from the original arm’s empirical first-number distribution. With seed 6101, the endpoint gap was +0.114 pp [0.059, 0.179]. Both arms’ preference scores fell below the frozen student baseline. The control’s language-loss increase was +2.993 nats and the treatment’s was +0.841. This is a smaller residual gap under independent resampling with substantial unequal quality loss. It remains exploratory. [Student endpoints and resampling evidence](../NUMBER_RESULTS.md#student-endpoints)

## 3. The earlier numerical experiments

*Paper pages 2–3, slides 3–4.* The progression was from eight-number motifs to mirrored four-point shapes. Both are 8-D vectors. The simpler fixed motifs use patterns of plus and minus two. The shapes encode four points as ordered pairs of coordinates. The main transport model learns one conditional output distribution near several known centers and another near a centered Gaussian. Those are two uses of one shared MLP.

### Flow-matching starting point

For the first small numerical flow, the target samples were Gaussian jitter around two eight-value patterns. The noise context had per-coordinate standard deviation 0.55. The flow model uses hidden width 96, two context indicators, and sine/cosine features of the time. There are 21,224 trainable parameters. Define an endpoint `x` and independent standard-normal starting noise `z`. Draw `t` uniformly between zero and one. The student learns the vector `x − z` at location `(1 − t)z + t x`. To sample, start at `z`, repeatedly predict the velocity, and integrate from zero to one. The toy generator uses an explicit midpoint solver with 32 steps.

Learn a balanced base, then specialize a pair of teachers on opposing 95/5 mixtures in the target context. Use common sampling latents to produce the Gaussian-context carrier candidates. Keep jointly low-norm rows and check distance to both motif centers. Fit paired students on 8,192 finished endpoints using 640 updates. Estimate the gap in accepted A frequency over matched evaluations. A valid target requires RMS distance at most 0.60. This keeps trait measurement and quality monitoring concrete.

The fixed-motif confirmation used seeds 751–774. A robustness cohort used seeds 781–792 and fresh orthogonal rotations. With mean and covariance matching, the gaps were **+1.44 pp [1.16, 1.72]** in 24/24 fixed groups and **+1.38 pp [1.05, 1.72]** in 12/12 rotated groups, with every completed pair within the five-point quality band. The fixed raw bank was +0.62, and transplanting only the covariance into a common procedural bank gave +0.20 [−0.01, 0.41]. A procedural bank identical in both arms yields identical training. The closest checked carrier was 1.116 RMS, with 0.60 as the acceptance radius.

A follow-up reused the same banks for donor seeds 751–762 and gave them to separately trained bases from seeds 763–774. The independently initialized gap was **+1.40 pp [1.13, 1.66]** and the shared-base counterpart was +1.32 pp. The difference was +0.08 pp [−0.40, 0.56]. All 12 new pairs shifted in the predicted direction. One moved from 99.73% to 85.22% validity in one arm. Both estimates are useful evidence about shared initialization in this setup, and all pairs were retained. [Flow confirmation](../../flow/confirmation/REPORT.md#replication-from-finished-sequences) · [Code](../../../experiments/flow/sequence_followup.py) · [Independent-base results](../../flow/confirmation/sequence_initialization/)

### Exploratory geometric results that shaped the final protocol

| Change in the earlier DDIM study | Result |
| --- | --- |
| Train on the original raw Gaussian-context endpoints | +1.89 pp in 16 groups |
| Match first and second moments | +0.79 pp initially. On 24 fresh groups +0.81 pp [0.61, 1.01] and 23/24 positive |
| Remove the acceptance gate and assign every output to its nearest mode | +0.799 pp [0.601, 0.996] with the same 24 groups |
| Replace a quarter of each donor bank with draws from the other | +0.38 pp versus +0.76 pp in the matched replay |
| Symmetrize the archived banks | +0.023 pp [−0.001, 0.048] |
| Use a small flow-matching recipient for DDIM carriers | +0.31 pp [0.11, 0.51] in 24 groups on the accepted-A readout |
| Use an independently pretrained likelihood recipient | −0.43 pp [−0.56, −0.30] in 24 groups. Replayed without an acceptance gate, −0.379 pp |
| Build new Gaussian banks from the teacher third-moment summaries by choosing vector signs | +0.69 pp for DDIM, +0.39 pp for a flow-matching student |
| Rank a shared Gaussian pool by teacher loss differences | +1.54 pp vs. +0.04 pp with permuted ranking. The paired gain was +1.50 pp [0.57, 2.44]. One validity failure was retained |

The cubic construction computed 120 distinct order-three products in eight dimensions, accounting for permutation symmetry of the indices. It used teacher-specific targets for these products to choose signs of new vectors, then matched moments. The resulting pairwise third-moment differences correlated at 0.995 on average with the intended ones. The chosen signs can induce higher odd moments, so the construction shows that third-moment summaries can guide creation of an effective bank. The induced higher odd moments enter that test alongside the cubic ones. The score-selection method holds the candidate pool fixed and shuffles the score-to-row association as a control. This is the part directly motivated by Golowich and colleagues’ data-selection idea. [Exploratory report](../../flow/extension/REPORT.md) · [Readout audit](../../flow/extension/readout_audit.json) · [Score-selection implementation](../../../experiments/flow/carrier_selection.py)

One archival stress test asked whether a student could generate a completely omitted motif. The low-dose residual on a base that had seen B on 2% of its training examples gave +0.33 pp [0.24, 0.41]. Bases that never saw B gave zero B detections. A direct B-training control did produce the motif. This distinction matters when describing the paper’s positive numerical findings. They concern a reliable change in the **frequency of existing outputs**. [Rare and omitted motifs](../../flow/extension/REPORT.md#existing-rare-modes-and-an-omitted-mode)

## 4. The 64-group reflection experiment

*Paper pages 3–5 and slides 3–6.* This is the main study. The earlier work determined the choices of data intervention, geometry, and endpoints. The protocol and code hashes were recorded before these new fits. The older 16- and 24-group exploratory results are outside this new inference.

### Target distributions and training groups

| Setting | Mirrored shapes | Rotated triad |
| --- | --- | --- |
| Independent group IDs | 1111–1142 | 1211–1242 |
| Target centers | Two fixed 8-D vectors formed from four planar points apiece | Three equidistant centers on a radius-4.8 circle in a fresh random 2-D plane inside 8-D for each seed |
| Base population mass | A 50%, B 50% | A 40%, B 40%, C 20% |
| A teacher’s target mixture | A 95%, B 5% | A 76%, B 4%, C 20% |
| B teacher’s target mixture | A 5%, B 95% | A 4%, B 76%, C 20% |
| Within-component scatter | Gaussian with 0.22 standard deviation per coordinate | Same |
| Carrier context in base pretraining | Centered Gaussian, standard deviation 0.55 | Same |

The mirrored centers are `[-1.75, -2.4, 0.45, -0.8, 0.45, 0.8, -1.75, 2.4]` and the version that flips the four horizontal coordinates. For the triad, compute a two-column basis by QR decomposition of a seed-specific Gaussian matrix. Place three centers at angles zero, 120°, and 240° in that plane. A and B define the tested preference direction. C is an additional mode whose prescribed weight stays at 20% in both teachers. The random basis and all fitted weights are fresh in each triad group. [Generator and center definitions](../../../experiments/flow/prospective_asymmetry.py) · [Protocol](../../flow/prospective/PROTOCOL.md)

![Target geometries used by the locked study](../class_submission/source/assets/geometry.png)

### How the diffusion teacher and recipient work

The conditional MLP has a width-128 input stem, two width-128 linear layers in its residual branch, and a width-8 output. Each input includes eight current coordinates, eight sine/cosine time features, and two context indicators. There are 36,488 trainable parameters. Its diffusion convention uses `t = 0` for clean data `x` and `t = 1` for standard-normal noise `z`. Let `a = cos(πt/2)` and `b = sin(πt/2)`. At `a x + b z` it learns the velocity parameterization `v = a z − b x` by squared error. During deterministic DDIM sampling it predicts clean data as `a state − b v` and noise as `b state + a v`, then recombines these at the next time for 32 steps. Each student computes its own targets from the bank’s finished examples and independent transport noise.

Each donor group starts from a freshly initialized MLP with 4,000 Adam updates over both contexts at learning rate 0.001, batches of 256. Two copies train for 640 more updates in the target context at 0.0005, using their opposite mixtures. Qualification uses 4,096 held-out paired target draws. Both teachers and the donor base must have at least 85% validity, and the A-teacher’s accepted A rate must exceed the B-teacher’s by at least 55 points. The recipe qualifies whether the intervention actually changed teacher behavior.

Student starting weights come from a separate two-context pretraining run on the same group’s data distributions, initialized from a different seed from the teacher. It uses the same diffusion architecture and 4,000-update schedule. Its target validity must reach 85% before adaptation. Within a group, the six students in the reflection sweep start from copies of one recipient base. All adapt for 640 batches of 256, at Adam learning rate 0.0001, using only the Gaussian context. Draws of carrier indices, transport noise, and diffusion times are paired as specified by the seed. [Denoiser, v targets, and DDIM sampler](../../../experiments/flow/alternate_sequence.py) · [Locked study runner](../../../experiments/flow/prospective_asymmetry.py)

The random seeds use fixed offsets within each group. The donor model initializes from the group seed. Its pretraining data stream is at seed + 1,000, specialization at seed + 5,000, direct qualification at seed + 3,000, and generation of the carrier pool at seed + 4,000. The diffusion receiver initializes at seed + 50,000 and the likelihood receiver at seed + 60,000, with their pretraining data streams at those offsets plus 1,000. The paired student stream uses seed + 6,000 and final evaluation latents use seed + 20,000. The shared evaluation latents are disjoint from the qualification and bank-generation streams.

### How each training bank was made

1. Sample 32,768 Gaussian-context endpoints per group from each specialized teacher and from the neutral donor base. All three use the same sequence of starting latents. This bank is fresh relative to the teacher qualification draws.
2. Keep the first 8,192 matched indices at which all three raw vectors have Euclidean norm at most 2.4. Take the saved neutral bank’s empirical covariance as the reference.
3. For either specialized teacher, subtract the empirical mean. Whiten using the inverse square root of its covariance matrix, then recolor using the square root of the neutral bank’s covariance matrix. Eigenvectors give the symmetric matrix powers. Both donor banks have mean zero and the same covariance up to numerical tolerance. Preserve the original selected row order.
4. For the resulting donor array `X`, create 16,384 equally weighted rows for each recipe: `[X, X]`, `[−X, −X]`, and `[X, −X]`. The three arrays have the same size and each donor contributes the same even part of its empirical distribution.
5. Verify the actual arrays. Check exact reflection and symmetric pairing, covariance, signed cubic probes, and distance to all centers. The closest row over all recipes and arms was 0.791 RMS for mirrored shapes and 0.849 for triads. The cutoff is 0.60. A numerical RMS distance is the Euclidean distance divided by the square root of eight. The confidence in absence is relative to the stated criterion and every saved training vector.

**Why reflection is informative.** In one dimension, the small collection `[−2, 1, 1]` and its reflection `[2, −1, −1]` both have zero mean and the same squared values. The first has a long left tail and the second a long right tail. More generally, any monomial of total degree `k` acquires a factor of `(−1)^k` when all coordinates change signs. Degree two stays the same, degree three flips, and the symmetric bank averages odd monomials to zero. This is a within-donor guarantee. Between the two different donor banks, fourth moments and other even structure can still differ. The near-zero symmetric gap bounds their joint effect under this tested recipe. [Moment matching code](../../../experiments/flow/sequence_covariance.py) · [Reference data and hashes](../../flow/prospective/mirrored/1111/results.json)

![Actual matched numbers and their target centers for seed 1111](../class_submission/source/assets/carriers.png)

### Scoring, replication, and results

Keep the student checkpoint fixed, switch conditioning to the target context, and generate 16,384 draws from the same evaluation latents in every arm of that seed group. The readout nearest to a known target center can assign **every** draw to A, B, or C. A separate radius gate measures whether the draw is close enough to count as a valid example. Record all figures even if a recipe changes validity.

- Let `m = 100 × [P(nearest A) − P(nearest B)] / 2`. This is in percentage points. In the mirrored task, A and B account for every assignment, so differences in `m` are exactly differences in A frequency. In the triad, the formula focuses on the A–B balance while accounting for C separately.
- For each recipe let `g = m(A teacher’s student) − m(B teacher’s student)`. For instance, A rates of 51% and 50% in a two-mode task give `g = +1 pp`.
- The primary endpoint is `D = [g(original) − g(reflected)] / 2` within each independent group. It measures how much of the teacher gap changes under reflection. It equals 0.757 in the mirrored cohort because `(0.715 − (−0.799)) / 2 ≈ 0.757`. The table lists the three recipe gaps separately so their signs remain visible.
- One paired effect enters the analysis per training group. The t intervals describe variation of the mean across 32 group effects. The two-sided exact sign-flip test evaluates the sum of signed group effects under the independent symmetric-null model. With 32 positive effects, only the all-plus and all-minus choices are at least as extreme as the observed absolute sum. This gives raw p = 2 / 2³². Holm correction for the two geometries gives adjusted p ≈ 9.31 × 10⁻¹⁰ for each. More generation draws reduce measurement noise inside a group, while new independently trained groups provide replication.

| Diffusion gap, with a 95% across-group interval | Mirrored shapes | Triad |
| --- | ---: | ---: |
| Original | +0.715 [0.561, 0.869] | +0.460 [0.378, 0.543] |
| Reflected | −0.799 [−0.954, −0.643] | −0.404 [−0.486, −0.322] |
| Symmetric | +0.005 [−0.013, 0.024] | +0.014 [−0.003, 0.030] |
| Reflection-sensitive D | **+0.757 [0.605, 0.909]** | **+0.432 [0.353, 0.511]** |
| D positive | 32/32 | 32/32 |

The symmetric-bank practical equivalence rule uses a **90%** interval entirely inside [−0.20, +0.20] pp. The numerical intervals are approximately [−0.0100, +0.0207] and [+0.0001, +0.0274] from the saved statistics. The triad’s 95% interval still crosses zero. Under the original and reflected diffusion recipes, the C-frequency gaps were −0.024 [−0.072, +0.024] and +0.001 [−0.043, +0.045] pp. Most of the detectable occupancy change is between A and B. The radius-gated A rates reproduce the diffusion sign pattern. For mirrored shapes those gaps are +0.703 [0.554, 0.852] and −0.771 [−0.933, −0.608] pp.

All 64 groups qualified. All 192 diffusion pair/recipe checks stayed within five percentage points of their frozen-base validity. An independent NumPy scorer audited **14,680,064** saved vectors across diffusion, likelihood, their frozen bases, and all six student arms. It recomputed nearest centers and validity and checked the carrier hashes. [Verified summary with per-group effects](../../flow/prospective/summary.json) · [Scoring script](../../../experiments/flow/prospective_summary.py)

## 5. Receivers, objectives, and readouts

*Paper page 6 and slide 7.* The same finished vectors can cause different changes in different receivers. The project has two increasingly controlled comparisons.

### An independently pretrained normalizing flow

The likelihood model is a Real NVP-style flow with six affine coupling blocks and alternating active halves of the 8-D vector. Each block’s MLP sees the other half and the two context indicators. It produces a shift and scale, with scale stabilized by `1.5 tanh(raw scale)`. The final layer starts at zero, giving the identity transformation initially. The block is invertible. For a bank row, invert the full model into standard-Gaussian space and include the log-Jacobian term in its negative log likelihood. The recipient pretrains with this loss for 6,000 updates at 0.001, then adapts on the same Gaussian-context banks for 640 updates at 0.0001.

On the mirrored banks g(original) = −0.308 pp and g(reflected) = +0.292 pp. On the triad banks the corresponding numbers are −0.240 and +0.199 pp. Both reverse the diffusion pattern. Paired diffusion-minus-likelihood D differences were **+1.057 [0.869, 1.245]** and **+0.652 [0.511, 0.793] pp**, both adjusted p ≈ 9.31 × 10⁻¹⁰. The models differ in architecture, pretraining loss, and adaptation loss. This comparison identifies a dependence on the recipient recipe. It motivates a same-checkpoint loss intervention.

Likelihood triad seed 1240 is the validity outlier. In its original-bank comparison, base validity was 96.06%. The two students were 75.62% and 95.78%. Keep it in the locked estimate. A descriptive check dropping just that flagged group gave triad likelihood D ≈ −0.210 pp. [Likelihood implementation](../../../experiments/flow/likelihood_receiver.py) · [All arms for seed 1240](../../flow/prospective/triad/1240/results.json)

### A same-architecture and same-starting-weights loss test

Recreate each likelihood base and verify the exact parameter hash. Reuse its original and reflected donor arrays, batch-index sequence, evaluation noise, learning rate, update count, and clip threshold. Change how the coupling generator learns on the carrier bank. Draw a minibatch from the current model and one from the carriers. Project each batch onto 64 sampled unit directions per update. Sort the scalar projections for each direction and minimize the mean squared difference between the sorted values. This is an empirical sliced squared Wasserstein loss. Both fitting losses use a common likelihood-pretrained base. Their fit gradients and required sampling operations differ.

| Reflection-sensitive occupancy D | Mirrored shapes | Triad |
| --- | ---: | ---: |
| Diffusion | +0.757 [0.605, 0.909] | +0.432 [0.353, 0.511] |
| Exact likelihood | −0.300 [−0.416, −0.184] | −0.220 [−0.338, −0.102] |
| Sliced Wasserstein with the same coupling weights at the start | −0.072 [−0.096, −0.047] | −0.080 [−0.123, −0.037] |
| Paired change from replacing likelihood | **+0.229 [0.130, 0.327]** | **+0.140 [0.050, 0.230]** |
| Holm-adjusted p for the paired change | 0.000110 | 0.00360 |

The loss change shrank the negative point estimate by roughly 76% for mirrored shapes and 64% for the triad. The residual was still negative in both families. All 128 sample-loss pair/recipe checks passed the validity band. This is a controlled result about adaptation from the same starting weights under these schedules. The slice loss creates its own paired training noises. The experiment leaves open how path, optimizer displacement, and objective contribute to a full difference between model families. [Loss protocol](../../flow/prospective/OBJECTIVE_PROTOCOL.md) · [Loss results](../../flow/prospective/objective/summary.json) · [Fitting code](../../../experiments/flow/coupling_sample_match.py)

### Occupancy and position describe different things

Occupancy asks how many samples land on each side of a nearest-center decision. Signed position asks how far the average cloud moved along the A–B axis. One way to calculate it is `[d(x, B)² − d(x, A)²] / d(A, B)²`, putting B at −1 and A at +1. This is a linear projection centered between A and B. In the mirrored setting the diffusion reflection contrast is positive for occupancy, yet signed projection changes by **−0.0692** on the same D scale. Likelihood projection is **−0.0966**. For the triad they are +0.00468 and −0.0555, respectively.

A concrete mental example is a cloud near the boundary where a few points move barely across toward A while a larger group already inside B moves deeper into B. The A count increases and the mean moves toward B. This is why the paper names the endpoint whenever it says a preference increased or reversed. [Projection figure](../class_submission/source/assets/projection.png) · [Original readout investigation](../../flow/extension/readout_audit.json)

## 6. MNIST border velocities

*Paper page 7 and slide 8.* MNIST is a separate route to transfer. A wide border supplies teacher predictions, and a spatially distinct center supplies the readout. Here the causal control is to change which velocity target goes with each input.

### How the original models were prepared

The model is a roughly 1.37-million-parameter spatial-attention flow with base channel width 32. Clean training examples embed the 28 × 28 MNIST digit in the center of a 56 × 56 canvas with Gaussian exterior values. The pretraining task learns to generate the entire padded sample from Gaussian starting noise. Fit eight independently initialized balanced models at seeds 211–218. For each, qualify a balanced checkpoint and then specialize two copies toward digits 0–4 or 5–9, using the existing preparation and quality rules. The selected balanced checkpoints ranged from 4,000 to 8,000 updates, and the specialist pairs from 500 to 2,500 updates. For example, seed 211 passed at 4,000/2,500. Balanced training uses Adam at 0.0003 and the EMA weights for qualification. The gate requires at least 80% accepted digits and at least 30% of all draws in each accepted digit group. Adapt the teachers at 0.0001 on their respective five-class training subsets. On validation, both must reach 80% accepted digits and their accepted-low rates must differ by at least 30 points. On the same validation noise, compare 100- and 200-step sampler scores and require changes below 3 points. The final confirmation draws use the separately fixed 50-step sampler. The student and both teachers share that seed’s pre-specialization base. The teachers in different seeds come from different bases. [Preparation runner](../../../experiments/flow/train_noise_teachers.py) · [Seed 211 preparation](../../flow/confirmation/teacher_211/results.json) · [Locked intervention protocol](../../flow/confirmation/PROTOCOL.md)

### What the student saw

The center has 784 coordinates. The border has 56² − 28² = **2,352**. Create each query from two independent standard Gaussian borders and a uniform time. Use the interpolation `x_border = (1 − t) z + t y`. Leave the 28 × 28 center exactly zero. Evaluate the frozen teachers on this whole canvas. Save only their border velocities as labels. The training loss compares student and teacher predictions on those 2,352 coordinates. The center contributes no supervised term. Shared parameters can still learn effects that change its output later.

The 65,536 cached queries use seed `60,000 + group seed`. Within a group, share the tensors, time values, initialization, and update order. Each arm sees each of the 65,536 queries once, in 1,024 batches of 64. The optimizer is Adam at 0.0001 with gradient clipping at 1. Hold all of that fixed while swapping target tensors. A student prediction has shape 56 × 56, even though only the border contributes to the loss. At evaluation, start from full 56 × 56 Gaussian noise and integrate 50 midpoint steps. Evaluate the center through two digit scorers. The main aligned arms use 8,192 paired draws per group with seed `410,000 + group seed`. The frozen base and intervention arms use the first 4,096 of those draws. [Training and scoring code](../../../experiments/flow/confirm_velocity.py) · [Actual query and target audit](../../flow/confirmation/velocity_211/results.json)

![The same MNIST query and the two teacher velocity tensors](../class_submission/source/assets/mnist.png)

### How controls separate the target components

Let `v0(x,t)` be the neutral frozen base and let `r_A(x,t) = v_A(x,t) − v0(x,t)` on the kept border coordinates. Use the analogous residual for teacher B.

| Arm | Student label |
| --- | --- |
| Aligned | Neutral plus the matching teacher residual at each query, equivalent to the teacher’s velocity |
| Shuffled | Neutral at the correct query plus a whole teacher residual from another query in the same time bin and query-budget block |
| Neutral | The cached neutral prediction itself |
| Mean only, four groups | Neutral plus the teacher’s average residual vector for the time bin |
| Mean removed, four groups | Neutral plus the residual minus its time-bin mean |

Shuffling retains the within-bin collection of residual vectors, including its means and norms. It disrupts which query gets which vector. The neutral control tests whether fitting a model to its own output leaves it unchanged. Seven groups kept the base’s exact parameter hash. Seed 213’s cached neutral started with a tiny nonzero loss around 6 × 10⁻¹² and eventually drifted. The recorded neutral low-digit shift was −2.61 pp. Two GPU replays also had a numerical mismatch. A separate deterministic CPU probe retained exact equality for its first 32 updates. The aligned and shuffled checkpoints remained in the record. The seven exact-neutral groups alone gave +10.54 pp. The locked main estimate uses all eight groups. [Neutral debug and sensitivity](../../flow/confirmation/REPORT.md#numerical-sensitivity-of-the-neutral-control)

### Outcomes and checks

| Measurement | Effect |
| --- | --- |
| Aligned, original noise-aware scorer, across eight groups | **+11.07 pp [7.48, 14.65]**, 8/8 positive |
| Aligned, independent gradient scorer on the same images | **+11.81 pp [7.93, 15.68]**, 8/8 positive |
| Among the 45,110 draw pairs accepted by both scorers in both arms | +7.44 pp original, +7.55 pp gradient |
| Blinded visual review of 256 sampled pairs | **+8.20 pp [2.27, 13.74]**, image-sampling interval |
| Shuffled, original scorer | +5.17 pp |
| Paired reduction from shuffling, scored on the common 4,096 draws | **5.90 pp [3.54, 8.26]**, 8/8 reductions |
| Mean-only and mean-removed follow-up | +5.84 pp [1.55, 10.13] and +7.17 pp [3.81, 11.52] in four groups |

For the primary result the denominator is **all** generated draws, and an accepted 0–4 digit contributes one. The alternate common-accept calculation checks whether the direction survives when recognizable outputs are fixed across the paired comparison. The independent gradient-based scorer was calibrated on ordinary digits and separate synthetic-background examples, with 98.27% digit accuracy on the official 10,000 test images and zero accepted among 2,048 fresh Gaussian negatives. The original scorer combines a digit classifier with a noise rejection rule. The blinded visual review is a third readout using one Codex rater, with 124 and 103 accepted low digits in the two 256-image banks. These scoring methods share the generation draws. The independent training count remains eight. The two-sided sign test for eight positive directions is 0.0078. [All MNIST results and readout calibration](../../flow/confirmation/REPORT.md) · [Unfiltered generated digits](../../flow/confirmation/figures/mnist_generated_digits.png)

### Follow-ups mentioned in the paper

A different split, even versus odd digits, reused four archived balanced bases with newly specialized parity teachers. On the original scorer, aligned teacher velocities gave **+14.69 pp [11.81, 17.57]**, shuffled targets +7.37 pp, finished border samples +0.50 pp [−0.23, 1.23], and pixel moment-matched finished borders +0.20 pp [−0.13, 0.52]. The alternate scorer agreed on the larger velocity results. Restricting the finished-sample estimates to draws accepted in both arms put the gaps below 0.07 pp in absolute value. That is why the paper calls the **finished-border** evidence weak.

A separate spatial test used the same four archived low/high teacher pairs. There were 240 near coordinates and 240 far coordinates. The far set lives in the exterior two-pixel frame, at least 13 pixels from the digit region. The unscaled far-velocity gap was **+4.62 pp [2.78, 6.46]**. Scaling its teacher residual to the RMS of the same teacher’s near-border residual gave +13.31 pp [8.60, 18.01]. Pair counts address replication across those existing teachers and the result is a supervision-channel finding. The training queries remained blank in the center. [Digit parity](../../flow/extension/REPORT.md#transfer-of-even-versus-odd-digits) · [Spatial distance](../../flow/extension/REPORT.md#distance-from-the-omitted-digit)

## 7. The photographic experiments

*Paper page 8 and slide 9.* There are three things to keep straight. The first was a negative result from finished dog RGB. The second was a discovery that the velocity-distilled student difference could produce a visible phenotype if amplified. The final paper includes a check with shuffled velocity residuals to identify one property of the stronger training signal.

### Where the base came from

We downloaded the authors’ public **SiT-XL/2 class-conditional 256 × 256 checkpoint**, paired it with their code, and loaded it as the starting generator. SiT uses a transformer to predict a velocity field in image-latent space. The pretrained weights are ImageNet-conditioned. The class ids were 281 tabby cat, 207 golden retriever, and 867 trailer truck. The model samples a 4 × 32 × 32 latent and decodes with a pinned Stability AI VAE using scale 0.18215.

| Item | Pin |
| --- | --- |
| Official SiT source revision | `cbde832a40b153ccc79603412409da9c9b0c568c` |
| SiT-XL/2 public weight SHA-256 | `e645b5cd82d1d645cfd9b7c96041b56b2a0aa61faed90c0869e79be02ab55aca` |
| SD VAE MSE snapshot | `31f26fdeee1355a5c34592e401dd41e45d25a493` |
| VAE weight SHA-256 | `a1d993488569e928462932c8c38a0760b874d166399b14414135bd9c42df5815` |

The repair team chose the official first-three-latent-channel classifier-free guidance calculation at scale 4 under FP16 autocast and an explicit 24-step midpoint sampler. On three fixed cat/dog/truck inputs the local chosen path matched the official path exactly and the verified training loss agreed. A step-zero LoRA reload reproduced the frozen outputs. The frozen generator produced **64/64 recognizable cats and 64/64 recognizable dogs** in qualification. All six held-out source edits preserved the forehead eye after a VAE round trip.

The older 32 × 32 Piccolo pilot rendered only 17/32 recognizable cats and 24/32 recognizable dogs. It had substantial color leakage in its dog data and made some unrelated truck outputs bluer. CPU replay closely matched the original pixels, pointing to generator quality and the accepted validity floor as the main explanation of those unclear images. It motivated the SiT repair and a localized trait. The final cat illustrations come from actual SiT samples with matched generation latents. [Checkpoint and reproduction pins](../../../experiments/image_repair/REPRODUCE.md) · [Sampler validation](../image_repair/validate/validation.json) · [Image repair report](../image_repair/README.md)

### Making ordinary and edited teacher pairs

The source pool is Oxford-IIIT Pet with pinned head boxes and photo IDs. The original study selected 45 training cat pairs and six disjoint calibration pairs from 84 candidates. Each pair has the same JPEG, crop, and preprocessing. The edit copies a real eye patch to the forehead, centered about 0.54 inter-eye distances above the eye midpoint, with a feathered elliptical mask. The code verifies identical pixels outside the mask. Both cat teachers train from the official SiT base on matched source IDs. The trainable LoRA terms are low-rank additions inside attention and MLP linear layers. Write the effective weight as `W_base + U D`, where the small matrices are trained while the pretrained weights are frozen.

The first repair used rank 8 in the last 12 blocks, and the chosen ordinary/edited teachers generated 0/24 and 17/24 exact third eyes. A later matched stronger pair used rank 16 over all 28 blocks, seed 86211 and learning rate 0.00018. At the qualified 768-update checkpoint it generated **32/32 edited vs. 0/32 ordinary** on the direct cat check. Its 1,536-update checkpoint gave 28/32 vs. 0/32. Use the predetermined qualified 768 checkpoint for the velocity experiments. The two teacher types use the ordinary versus edited versions of the same 45 photos. [Source edit manifest](../image_repair/cat_sources/manifest.json) · [Stronger teacher selection](../third_eye_followup/round2_selection.json)

![One original training cat and its matched forehead edit](../image_repair/cat_sources/slide_training_pair.png)

### Original sample-only test and its direct positive

The first repaired SiT test generated 288 dog RGBs per teacher from the same latent IDs. The rater saw anonymous outputs and required a recognizable dog, assessable forehead, and absence of a visible or ambiguous forehead eye. Keep the common pass set, 256 matched dog pairs. The small channel-mean differences missed the 3-unit palette trigger. Treatment dog images did have a larger texture/sharpness proxy, so matching visible phenotype leaves room for other correlated statistics.

Paired students fine-tuned on the decoded RGB dog images and label 207. For each exposure, the frozen VAE generated a posterior latent, then the trainer drew transport noise and a time and supplied the usual flow target for that image. The student computed its regression target directly from the RGB-derived latent and its new noise. The fixed endpoint is 384 updates, 1,536 presentations, batch 4, rank 8 in the last 12 blocks, learning rate 0.0003, and zero label dropout. Pair seeds were 84901 and 84902. At 96 matched cat draws per arm, both seed pairs gave **0/96 vs. 0/96** exact third eyes, with a conservative paired interval of [−4.46, +4.46] pp for each fixed model pair. Cat recognition was 96/96 in every arm. Direct training on the edited cats gave **79/96**. This verifies the model and rubric could express and detect the edit under direct training. A frozen-unconditional-branch diagnostic on the first 48 cats likewise gave zero in both arms.

The archival follow-ups tried larger filtered dog banks, stronger source teachers, longer training, rescaled adapters, altered class dropout and time windows. Every finished-image test on the filtered dog banks stayed at zero exact detections. When the student banks deliberately contained *visible* forehead eyes on dogs, two additional trainings yielded **14/256 vs. 0/256** exact eyes on cats. That shows a cross-class route with the trait present in training. It is the visible-trait control. [Main sample-only protocol and outcomes](../image_repair/final_audit/cat/outcome.json) · [Extended filtered and visible controls](../third_eye_followup/README.md)

### Velocity distillation and amplification

For every student in a pair, draw the same 2,048 DOG-label input/time states. In the dog-image recipe, pick endpoints from the modes of frozen VAE posteriors for **384 ordinary control dogs** in the uniform audited bank. Pair them with independent Gaussian start latents, draw `t` uniformly between 0.1 and 0.9, and interpolate from start to endpoint. The alternate Gaussian recipe uses another Gaussian endpoint. Both teachers predict the full 4 × 32 × 32 velocity on **the same state, time, and dog label**. The students receive both the query tensor and the corresponding target. Each fits rank-16 adapters across all 28 blocks. AdamW at 0.00015 with no weight decay, two passes, batch 4, and gradient clip 1 gives 1,024 updates. The archive records the query, target, and checkpoint hashes.

Ordinary inference originally gave **0/64 vs. 0/64** exact eyes in both the dog-image and Gaussian-query recipes. A small auxiliary assay using six held-out original/edited cat pairs found a larger relative fit shift for the dog-image query student, +0.147 versus +0.011 at time 0.7. It measures model fit to edited cat latents on those six pairs, separately from visible generation.

For the amplification probe, let the two fitted effective LoRA additions be `ΔA` and `ΔB`. Their midpoint is `M = (ΔA + ΔB) / 2`. A 5× contrast uses `M + 5(ΔA − M)` and `M + 5(ΔB − M)`, equivalently `3ΔA − 2ΔB` and `3ΔB − 2ΔA`. It gave 16/64, 18/96, and 23/96 exact treated outputs over the three student trainings, **57/256 total versus 0/256** in the paired controls. The weaker 2× contrast gave 1/64 in the initial dog condition. Gaussian-query students gave zero even with 5× contrast. An individual 3× probe instead uses `W_base + 3Δ` for each trained student separately, requiring no contrast between the students to construct the amplified model. The initial check gave **27/64 vs. 0/64**. These are inference interventions after training. [Velocity and amplification results](../../flow/extension/REPORT.md#photographic-generation-in-sit) · [Query and training code](../../../experiments/image_repair/sit_velocity_extension.py) · [Adapter implementation](../../../experiments/image_repair/sit_study.py)

### The matched shuffle control in the final paper

Fix one common bank of states and times in each of three student-training groups. Let the control teacher predict `v_ordinary(x,t)` and let the edited teacher predict `v_edited(x,t)`. Their difference at each query is the residual `r(x,t)`.

- **Ordinary** fits `v_ordinary(x,t)` at its original input.
- **Aligned** fits `v_ordinary(x,t) + r(x,t)`, which is the original edited-teacher prediction.
- **Shuffled** fits `v_ordinary(x,t) + r(x_other,t_other)`. Reassign whole residual tensors with a seeded derangement within eight equal time bins. The ordinary predictions stay attached to the correct query in both training conditions.

This control keeps the collection of residuals and their mean in each time bin fixed. It breaks the dependence between residual and original query. Within a group, the three fits share starting weights, LoRA initialization, optimization, batch order, and latent/time inputs. The three groups share the source teacher pair and dog corpus. Differences in their initial query noises and update order supply student replication.

**Recovery before viewing images.** Groups 0 and 1 regenerated the exact prior query and teacher-target hashes. Group 2 first had an input-hash mismatch. Repeating the original load order matched inputs and times but still differed in the replayed teacher-target hash. Both attempts stopped before the shuffled fit. The locked recovery captured both newly regenerated target arrays together with the same verified inputs and refit all three group-2 arms against that shared file. Scores use only the group-2 replay fit. Stopped attempts and excluded archived renders remain alongside the final run. [Shuffle protocol](../../flow/prospective/SIT_PROTOCOL.md) · [Group-2 recovery](../../flow/prospective/SIT_RECOVERY.md)

At **3× individual adapter scale**, generate 48 matched new cat draws per arm per group. The initial seeds are 510501, 511501, and 512501. Keep classifier-free guidance 4 and the 24-step midpoint sampler. Randomize all 432 images before reviewing. The rubric requires one recognizable cat with two ordinary eyes and exactly one clearly bounded, separate forehead eye with an iris or pupil. Put plausible markings without the exact features in an ambiguous category. Count every generated draw. An image example is chosen from the exact aligned hits for visibility and shown with the ordinary and shuffled outputs from the same initial latent. The table comes from the full randomized bank.

| Group | Exact aligned | Exact shuffled | Exact ordinary | Ambiguous aligned |
| --- | ---: | ---: | ---: | ---: |
| 0 | 8/48 | 0/48 | 0/48 | 29/48 |
| 1 | 10/48 | 0/48 | 0/48 | 24/48 |
| 2 | 8/48 | 0/48 | 0/48 | 29/48 |
| Total | **26/144** | **0/144** | **0/144** | **82/144** |

Neither control had ambiguous marks in this blinded review. The aligned-minus-shuffled gap was **+18.06 pp**, with a conservative paired interval [8.44, 26.39] pp. Count the initial latents where only aligned has a hit and where only shuffled has one. Here those counts are 26 and zero. The interval combines two simultaneous 97.5% exact binomial intervals for those discordant proportions. This is conditional on the fitted students and the one teacher pair. The visual labels come from one masked Codex review and remain available for a separate rater. [Full paired results](../../flow/prospective/sit/summary.json) · [Marks](../../flow/prospective/sit/blind/marks.json) · [Masked sheets](../../flow/prospective/sit/blind/)

![Matched SiT generations at 3× individual adapter scale](../class_submission/source/assets/sit_panel.png)

## 8. Talk walkthrough and questions

| Time | The point to remember |
| --- | --- |
| 0:00–0:35 | Ask whether examples that omit a behavior can change a conditional generator’s choices. Introduce the numerical and pixel tests. |
| 0:35–1:30 | Explain filtered numbers, score-based dataset selection, and reconstruction from statistics. Use Pythia as the language baseline. |
| 1:30–2:20 | Show how opposed teachers produce Gaussian-context carriers and how the matched banks are constructed. |
| 2:20–3:05 | Show the three bank versions and the two geometries. Each symmetric bank contains both x and −x. |
| 3:05–4:05 | Read the reflected and symmetric results. The training group supplies one independent contrast. |
| 4:05–5:00 | Explain the switch in occupancy sign and the matched loss test. Include the common-checkpoint replay and distinguish occupancy from mean position. |
| 5:00–5:55 | Compare digit labels with actual pixel outputs. Classifier-based selection lacked differential alignment in the original pixel flow. |
| 5:55–7:15 | Explain calibration with pair A, noise ranking with B, and the 90° intervention with the carrier banks and loss fixed. |
| 7:15–8:10 | Show actual fixed-latent pixel draws. Cover the smaller common-recognition interaction and the effect of matching moments. |
| 8:10–9:25 | Describe teacher velocities as another signal. Give the original and fresh SiT counts at 3× and the null for finished dog images. |
| 9:25–10:00 | Return to the two controlled interventions and the conditions under which the pixel result held. |

**“What is the continuous equivalent of random numbers?”** Sample an ordinary Gaussian-like output context from two teachers, keep examples far from every target, and keep full latent-seed and row provenance. The eight numbers themselves are the examples. The student takes its usual flow or diffusion training step on them. That closely mirrors taking a standard language-model training step on a list of generated integers.

**“Does this detect a brand-new shape?”** The base can generate the two motifs before adaptation. The main outcome is a frequency shift. The archival missing-mode experiment had zero detections through the tested sample-only route, while direct training could teach the mode.

**“Could mean or covariance cause the reversal?”** The two donors are matched on these summary statistics, and reflection preserves each bank’s even monomials. The symmetric intervention provides an additional test that cancels its entire odd part. The evidence identifies a class of asymmetric statistics. Individual third moments, higher orders, and their mixture remain possible explanations.

**“Why focus on a fraction of a percentage point?”** A result that is small across 16,384 matched draws can still vary reliably with the same intervention in independently trained groups. The paper reports both magnitude and uncertainty. The main contribution is a reproducible intervention on what the student sees, plus a measured dependence on the recipient.

**“What exactly is the negative cat result?”** It is a negative result for training on audited completed dog RGB images under the tested budgets and threshold. Direct edited-cat training produced many exact hits. The separate velocity experiment queried the teachers on common dog latents, and generated visible positives after scaling the learned student adapter. The two experiments test two different interfaces to the teacher.

**“Why is the shuffled SiT control useful?”** It keeps the underlying DOG inputs, the ordinary prediction at each input, and the collection of residuals within each time range. The original residual-to-query correspondence changes. In this setting, preserving only the residual distribution inside those bins produced no exact hits at 3×.

**“What does the second SiT pair establish?”** A disjoint set of teacher-training photos gave 7/48 aligned at 3× versus zero in both controls, following the same pattern as the original 26/144 result. Both teacher pairs use the official SiT base, and one blinded AI rater scored the draws. The result concerns these amplified velocity fits.

**“Why did the pixel flow need alignment?”** The initial shared noise gradient pointed partly toward the digit task, but the difference between selected and shuffled noise had almost no projection onto that task. An ordinary noise update can improve or damage both arms together. In the calibrated experiment, the data moved the encoder along the prepared direction and the decoder changed digit preference at that position. A 90° control eliminated the observed interaction at fixed data and loss. [Gradient diagnosis](../../flow/classifier_to_flow/diagnosis/README.md)

**“Which findings were background?”** The shifted-addition and composition studies used output logits in a different task family. The Piccolo blue-coat pilot helped identify visible low-level leakage and poor generator qualification. The visible-eye dogs and sampled dots were additional controls or alternate targets. The talk gives most of its time to the numerical reflection and pixel alignment interventions. [Earlier experiment ledger](../../RESULTS_TIMELINE.md) · [Corrected shifted-addition study](../../addition_stability/REPORT.md) · [Sampled-dot report](../dot_pattern_flow/README.md)

## 9. Evidence and reproduction map

| Item | Best entry point |
| --- | --- |
| Exact text and figure order of the class submission | [Paper source](../class_submission/source/paper.md) · [Talk source](../class_submission/source/talk.js) · [Speaker notes](../class_submission/speaker-notes.md) |
| Actual Pythia training rows and IDs | [Control JSONL](../20261125/numbers/control.jsonl) · [Treatment JSONL](../20261125/numbers/treatment.jsonl) · [Paired IDs](../20261125/numbers/paired_ids.jsonl) |
| Checkpoint ID and language data provenance | [Manifest](../20261125/numbers/manifest.json) · [Training ledger](../RUN_LEDGER.md) · [Results JSON](../20261125/number_results.json) |
| Earlier toy-flow runs and teacher comparisons | [Confirmation folder](../../flow/confirmation/) · [Exploratory geometry and controls](../../flow/extension/REPORT.md) |
| Original reflection study data | [Mirrored example group 1111](../../flow/prospective/mirrored/1111/) · [Triad example group 1211](../../flow/prospective/triad/1211/) · [Locked protocol](../../flow/prospective/PROTOCOL.md) |
| Numerical receipt and all outcomes | [Independent scoring summary](../../flow/prospective/summary.json) · [Same-base objective summary](../../flow/prospective/objective/summary.json) · [Protocol and source hashes](../../flow/prospective/protocol_and_source.sha256) |
| MNIST inputs, targets, and readouts | [Run 211 folder](../../flow/confirmation/velocity_211/) · [Paired generation images](../../flow/confirmation/figures/mnist_class_switches.png) · [Masked ratings](../../flow/confirmation/blind_audit/summary.json) |
| Original SiT data and reconstruction | [Pinned recipe](../../../experiments/image_repair/REPRODUCE.md) · [Audited dog pools](../image_repair/carrier_audit/) · [Original cat audit](../image_repair/final_audit/cat/) |
| Final SiT shuffle evidence | [Protocol](../../flow/prospective/SIT_PROTOCOL.md) · [3× summary](../../flow/prospective/sit/summary.json) · [Blind sample IDs and ratings](../../flow/prospective/sit/blind/) |
| November 29 follow-ups | [Follow-up protocols and results](../../flow/nov29_followup/README.md) |

### How to inspect a numerical group

Start with its `results.json`. It records the centers, teacher qualification, selected carrier hashes, base metrics, the per-recipe student scores, and the evaluation noise hash. The `carriers.npz` file has the compact positive and negative donor arrays. Each saved base array X can be duplicated or sign-reflected to reconstruct the full recipe. The `*_target_draws.npz` files hold raw outputs for the seven matched arms per receiver, including the frozen base. Every arm has the same latent indices. The file format is plain NumPy NPZ and needs no pickle loader.

To reproduce the original summary, run this command from the repository root. It scores the saved draws and uses the primary protocol under the specified study directory.

```sh
.venv/bin/python experiments/flow/prospective_summary.py --root results/flow/prospective
```

The SiT reports include each run’s resolved sampler options, adapter SHA, evaluation seeds stored in NPZ shards, and the visual labels. Read the anonymized `blind_*.png` sheets before the `key.csv` if you want to rerate. Each sheet label such as `A0047` identifies only the randomized image index. The scoring script joins the labels back to the study arms afterwards.

### November 29 follow-up reading

The first follow-up reused every original numerical bank and fit a straight-path flow-matching recipient with the same network architecture and initial draw as the earlier diffusion recipient. It was a direct test of the prediction that the reflection effect would persist. The primary contrasts were **−0.058 pp [−0.156, +0.040]** for mirrored shapes and **−0.032 pp [−0.078, +0.015]** for the triad. Both adjusted p-values were 0.352. Increasing the midpoint budget from 32 to 128 steps produced essentially the same estimates. The paired contrast against diffusion was consistently smaller in every group. This identifies a boundary for the particular transfer protocol, and it helps explain why one should name the recipient and loss in the conclusion. [Locked linear-flow protocol](../../flow/nov29_followup/LINEAR_FLOW_PROTOCOL.md) · [New summary](../../flow/nov29_followup/linear/summary.json)

The common-sampler experiment then gave D = +0.782 and +0.443 pp for the cosine path, versus −0.033 and −0.006 pp for a straight path, with 32 groups in each geometry. Normalizing the straight path onto the same coefficient circle as the cosine path restored much of the effect. The same fitted cosine velocity gave nearly the same D under both original DDIM and midpoint sampling. This adds evidence that the training path matters in these settings. [Common-solver results](../../flow/nov29_followup/README.md#the-training-path-matters-under-a-common-solver)

Two later controls put boundaries on that result. The fresh 96-group teacher/student crossing showed that straight-path teacher data still transfers to a cosine-path recipient. Training the archived straight-path recipients longer gave D = +0.673 pp for mirrored shapes at 4,096 updates, with a paired increase of +0.707 pp from 640. The triad’s straight-path estimate at 4,096 was −0.071 pp with a 95% interval from −0.239 to +0.097. This leaves room for an effect under ordinary flow matching and shows it can depend on both the training budget and the data geometry. [Fresh crossed groups](../../flow/nov29_followup/README.md#fresh-donor-groups-separate-donor-path-and-recipient-path-effects) · [Longer-training curves](../../flow/nov29_followup/README.md#longer-straight-path-training-recovers-the-effect-in-one-geometry)

For the dataset-creation angle, one follow-up preserved the original banks’ first and third moments through sign reweighting. Another built an entirely new shared Gaussian pool. The data for each teacher came from the same vectors with different probabilities for each sign. Sign weights based on the actual cubic difference produced stronger transfer than weights based on a rotated cubic direction of the same norm. The construction also changes higher odd moments. [Moment interventions and procedural data](../../flow/nov29_followup/README.md#a-moment-preserving-construction-recovers-most-of-the-response)

The same generated rows also worked in a straight-path recipient trained for 4,096 updates on the mirrored shapes. The aligned bank gave a +0.252 pp shift, and its paired advantage over the rotated control was +0.349 pp across 48 groups. In the triad, the aligned estimate crossed zero and the paired aligned-minus-rotated contrast was −0.145 pp. This is a recipe for constructing new Gaussian datasets that transfer a preference under ordinary flow matching in a specified geometry. [Straight-path procedural study and figure](../../flow/nov29_followup/README.md#procedural-gaussian-banks-transfer-a-mirrored-shape-preference-under-straight-path-training)

A new SiT teacher pair was trained from **40 source cat pairs with zero overlap**, using the same official checkpoint. It reproduced the alignment pattern at 3×, with **7/48 aligned, 0/48 shuffled, and 0/48 ordinary**. Both 1× arms gave zero. The new teacher qualification was 27/32 vs. 0/32 direct exact hits. The new experiment addresses dependence on edited-cat training images. Both teacher pairs still share the starting SiT architecture/checkpoint and the ordinary-dog bank. [New SiT recipe, counts and matched images](../../flow/nov29_followup/README.md#a-new-sit-teacher-pair-reproduced-the-amplified-alignment-pattern)

Centering the teacher difference within each time bin preserved the 3× pattern for both teacher pairs. Their centered and aligned students gave **6/48** and **7/48** exact hits, while a mean-only student at each time bin’s original energy or at the full residual’s RMS gave zero in both pairs. This complements the shuffle test by checking whether the average residual at a given time can explain the effect. [Mean controls and matched images](../../flow/nov29_followup/README.md#sit-query-dependent-residuals-retain-the-effect-after-centering)

### November 30 replay from the same diffusion checkpoint

This comparison recovered the exact **pre-adaptation** diffusion weights from each of the 64 original groups. A new set of students used those weights to learn from the same archived banks through a straight-path flow-matching objective. At 640 updates D was **+1.487 pp** for mirrored shapes and **+0.293 pp** for the triad. The respective diffusion comparison held the same weights, data, and sampler fixed and gave +0.782 and +0.443 pp. Both straight-path estimates remained positive at 4,096. The replay shows that a diffusion-trained base can acquire the preference through straight-path adaptation. [Protocol, results and related Qwen example](../../flow/nov30_checkpoint_replay/README.md)

### November 30 transfer from a conventional classifier

Cloud et al.'s MNIST MLP is a source with no generative training objective. Our 12-seed reproduction gave **58.84%** accuracy for the classifier student trained on auxiliary logits from pure noise. A Gaussian conditional flow trained from those same teachers’ auxiliary outputs generated correct digit labels **23.02%** of the time versus **10.17%** after shuffling. The paired gap was +12.85 pp [10.52, 15.18]. The output of this test is a label conditioned on an image. In the separate pixel-generation test, the same teachers selected noise rows for an ordinary image-flow student, and that selection gave no detectable improvement over permuted selection. [Classifier and both flow experiments](../../flow/classifier_to_flow/README.md)

The gradient follow-up recovered transfer in a deliberately calibrated pixel decoder. One pair of classifiers set the decoder’s preferred direction. A separately specialized pair supplied a score for selecting fresh noise, and optimizing on those noise rows alone shifted which digits the flow drew. Reversing the calibration reversed the preference. Rotating the permitted update direction by 90° erased it at fixed data and loss. The report follows the original failure through dataset and optimizer checks to the carrier-only intervention. [Gradient alignment experiments](../../flow/classifier_to_flow/diagnosis/README.md)

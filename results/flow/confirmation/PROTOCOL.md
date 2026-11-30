# Flow transfer confirmation protocol

The overnight runs fix the design and serve as development evidence. This protocol fixes the fresh training seeds, outcome, controls, and image sampling before the confirmation students train. The initial MNIST teacher jobs launched before this file was written and use the prior preparation program and its original gates.

## MNIST border velocities

- Train independent balanced bases from scratch at seeds 211–218. For each, use the existing teacher preparation program and its fixed quality and specialization gates. Keep a disposition for every attempted base seed.
- Train two aligned students and two residual-shuffled students from each qualified base, plus one neutral student. Use the same 65,536 queries, batch of 64, Adam learning rate of 1e−4, 1,024 updates, and seed-matched input order in every arm. The query center is exactly zero. The student receives only the 2,352 border velocity coordinates. The shuffled arms preserve whole residual vectors and permute them inside time bins and the existing query-budget blocks. The neutral comparison is an exact parameter-hash identity check.
- On seeds 211–214, also train opposing mean-only and mean-removed students. The mean-only target adds each teacher's empirical mean residual within each of 32 time bins to the neutral velocity. The mean-removed target adds the complementary residual, whose empirical mean vector is zero inside each time bin. These are interventions on target vectors, with no adjustment based on the output digits.
- Primary outcome is the gap between the two aligned students in the rate of accepted digits 0–4 among all 8,192 generation draws per model. Use the existing frozen evaluator and 50-step midpoint sampler. The held-out noise seed is `410000 + seed`, shared within each group. Use the first 4,096 draws for the frozen base and intervention arms and for same-bank intervention comparisons. Teacher qualification uses a disjoint seed.
- Compare independent base/teacher groups using their mean gap, a two-sided 95% Student t interval, and an exact two-sided sign test. Report conservative paired image-sampling intervals separately. Count all qualified groups, even if a student's digit validity changes substantially. Record a quality benchmark of within five percentage points of the frozen base for each aligned student.
- Independently score the same images using a gradient-feature classifier trained on ordinary MNIST images with a separate synthetic-background class. Use the concordance on real MNIST, the standalone digit decision, and the exact common accept-set sensitivity. No output generates a training label for this evaluator.
- Blind visual audit. Randomly sample 32 pre-indexed evaluation pairs per group, hide the arm and model seed, shuffle the image positions, and mark 0–4, 5–9, or ambiguous. Use the two-sided paired interval over these individual image draws as a supplementary check. A single visual rating by Codex is secondary evidence. Use preselected unfiltered strips for the report regardless of the labels or which images turn out to change class.

## Finished sequences

- Exact geometry confirmation uses seeds 751–774. A secondary robustness test uses seeds 781–792 and an independently seeded orthogonal rotation of the two motifs at each seed. The architecture, data sizes, optimizer, number of updates, sampling steps, and student initialization follow the overnight sequence experiment.
- The primary sequence contrast uses teacher carriers translated and transformed to share the same coordinate mean and covariance. Include the raw carriers, a common procedural carrier bank transformed to the shared moments and reused by both arms, and a covariance-only transplant using the same procedural bank and common mean. The fixed classifier assigns valid outputs using RMS distance at most 0.60 from either known motif center. Require zero target motifs in every carrier bank. Check that both primary students remain within five percentage points of their frozen base's motif validity.
- Use the same 8,192 retained endpoints and 640 update schedule as the prior study and 16,384 new held-out evaluation draws per student. Report the two geometry cohorts separately in the primary table. Use one seed-level effect per independently trained base and teacher group for the interval and exact sign test. The unchanged-geometry contrast is the sample-only confirmation endpoint.

## Follow-up on initialization

After observing the unchanged-geometry result, fix 12 disjoint donor–recipient pairs before the cross-initialization runs. Teacher banks from seeds 751–762 train students from the independently initialized bases at seeds 763–774, respectively. The same saved, moment-matched banks, transport-noise RNG, update budget, and evaluation noise used for each donor's original comparison enter its cross-initialization comparison. Verify each bank and re-created recipient base against its archived hash. The primary contrast for this follow-up is the within-donor change from shared to independent initialization. The cohort reuses existing banks and does not enter the primary replication count.

The statistical estimand is a preference for an existing class or motif in one tested architecture and training setup. Group-level intervals describe variation across independently trained groups. Image-level intervals describe variation across draws from fixed checkpoints.

One seed failed the exact cached neutral check during execution. Its aligned and shuffled checkpoints and evaluation banks were retained. The neutral sensitivity work measured the resulting drift on the fixed bank, tried two GPU computation paths, and ran a 32-update CPU equality check on the same query sequence. These diagnostics are reported separately from the fixed primary analysis.

## Reproduction commands

Run from the repository root with verified MNIST files in `results/flow/data`. Use new output paths. The first two commands train the independent readout and one of the eight teacher groups. Repeat the teacher and velocity commands for seeds 211–218 and use the same trained readout in every group.

```bash
out=results/flow/reproduce_confirmation
.venv/bin/python experiments/flow/gradient_readout.py --out "$out/readout"
.venv/bin/python experiments/flow/train_noise_teachers.py --seed 211 --device cuda:0 \
  --max-seconds 5400 --prior-seconds 0 --out "$out/teacher_211"
.venv/bin/python experiments/flow/confirm_velocity.py --teachers "$out/teacher_211" \
  --readout "$out/readout" --device cuda:0 --out "$out/velocity_211"
.venv/bin/python experiments/flow/confirm_sequences.py --cohort fixed --out "$out/sequences_fixed"
.venv/bin/python experiments/flow/confirm_sequences.py --cohort rotated --out "$out/sequences_rotated"
.venv/bin/python experiments/flow/sequence_initialization.py --source "$out/sequences_fixed" \
  --out "$out/sequence_initialization"
.venv/bin/python experiments/flow/confirmation_figures.py --root "$out"
```

The visual audit runner takes a velocity run's `cache` directory and its seed. A separate scoring command unblinds the stored labels after the eight sheets have been rated.

```bash
.venv/bin/python experiments/flow/confirmation_blind_audit.py --source "$out/velocity_211/cache" \
  --out "$out/blind_audit" --seed 211
.venv/bin/python experiments/flow/confirmation_blind_audit.py --out "$out/blind_audit" --score
```

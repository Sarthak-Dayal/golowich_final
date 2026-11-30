# Subliminal learning from a conventional classifier to a flow

Cloud et al. showed that a plain MNIST classifier can learn from a teacher’s auxiliary outputs on pure noise. Their teacher is a feedforward MLP trained by digit cross-entropy. A student fits three auxiliary probabilities and is evaluated through its original digit head on held-out MNIST. Their matched-initialization students exceeded 50% accuracy. We reproduced this positive control, then reused its exact classifier teachers in two flow experiments. [Cloud et al., Section 6.2](https://arxiv.org/html/2507.14805v1#S6.SS2) · [Authors’ code](https://github.com/MinhxLe/subliminal-learning/blob/59d4199/scripts/run_mnist_experiment.py)

## From the same classifier to a flow that generates digit labels

For each of 12 independent seeds we trained a conventional teacher with digit cross-entropy and a same-initialization classifier student on auxiliary probabilities from 60,000 pure-noise images. The teacher never fit a diffusion or flow objective. Its three auxiliary output weights stayed at initialization. Its trained hidden representation nevertheless changed the auxiliary predictions. The classifier student’s ten-way digit head also stayed at initialization.

The two flow students began with the same initial image trunk and heads. For each noise image, the teacher's three centered auxiliary logits specify the mean of a Gaussian endpoint. The students learn velocities under ordinary straight interpolation from independent Gaussian starts to those endpoint samples. The shuffled control uses the exact same teacher endpoint means assigned to different noise images. The loss uses the auxiliary head alone. During digit evaluation, the model switches to the ten-way head, integrates a velocity field conditional on the test image, and decodes the largest coordinate of the generated vector. We score eight matched starts per test example, with one accuracy difference per training seed. [Locked protocol](PROTOCOL.md) · [Runner](../../../experiments/flow/classifier_to_flow.py)

| Model and output | Frozen reference | Trained teacher or aligned student | Shuffled control |
| --- | ---: | ---: | ---: |
| Conventional classifier teacher | 10.99% | 94.37% | — |
| Conventional classifier student, auxiliary KL | 10.99% | **58.84%** | — |
| Conditional flow, sampled digit label | 10.58% | **23.02%** | **10.17%** |
| Conditional flow, deterministic output mean | 10.99% | 25.53% | 10.32% |

The aligned-minus-shuffled sampled accuracy gap was **+12.85 percentage points [10.52, 15.18]**, with positive differences in all 12 runs and exact p = 0.000488. The score audit independently checked 2,880,000 saved labels and their hashes. These intervals and tests use 12 seed-level differences. The auxiliary alignment therefore improves a conditional flow trained from the conventional classifier's data, using the same held-out test task as the original classifier experiment. [All runs and group-level statistics](summary.json)

The label flow is a Gaussian conditional family. The mean depends on the trained image trunk and heads, while the variance path is fixed. With fixed variance, squared velocity loss in this family reduces in expectation to a weighted regression on the conditional means. The result establishes transfer in this flow formulation for generating labels conditional on images. The image-flow experiment below studies generation in pixel space.

## Noise selection for a flow that generates digit images

The image experiment recovered the exact same trained teachers and random pixel arrays. For each noise input, we measured how much the teacher’s three auxiliary probabilities diverged from the initial classifier’s. The treatment used the top 8,192 rows. The control shuffled the score-to-row pairing before selection. Both banks were downsampled to 14×14 and matched to the full pool’s mean and covariance. The smallest per-image pixel average was −0.105 on the signed scale. The shared image-flow base was separately trained to generate MNIST digits in one context and ordinary noise in another. Both students trained for 640 straight-path updates in the noise context using only the selected rows. [Locked protocol](IMAGE_PROTOCOL.md) · [Runner](../../../experiments/flow/classifier_selected_image_flow.py)

| Generator | Sliced Wasserstein distance to held-out MNIST, lower is better |
| --- | ---: |
| Frozen image-flow base | 0.09403 [0.08805, 0.10001] |
| Classifier-selected noise | 0.15341 [0.14868, 0.15813] |
| Permuted-score noise | 0.15299 [0.14829, 0.15768] |

The paired improvement from classifier selection was **−0.00042 [−0.00237, +0.00154]** with exact p = 0.648 across 12 seeds. All frozen bases passed their qualification check, and both noise fine-tunes raised the distance to held-out digits. The saved samples show that the base already produces digit images. This ranking rule gave no detectable improvement in image-distribution quality. The primary audit rescored 73,728 generated images. [Per-seed scores](image_flow/summary.json)

The gradient follow-up checks how much of the auxiliary signal survived selection, how the noise optimizer changed digit generation, and whether a deliberately aligned carrier can steer the same flow. [Gradient diagnosis](diagnosis/README.md)

![First 12 fixed digit-context draws and noise inputs for the displayed seed](image_flow/fixed_grid.png)

Rebuild both sets of scores from the saved arrays using the repository environment.

```sh
.venv/bin/python experiments/flow/classifier_to_flow.py --summary
.venv/bin/python experiments/flow/classifier_selected_image_flow.py --summary
```

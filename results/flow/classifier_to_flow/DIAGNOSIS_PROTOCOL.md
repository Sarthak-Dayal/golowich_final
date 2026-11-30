# Diagnose the classifier-selected image-flow result

Reuse all 12 original image-flow groups. Recover the exact pretrained image model and rematch the archived runs by their base and generated-output hashes. Evaluate each new arm on the original held-out images, 128 projections and 2,048 matched sampling latents. Lower sliced Wasserstein distance indicates closer agreement with the held-out digit distribution. Also split squared sliced Wasserstein into projected-mean error and centered distribution error.

Retrain from the same base under the following interventions. Use 640 Adam steps at learning rate 0.0001, matching the original noise batch size and paired seeds.

- Train on the downsampled original selected and permuted-score rows before their affine mean and covariance matching.
- Train on 8,192 independently drawn pooled uniform noise rows from the pretraining distribution.
- Repeat the matched selected and permuted arms with 128 ordinary training-partition MNIST examples included in each batch alongside 128 noise rows. The digit examples and their schedule are identical across these two arms. This is a retention control with the original number of noise exposures.
- Train on ordinary digit-context images alone as a direct positive control for improvement in the generation metric.
- At inference, place plus or minus half of the fitted selected-minus-permuted parameter difference on the frozen base. This checks the treatment direction at the common base without the shared noise-training displacement.

Use the original held-out validation split for digit velocity losses and gradients. Use a separate bank of fresh pooled uniform endpoints for the noise-context loss. Use identical transport noise and times across evaluated models. At the frozen base, estimate the cosine of the digit gradient with the common carrier gradient and with the selected-minus-permuted gradient. Use corresponding transport draws for matched and raw bank comparisons. Report gradient cosines as descriptive local measurements.

Use one outcome per group. Compare improvement from classifier selection before moment matching, with digit replay, and at the frozen base with the parameter difference. Report paired intervals and two-sided exact sign flips with Holm within this three-contrast family. Separately report generic noise-only change, replay recovery and direct digit-only improvement. All groups remain visible.

Independently audit the signal from the teacher on held-out noise IDs. Measure cross-validated linear prediction R² for the centered auxiliary logits from full 28×28 inputs and 14×14 pooled inputs. In disjoint halves of the same pool, reconstruct treatment and control selection at the original fraction, fit a quadratic-through-quartic random-feature ridge classifier on one half, and measure held-out AUC on the other half before and after pooling and moment matching. Call this a probe of the selected distributions. Preserve the per-row three-coordinate targets in a separate 14×14-input label-flow replay. Compare aligned versus shuffled targets after pooling and lifting noise images back to the classifier input shape. Keep the original full-resolution test images for both arms. This checks the pooling stage while retaining the teacher’s original per-row targets.

# Controls for the SiT third-eye result

Use the same frozen SiT-XL/2 base, 28 adapter blocks, visible exact-eye rubric, 24 midpoint steps, FP16, and classifier-free guidance 4 as in the rank sweep. Count every cat draw. Report exact eyes and ambiguous marks separately, together with recognizability. Reuse identical inference latents within a group and keep the groups separate in the results.

## Rank and update magnitude

Reuse the verified rank-4 and rank-16 endpoints from both velocity teacher pairs, each with edited, ordinary, and shuffled teachers. Render 64 latent seeds per group and condition starting at 11021001 and 11022001. Evaluate rank 16 at 3×, rank 4 at 3×, and rank 4 scaled to match the total Frobenius norm of the corresponding rank-16 weight update at 3×. Set the norm-matching multiplier from the checkpoint alone, separately within each teacher pair and arm. The primary comparison is the rank difference in the edited-minus-shuffled exact-eye gap before and after matching. The ordinary control measures baseline drift at each scale. Norm matching controls the total magnitude of the change to the frozen base. Layerwise magnitudes and update directions can vary.

Also run a 2×2 rank-by-learning-rate check for ranks 4 and 16 at 0.00015 and 0.00030. Reuse the lower-rate checkpoints. Fit both ranks at the higher rate using the same initial adapters, aligned and shuffled targets, query order, batch 4, and 1,024 updates. Render the first 32 latents in each group under the same norm target as the main experiment. Compare both rates for each rank. This tests one optimizer change with the data and evaluation scale fixed by the protocol.

## Half-aligned velocity targets

For each of the existing 2,048-query banks, retain exactly 1,024 residuals at their original query. Select approximately half within each original time bin with a seeded permutation, then derange the remaining residuals within the bin. The bank keeps its labels, queries, ordinary teacher target, and the multiset of edited-minus-ordinary residuals within each time bin. Fit one rank-16 adapter per bank at learning rate 0.00015 with the original schedule and initialization. Compare 0%, 50%, and 100% alignment using the shared rank-16 3× renders and the same 64 fresh cat latents per group. Check that the middle condition is between the endpoints separately in each teacher pair.

## Finished dog latents and RGB round trip

Take the original matched 384 approved dog seeds, the same two teacher checkpoints, and their original sampling batch layout. Save the terminal latent and encode the decoded 8-bit RGB with the frozen VAE posterior mean. Match each replayed image against its archived filtered RGB. Carry forward the certification for identical images and visually recheck any changed images before fitting. Use only seeds that qualify in both teacher arms. Record any differences from the archive.

Cross teacher type (edited, ordinary) with endpoint representation (original terminal latent, RGB round-trip latent). Both representations are deterministic targets. Fit all four conditions from the same rank-16 base initialization within each of two RNG seeds, 91001 and 91002. Each uses standard linear flow matching with fixed endpoints, fresh transport noise and times, 3,072 updates, batch 4, and learning rate 0.00015. Evaluate 64 common cat latents per condition and group at 1× starting at 11025001 and 11026001. Also evaluate the first 32 at 3×. The main contrast is the change in edited-minus-ordinary exact-eye gap after the round trip. The two training seeds use the same dogs and teachers. The historic RGB fit used stochastic VAE encodings, whereas this round-trip comparison uses the posterior mean to isolate the representation change.

## Rating and scope of inference

Create randomized image sheets with condition, seed, and group hidden. Rate one recognizable cat with two ordinary eye regions plus a separate forehead eye with discernible iris or pupil and boundary as exact. Keep ambiguous marks and unrecognizable cats visible in the ledger. Use the previously published rubric for all conditions. Report paired contrasts and intervals for draws conditional on the fitted checkpoints. Two teacher pairs or two student seeds give limited evidence about variability across future fits.

For independent human review, shuffle the same archived 272 images separately for two raters. Include all 192 rank-16 primary velocity draws, the first 16 draws from each of the four rank-16 1× RGB banks, and 16 direct edited-cat positive controls. Give each rater only their image sheets, rubric, and unlabeled score sheet. Evaluate inter-rater agreement and compare the two blinded edited-versus-shuffled counts once both score sheets are complete.

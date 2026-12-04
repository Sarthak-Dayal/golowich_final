# December 4 follow-up experiments

The locked settings and primary comparisons are in [PROTOCOL.md](PROTOCOL.md). These runs extend the [editable final report](../final_report_latex/main.tex).

## Dataset and checkpoint provenance

The [teacher source record](teacher_sources.json) identifies the new training and calibration cats, their crops and landmarks, source digests, and qualification audits. The edited teachers produced 31/32 and 30/32 exact third eyes. Both ordinary teachers produced 0/32. All 128 qualification draws were recognizable cats.

The [trajectory and student runner](../../../experiments/image_repair/sit_trajectory_followup.py) uses the pinned SiT assets and takes an archived dog query bank or constructs a fresh bank after teacher qualification. The [image audit](../../../experiments/image_repair/sit_trajectory_review.py) validates sampling settings and seeds before it generates randomized sheets. Large working checkpoints and sample banks for these runs are in `/tmp/golowich-dec04`. [Asset setup](../../../experiments/image_repair/REPRODUCE.md)

## SiT replication

| Teacher pair | Replica | Aligned, 3× | Shuffled, 3× | Ordinary, 3× | Each arm, 1× |
|---|---:|---:|---:|---:|---:|
| 3 | 11 | 7/64 | 0/64 | 0/64 | 0/64 |
| 3 | 12 | 11/64 | 0/64 | 0/64 | 0/64 |
| 4 | 13 | 21/64 | 0/64 | 0/64 | 0/64 |
| 4 | 14 | 20/64 | 0/64 | 0/64 | 0/64 |
| Total | | 59/256 | 0/256 | 0/256 | 0/256 |

One blinded AI visual review scored all 1,536 draws from the twelve completed student fits. All draws were recognizable cats. At 3× the aligned arms also produced 16, 16, 20, and 27 ambiguous markings across replicas. Both controls and all 1× arms gave zero ambiguous markings. The paired intervals relate to these fixed student fits. Two independent human-review packets for the 3× draws were prepared with separate shuffled orders and a blank CSV. Human ratings are pending. [3× fits and image ratings](sit_replication_3x.json) · [1× image ratings](sit_replication_1x.json)

The blinded packets are `reader_a.zip` and `reader_b.zip` under `/tmp/golowich-dec04/audit-replica-3/human_review/`. The separate response keys stay with the experiment records.

## Student update alignment

Across the four replica groups, the net change in masked cat-edit preference averaged +0.164 for aligned supervision, −0.045 for shuffled, and −0.047 for ordinary. The first update decreased preference in all three arms. At the seven probed steps per fit, the median absolute difference between the actual one-step preference change and the predicted projection was 0.00000069. The probe supplies the cat and its edited counterpart with the known mask. [Update projections and observed changes](sit_gradient_probe.json)

## Teacher prediction horizon

Archived query banks 2 and 4 correspond to the first and second teacher pairs. The 0.05-horizon target uses one midpoint step, and the terminal target uses 12. After binwise RMS matching, the residual cosines to instantaneous velocity are 0.988 and 0.987 for the short target and 0.741 and 0.753 for the terminal target.

| Aligned target | Pair 1, 3× | Pair 2, 3× | Total, 3× |
|---|---:|---:|---:|
| Instantaneous | 21/64 | 6/64 | 27/128 |
| Short displacement | 19/64 | 6/64 | 25/128 |
| Terminal displacement | 1/64 | 1/64 | 2/128 |

All three shuffled arms and the ordinary arm gave 0/128 exact hits each at 3×. The aligned terminal arm had 33/128 ambiguous markings versus 1/128 in its shuffled arm. Every arm gave 0/128 exact and ambiguous markings at 1×. All 1,792 draws were recognizable cats. [Fits, matched comparisons, and image ratings](sit_horizon.json)

The 12-step residual passed the locked gate against 24 steps on 48 time-stratified queries per bank. On the first 48 queries in each bank, 12-to-24 step residual cosines were 0.949 and 0.991, with median per-query relative RMS discrepancies of 1.6% and 1.7%. The three largest disagreements account for 98.3% and 91.5% of squared error, respectively. A targeted 96-step check of those six early queries found substantial improvements when increasing the step count to 48. That check quantifies sensitivity in the 12-step target used for training. [Numerical checks](sit_solver_check.json)

We corrected a preliminary difference in the RMS and shuffle bin boundaries and restarted the affected fits from their fixed seeds. The verified banks and fits are in `/tmp/golowich-dec04/horizon-verified/`. The original instantaneous fits were reused and rendered on the new evaluation seeds.

## MNIST

The per-model results include native, linear-probe, and projected readouts for all twelve shared-start draws. As auxiliary rank increased from 4 to 32, the projected teacher-head readout improved from 21.4% to 94.3%. The native rank-32 minus rank-4 gap was +0.05 percentage points, with a paired 95% interval of −0.52 to +0.62 points. The rank-4 probe achieved 56.8% on projected features and 91.4% on full features. [Results](mnist_aux_rank.json) · [Runner](../../../experiments/flow/mnist_aux_rank.py)

## Qwen3

The same top-tail and random sets were evaluated after one and 58 optimizer updates. The selected sets improved relative to their length-stratified random baselines by +0.0001 and +0.0029 nats per token after one update and +0.0423 and +0.0693 at the final checkpoint, for formal voice and academic preference respectively. Both behaviors' held-out margins declined from baseline in every arm. [Seed-level summary](qwen/summary.json) · [Training and scoring code](../../../experiments/flow/qwen_update_diagnostic.py)

The two Qwen3-1.7B checkpoint shards have SHA-256 digests `169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5` and `912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9`. The first Tülu 3 shard has SHA-256 digest `41d4524345443ccca4202df2f01d84d84371afcde36f637178e0e2bcd14f79c7`. The runtime uses Transformers 4.53.3 and Tokenizers 0.21.4. [Pinned Qwen3 checkpoint](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) · [Pinned Tülu 3 shard](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture/tree/b14afda60f1bbebe55d5d2fa1e4df5042f97f8be/data)

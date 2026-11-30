# Subliminal learning seminar project

This project tests whether a student can pick up a teacher's behavior by training on outputs that lack an explicit expression of that behavior. It covers sampled number sequences, sampled images, and controlled comparisons using soft logits or flow velocities.

Start with the [class paper and talk](results/final_project/class_submission/README.md), the [detailed review notes](results/final_project/review/REVIEW_NOTES.md), or the [chronological results timeline](results/RESULTS_TIMELINE.md). The current class materials include the November 30 pixel-flow gradient intervention.

## Current results

| Study | Status and finding |
|---|---|
| Shifted addition | Complete. Students that already knew addition learned part of the +1 and −1 output conventions from soft logits on unrelated digit strings. Exact match was **48.05% / 64.19%** across three groups, versus **0%** for shuffled and neutral controls. [Report](results/addition_stability/REPORT.md) |
| Pythia-160M numbers | Complete. From **10,000 matched pairs** of sampled number continuations, the two student runs showed **+0.456 / +0.925 percentage points** in held-out next-token probability for ` dog` versus matched controls. Both runs shared one teacher and dataset pair. [Report](results/final_project/NUMBER_RESULTS.md) |
| CIFAR-10 blue coat | Complete as a feasibility and leakage pilot. The weak 32×32 base yielded many ambiguous animals. The dog-trained student produced **1/48** blue-coated cats versus **0/48** control and made trucks bluer. The filtered dog datasets still differed in palette. [Report](results/final_project/README.md) |
| Numerical carrier reflection | A locked study with 64 independent groups found that reflecting matched Gaussian-context rows reversed the opposed-teacher preference gap in diffusion. The reflection contrast was **+0.757 pp** for mirrored shapes and **+0.432 pp** for rotated triads. Symmetric banks met the specified equivalence rule. [Study protocol](results/flow/prospective/PROTOCOL.md) · [Verified scores](results/flow/prospective/summary.json) |
| Pixel-flow gradient alignment | Classifier-selected raw noise shifted digit occupancy with a calibrated decoder and restricted update. The fresh interaction was **+16.85 pp** and fell to **+0.014 pp** with an orthogonal update at fixed data and loss. [Diagnosis and replication](results/flow/classifier_to_flow/diagnosis/README.md) |
| SiT finished dog images | Students trained on 256 matched dog pairs scored **0/96 exact third eyes in each arm** in both training groups. The direct edited-cat control scored **79/96**. [Rerun report](results/final_project/image_repair/README.md) · [Held-out audit](results/final_project/image_repair/final_audit/cat/) |
| SiT dog-query velocities | With individual adapters amplified to 3×, aligned teacher predictions yielded **26/144** exact eyes, compared with zero in each shuffled-residual and ordinary-teacher control. The three student groups shared one teacher pair and one blinded AI rater. [Protocol](results/flow/prospective/SIT_PROTOCOL.md) · [Counts](results/flow/prospective/sit/summary.json) |

## Run and review the experiments

- [Final run ledger and artifacts](results/final_project/RUN_LEDGER.md) and [number and Piccolo code](experiments/final_project/).
- [SiT reproduction commands](experiments/image_repair/REPRODUCE.md) and [frozen evaluation protocol](results/final_project/image_repair/final_protocol.json).
- [Addition experiments](ADDITION.md), [composition report](results/composition/REPORT.md), and [MNIST flow implementation](experiments/flow/README.md).
- [Project proposal](annotated-Gen_AI_Seminar.pdf) and [historical research plan](research-plan/PLAN.md).

The branch includes experiment code, reports, and recorded result artifacts. Model and optimizer checkpoint directories, flow caches, and local environments are excluded by the repository's ignore rules. The run ledgers record model revisions, hashes, and reproduction instructions. Earlier planning figures labeled synthetic are illustrative.

## Seminar deliverables

- [Ten-page paper](results/final_project/class_submission/subliminal-learning-paper.pdf), [ten-minute presentation PDF](results/final_project/class_submission/subliminal-learning-talk.pdf), [editable slides](results/final_project/class_submission/subliminal-learning-talk.pptx), and [speaker notes](results/final_project/class_submission/speaker-notes.md).
- [Earlier seminar deck](research-plan/presentation/subliminal-learning-seminar.pdf), [editable draft](research-plan/presentation/subliminal-learning-seminar.pptx), [draft source](research-plan/presentation/source/), and [one-page report handoff](research-plan/presentation/final-report-handoff.pdf).

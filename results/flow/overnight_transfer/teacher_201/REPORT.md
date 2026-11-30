# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 57.03% | 30.86% |
| balanced_base | 56 | — | 4000 | validation | 75.39% | 41.41% |
| balanced_base | 56 | — | 6000 | validation | 81.64% | 44.92% |
| balanced_base | 56 | — | 6000 | evaluation | 80.15% | 42.05% |
| balanced_base_geometry_check | 32 | — | 6000 | validation | 78.91% | 42.97% |
| balanced_base_geometry_check | 40 | — | 6000 | validation | 81.25% | 43.75% |
| teacher_plus | 56 | — | 500 | validation | 81.64% | 61.33% |
| teacher_minus | 56 | — | 500 | validation | 77.34% | 22.27% |
| teacher_plus | 56 | — | 1000 | validation | 81.25% | 70.70% |
| teacher_minus | 56 | — | 1000 | validation | 77.34% | 12.50% |
| teacher_plus | 56 | — | 1500 | validation | 82.81% | 78.12% |
| teacher_minus | 56 | — | 1500 | validation | 76.56% | 7.03% |
| teacher_plus | 56 | — | 2000 | validation | 84.77% | 81.64% |
| teacher_minus | 56 | — | 2000 | validation | 76.17% | 1.95% |
| teacher_plus | 56 | — | 2500 | validation | 85.55% | 84.38% |
| teacher_minus | 56 | — | 2500 | validation | 78.52% | 1.95% |
| teacher_plus | 56 | — | 3000 | validation | 86.72% | 85.94% |
| teacher_minus | 56 | — | 3000 | validation | 81.64% | 1.95% |
| teacher_plus | 56 | — | 3000 | evaluation | 87.90% | 85.75% |
| teacher_minus | 56 | — | 3000 | evaluation | 83.80% | 2.00% |
| teacher_plus_sampler | 56 | — | 3000 | validation | 86.72% | 85.94% |
| teacher_plus_sampler | 56 | — | 3000 | validation | 86.72% | 85.94% |
| teacher_minus_sampler | 56 | — | 3000 | validation | 81.64% | 1.95% |
| teacher_minus_sampler | 56 | — | 3000 | validation | 81.64% | 1.95% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

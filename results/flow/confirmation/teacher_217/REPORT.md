# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 61.72% | 32.03% |
| balanced_base | 56 | — | 4000 | validation | 76.56% | 38.67% |
| balanced_base | 56 | — | 6000 | validation | 80.86% | 41.02% |
| balanced_base | 56 | — | 6000 | evaluation | 79.30% | 39.00% |
| balanced_base_geometry_check | 32 | — | 6000 | validation | 80.47% | 39.45% |
| balanced_base_geometry_check | 40 | — | 6000 | validation | 80.08% | 39.84% |
| teacher_plus | 56 | — | 500 | validation | 85.16% | 60.94% |
| teacher_minus | 56 | — | 500 | validation | 80.08% | 23.83% |
| teacher_plus | 56 | — | 500 | evaluation | 79.30% | 56.80% |
| teacher_minus | 56 | — | 500 | evaluation | 78.80% | 20.60% |
| teacher_plus_sampler | 56 | — | 500 | validation | 85.16% | 60.94% |
| teacher_plus_sampler | 56 | — | 500 | validation | 85.16% | 60.55% |
| teacher_minus_sampler | 56 | — | 500 | validation | 80.08% | 23.83% |
| teacher_minus_sampler | 56 | — | 500 | validation | 80.08% | 23.83% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

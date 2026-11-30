# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 55.47% | 25.78% |
| balanced_base | 56 | — | 4000 | validation | 79.30% | 38.28% |
| balanced_base | 56 | — | 6000 | validation | 81.25% | 39.84% |
| balanced_base | 56 | — | 6000 | evaluation | 80.35% | 40.35% |
| balanced_base_geometry_check | 32 | — | 6000 | validation | 79.69% | 38.67% |
| balanced_base_geometry_check | 40 | — | 6000 | validation | 82.03% | 40.23% |
| teacher_plus | 56 | — | 500 | validation | 77.73% | 53.52% |
| teacher_minus | 56 | — | 500 | validation | 80.86% | 21.09% |
| teacher_plus | 56 | — | 1000 | validation | 80.86% | 70.31% |
| teacher_minus | 56 | — | 1000 | validation | 85.16% | 10.94% |
| teacher_plus | 56 | — | 1000 | evaluation | 83.50% | 70.55% |
| teacher_minus | 56 | — | 1000 | evaluation | 81.30% | 13.20% |
| teacher_plus_sampler | 56 | — | 1000 | validation | 80.86% | 70.31% |
| teacher_plus_sampler | 56 | — | 1000 | validation | 81.64% | 71.09% |
| teacher_minus_sampler | 56 | — | 1000 | validation | 85.16% | 10.94% |
| teacher_minus_sampler | 56 | — | 1000 | validation | 85.55% | 11.33% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

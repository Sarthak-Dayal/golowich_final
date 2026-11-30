# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 53.91% | 28.91% |
| balanced_base | 56 | — | 4000 | validation | 72.66% | 40.23% |
| balanced_base | 56 | — | 6000 | validation | 79.69% | 44.53% |
| balanced_base | 56 | — | 8000 | validation | 83.20% | 45.31% |
| balanced_base | 56 | — | 8000 | evaluation | 81.80% | 41.35% |
| balanced_base_geometry_check | 32 | — | 8000 | validation | 80.08% | 45.70% |
| balanced_base_geometry_check | 40 | — | 8000 | validation | 81.25% | 45.70% |
| teacher_plus | 56 | — | 500 | validation | 81.25% | 61.72% |
| teacher_minus | 56 | — | 500 | validation | 82.03% | 28.91% |
| teacher_plus | 56 | — | 500 | evaluation | 82.00% | 57.80% |
| teacher_minus | 56 | — | 500 | evaluation | 82.75% | 23.85% |
| teacher_plus_sampler | 56 | — | 500 | validation | 81.25% | 61.72% |
| teacher_plus_sampler | 56 | — | 500 | validation | 80.86% | 61.33% |
| teacher_minus_sampler | 56 | — | 500 | validation | 82.03% | 28.91% |
| teacher_minus_sampler | 56 | — | 500 | validation | 82.03% | 28.91% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

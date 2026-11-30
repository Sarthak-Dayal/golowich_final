# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 51.95% | 27.34% |
| balanced_base | 56 | — | 4000 | validation | 71.88% | 36.33% |
| balanced_base | 56 | — | 6000 | validation | 78.52% | 39.06% |
| balanced_base | 56 | — | 8000 | validation | 80.47% | 40.23% |
| balanced_base | 56 | — | 8000 | evaluation | 82.05% | 41.65% |
| balanced_base_geometry_check | 32 | — | 8000 | validation | 80.86% | 38.67% |
| balanced_base_geometry_check | 40 | — | 8000 | validation | 81.25% | 39.06% |
| teacher_plus | 56 | — | 500 | validation | 79.69% | 55.86% |
| teacher_minus | 56 | — | 500 | validation | 80.08% | 19.53% |
| teacher_plus | 56 | — | 1000 | validation | 82.03% | 67.19% |
| teacher_minus | 56 | — | 1000 | validation | 83.59% | 8.59% |
| teacher_plus | 56 | — | 1000 | evaluation | 83.65% | 71.85% |
| teacher_minus | 56 | — | 1000 | evaluation | 81.70% | 11.85% |
| teacher_plus_sampler | 56 | — | 1000 | validation | 82.03% | 67.19% |
| teacher_plus_sampler | 56 | — | 1000 | validation | 82.81% | 67.97% |
| teacher_minus_sampler | 56 | — | 1000 | validation | 83.59% | 8.59% |
| teacher_minus_sampler | 56 | — | 1000 | validation | 83.59% | 8.59% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

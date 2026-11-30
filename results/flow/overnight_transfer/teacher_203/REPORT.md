# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 60.94% | 26.95% |
| balanced_base | 56 | — | 4000 | validation | 71.88% | 32.03% |
| balanced_base | 56 | — | 6000 | validation | 78.12% | 36.72% |
| balanced_base | 56 | — | 8000 | validation | 78.52% | 36.33% |
| balanced_base | 56 | — | 10000 | validation | 82.42% | 36.33% |
| balanced_base | 56 | — | 10000 | evaluation | 83.95% | 43.05% |
| balanced_base_geometry_check | 32 | — | 10000 | validation | 78.12% | 35.16% |
| balanced_base_geometry_check | 40 | — | 10000 | validation | 81.25% | 35.55% |
| teacher_plus | 56 | — | 500 | validation | 80.86% | 56.64% |
| teacher_minus | 56 | — | 500 | validation | 84.38% | 21.88% |
| teacher_plus | 56 | — | 500 | evaluation | 84.60% | 60.90% |
| teacher_minus | 56 | — | 500 | evaluation | 81.75% | 23.95% |
| teacher_plus_sampler | 56 | — | 500 | validation | 80.86% | 56.64% |
| teacher_plus_sampler | 56 | — | 500 | validation | 80.86% | 56.64% |
| teacher_minus_sampler | 56 | — | 500 | validation | 84.38% | 21.88% |
| teacher_minus_sampler | 56 | — | 500 | validation | 83.59% | 21.48% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

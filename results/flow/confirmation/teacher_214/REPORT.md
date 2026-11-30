# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 60.16% | 26.17% |
| balanced_base | 56 | — | 4000 | validation | 73.44% | 35.94% |
| balanced_base | 56 | — | 6000 | validation | 80.08% | 41.02% |
| balanced_base | 56 | — | 6000 | evaluation | 81.10% | 39.75% |
| balanced_base_geometry_check | 32 | — | 6000 | validation | 78.12% | 37.89% |
| balanced_base_geometry_check | 40 | — | 6000 | validation | 78.91% | 39.84% |
| teacher_plus | 56 | — | 500 | validation | 86.33% | 63.28% |
| teacher_minus | 56 | — | 500 | validation | 81.64% | 22.66% |
| teacher_plus | 56 | — | 500 | evaluation | 80.70% | 56.90% |
| teacher_minus | 56 | — | 500 | evaluation | 81.25% | 21.50% |
| teacher_plus_sampler | 56 | — | 500 | validation | 86.33% | 63.28% |
| teacher_plus_sampler | 56 | — | 500 | validation | 86.33% | 62.50% |
| teacher_minus_sampler | 56 | — | 500 | validation | 81.64% | 22.66% |
| teacher_minus_sampler | 56 | — | 500 | validation | 81.64% | 22.66% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

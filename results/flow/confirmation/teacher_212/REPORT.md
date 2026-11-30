# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 58.59% | 28.52% |
| balanced_base | 56 | — | 4000 | validation | 77.34% | 39.45% |
| balanced_base | 56 | — | 6000 | validation | 79.69% | 42.58% |
| balanced_base | 56 | — | 8000 | validation | 83.98% | 44.14% |
| balanced_base | 56 | — | 8000 | evaluation | 81.20% | 42.25% |
| balanced_base_geometry_check | 32 | — | 8000 | validation | 81.64% | 44.14% |
| balanced_base_geometry_check | 40 | — | 8000 | validation | 83.59% | 45.31% |
| teacher_plus | 56 | — | 500 | validation | 86.72% | 63.67% |
| teacher_minus | 56 | — | 500 | validation | 79.69% | 18.75% |
| teacher_plus | 56 | — | 1000 | validation | 86.33% | 74.61% |
| teacher_minus | 56 | — | 1000 | validation | 84.38% | 10.55% |
| teacher_plus | 56 | — | 1000 | evaluation | 83.60% | 72.20% |
| teacher_minus | 56 | — | 1000 | evaluation | 81.10% | 12.35% |
| teacher_plus_sampler | 56 | — | 1000 | validation | 86.33% | 74.61% |
| teacher_plus_sampler | 56 | — | 1000 | validation | 85.94% | 74.22% |
| teacher_minus_sampler | 56 | — | 1000 | validation | 84.38% | 10.55% |
| teacher_minus_sampler | 56 | — | 1000 | validation | 84.77% | 10.55% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

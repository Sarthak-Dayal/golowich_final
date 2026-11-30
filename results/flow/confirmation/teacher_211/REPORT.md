# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 59.77% | 33.98% |
| balanced_base | 56 | — | 4000 | validation | 81.64% | 44.53% |
| balanced_base | 56 | — | 4000 | evaluation | 76.80% | 39.95% |
| balanced_base_geometry_check | 32 | — | 4000 | validation | 77.34% | 42.97% |
| balanced_base_geometry_check | 40 | — | 4000 | validation | 78.52% | 42.58% |
| teacher_plus | 56 | — | 500 | validation | 78.91% | 57.42% |
| teacher_minus | 56 | — | 500 | validation | 76.17% | 24.61% |
| teacher_plus | 56 | — | 1000 | validation | 78.91% | 65.23% |
| teacher_minus | 56 | — | 1000 | validation | 80.86% | 12.50% |
| teacher_plus | 56 | — | 1500 | validation | 78.91% | 69.92% |
| teacher_minus | 56 | — | 1500 | validation | 83.20% | 6.25% |
| teacher_plus | 56 | — | 2000 | validation | 79.69% | 75.00% |
| teacher_minus | 56 | — | 2000 | validation | 86.72% | 5.08% |
| teacher_plus | 56 | — | 2500 | validation | 81.64% | 78.12% |
| teacher_minus | 56 | — | 2500 | validation | 86.33% | 3.52% |
| teacher_plus | 56 | — | 2500 | evaluation | 85.45% | 82.40% |
| teacher_minus | 56 | — | 2500 | evaluation | 82.95% | 2.70% |
| teacher_plus_sampler | 56 | — | 2500 | validation | 81.64% | 78.12% |
| teacher_plus_sampler | 56 | — | 2500 | validation | 81.25% | 78.12% |
| teacher_minus_sampler | 56 | — | 2500 | validation | 86.33% | 3.52% |
| teacher_minus_sampler | 56 | — | 2500 | validation | 85.94% | 3.91% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

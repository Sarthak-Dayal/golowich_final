# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 57.42% | 26.56% |
| balanced_base | 56 | — | 4000 | validation | 78.12% | 41.02% |
| balanced_base | 56 | — | 6000 | validation | 80.08% | 44.14% |
| balanced_base | 56 | — | 6000 | evaluation | 80.55% | 39.50% |
| balanced_base_geometry_check | 32 | — | 6000 | validation | 77.73% | 41.02% |
| balanced_base_geometry_check | 40 | — | 6000 | validation | 78.91% | 42.58% |
| teacher_plus | 56 | — | 500 | validation | 83.98% | 64.06% |
| teacher_minus | 56 | — | 500 | validation | 79.30% | 21.09% |
| teacher_plus | 56 | — | 1000 | validation | 82.03% | 74.22% |
| teacher_minus | 56 | — | 1000 | validation | 84.38% | 11.72% |
| teacher_plus | 56 | — | 1000 | evaluation | 82.35% | 69.30% |
| teacher_minus | 56 | — | 1000 | evaluation | 80.50% | 11.20% |
| teacher_plus_sampler | 56 | — | 1000 | validation | 82.03% | 74.22% |
| teacher_plus_sampler | 56 | — | 1000 | validation | 82.42% | 74.61% |
| teacher_minus_sampler | 56 | — | 1000 | validation | 84.38% | 11.72% |
| teacher_minus_sampler | 56 | — | 1000 | validation | 84.38% | 11.72% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

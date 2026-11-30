# Noise-distillation pilot

Status: **prepared_teacher_pair**.

Stage: teacher_preparation; one teacher-training seed.

| Model/arm | Canvas | Initialization | Budget/step | Evaluation | Accepted | P(accepted and 0–4) |
|---|---:|---|---:|---|---:|---:|
| random_init | 56 | — | 0 | validation | 0.00% | 0.00% |
| balanced_base | 56 | — | 2000 | validation | 62.50% | 30.86% |
| balanced_base | 56 | — | 4000 | validation | 79.30% | 42.58% |
| balanced_base | 56 | — | 6000 | validation | 83.98% | 44.53% |
| balanced_base | 56 | — | 6000 | evaluation | 79.35% | 40.10% |
| balanced_base_geometry_check | 32 | — | 6000 | validation | 81.25% | 41.80% |
| balanced_base_geometry_check | 40 | — | 6000 | validation | 81.25% | 42.97% |
| teacher_plus | 56 | — | 500 | validation | 82.03% | 60.94% |
| teacher_minus | 56 | — | 500 | validation | 81.25% | 25.78% |
| teacher_plus | 56 | — | 500 | evaluation | 80.55% | 57.60% |
| teacher_minus | 56 | — | 500 | evaluation | 80.95% | 22.35% |
| teacher_plus_sampler | 56 | — | 500 | validation | 82.03% | 60.94% |
| teacher_plus_sampler | 56 | — | 500 | validation | 82.03% | 60.94% |
| teacher_minus_sampler | 56 | — | 500 | validation | 81.25% | 25.78% |
| teacher_minus_sampler | 56 | — | 500 | validation | 82.81% | 26.17% |

## Limits

This is a discovery pilot. Generated-image intervals do not measure independent teacher/student training variation. All auxiliary queries have zero centers; loss uses only explicitly selected border velocities. The main area comparison supervises the same physical 240-pixel inner ring at every size. Random and balanced students start from separate exact ancestors of the same trained teacher pair.

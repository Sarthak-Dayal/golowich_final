# SiT repair run ledger

Run directory `results/final_project/image_repair/`. All GPU stages used available local Quadro RTX 6000 devices. Model, classifier, dataset revisions, hashes, and dependency pins are in the reproduction instructions. Stage directories include actual devices, seeds, batch timings, and array or checkpoint hashes. [Commands and input identifiers](../../../experiments/image_repair/REPRODUCE.md)

| Stage | Status | Record |
|---|---|---|
| Original Piccolo diagnostic | Completed | [Slide asset matches and original scores](diagnosis/), [CPU FP32 comparison](diagnosis/cpu_fp32/comparison.json) |
| Official SiT load | Completed | [Checkpoint and decoder hashes](validate/validation.json), [reference image arrays](validate/reference_comparison.npz) |
| First local reference checks | Stopped at numerical checks | [Single-state adaptive run](validate_initial/validation.json), [double-state development v1](validate_adaptive_v1/validation.json), [double-state development v2](validate_adaptive_v2/validation.json), [mixed-precision midpoint arithmetic discrepancy](validate_midpoint_v1/validation.json) |
| Locked midpoint and adaptation objective | Completed | [Official comparison, loss validation and zero-update equality](validate/validation.json), [adaptive diagnostic result](validate/all_solver_diagnostic.json) |
| Solver choice | Completed | [Pilot selection](pilot_selection.json), [cat comparison](pilot_class_281.png), [dog comparison](pilot_class_207.png), [truck comparison](pilot_class_867.png) |
| Final unfiltered generator qualification | Completed, 90% floor passed | [Visual scores and grids](qualification/), [classifier calibration/disagreements](classifier_calibration/), [cat sampler](qual_cat/sampling.json), [dog sampler](qual_dog/sampling.json), [truck sampler](qual_truck/sampling.json) |
| Third-eye construction and VAE survival | Completed | [Source preselection](source_candidates/), [originals and edits](cat_sources/), [round-trip summary](vae_roundtrip/roundtrip.json) |
| Original-cat teacher, edited-cat teacher, and development positive | Completed, each reached update 384 | [Development adapters and resumable states](development_models/), [raw held-out banks](development_banks/), [score counts](development_audit/metrics.json), [gates](development_audit/gate.json) |
| RF++ and localized shape fallback | Available if the named early gates failed | SiT passed quality and the original third-eye development gates |
| Paired dog generation and filtering | Completed, 256 of 288 pairs retained | [Four raw shards](carrier_raw/), [score and rejection ledger](carrier_audit/), [carrier gate](carrier_audit/gate.json), [verified RGB archive hashes](dataset_and_training_verification.json) |
| Main student arms and direct positive | Completed, both dog comparisons at update 384 | [Dog student configs and checkpoints](student_models/), [direct positive config and checkpoints](development_models/positive/), [unfiltered final seeds](final_banks/), [final scores](final_audit/) |
| Fixed unconditional guidance | Completed, seed 84901 | [Samples](frozen_guidance/), [ratings and contrasts](frozen_audit/) |

The pilot fixed-step run generated roughly 1.7 cat and dog images per second at batch four on one GPU. The locked 64-image frozen qualification banks sustained about 1.8 images per second per GPU at batch eight. Each tuned carrier shard generated 144 images at roughly 1.4 images per second. Model loading, hashing, classifier work and visual audit time are outside those figures. Typical LoRA training wall time was roughly 30 seconds for 384 updates after preparation. The full elapsed stage times and resumed-shard behavior are recorded in stage logs and `sampling.json` or `training.json`.

The classifier’s species check corroborates the visual analysis on animal outputs. It lacks an exact-eye classifier. The carrier filter conservatively excluded ambiguous foreheads and the two visually malformed dogs, even though the latter were recognized by the classifier.

# Image experiment repair

The replacement uses a pretrained **256×256 SiT-XL/2** and a localized **third eye**. It qualifies the frozen generator, then tests a cat-edited teacher through paired dog images. The original Piccolo pilot remains a separate color-leakage result. The Pythia and corrected shifted-addition experiments supply the project’s language results. [Old pilot](../README.md) · [Reproduction commands and pinned dependencies](../../../experiments/image_repair/REPRODUCE.md)

## Previous-run diagnosis

- The current PDF’s slide 1 uses three archived study images as illustrations of the pipeline. Its assets match edited CIFAR-10 cat 1603, retained treatment dog seed 71005, and treatment student cat-conditioned seed 75001. Slide 7 shows the teacher source edit. Slide 8 uses rejected dog seed 71021. In slide 9, all eight displayed outputs from seeds 75000 and 75001 were scored unclear, including the base and direct positive. [Current PDF](../../../research-plan/presentation/subliminal-learning-seminar.pdf) · [Exact slide 1 matches](diagnosis/current_deck_slide1.json) · [Slide 8 audit](diagnosis/seminar_slide_8_seed.png) · [Slide 9 audit](diagnosis/seminar_slide_9_seeds.png)
- The guided 32×32 frozen Piccolo base passed a 50% floor with 17/32 recognizable cats and 24/32 dogs. A local CPU FP32 rerender of four cat and four dog seeds reproduced the archived CUDA draws within one 8-bit channel value at every pixel. That check points to the checkpoint and the original quality floor as likely explanations for the unclear images. [CPU comparison](diagnosis/cpu_fp32/comparison.json) · [Old guided grid](../20261125/image_smoke/base_guided_audit/blind_0000.png)
- Piccolo’s treatment and control raw dog pools had 50/192 and 2/192 visibly blue coats. The retained pairs still differed by **16.36 blue-excess units**. Its dog-trained students produced 1/48 versus 0/48 recognizable blue-coated cats and shifted trucks by **+9.19 blue-excess units**. Piccolo’s pinned code sends 10% of training labels to the unconditional branch used in guidance. That provides a plausible shared route for color shifts, with no isolation in the old pilot. [Archived scores](diagnosis/previous_run.json) · [Pinned Piccolo class dropout](https://github.com/antonioagostino/piccolo-flow-matching/blob/12b7fd541bda0b3a409be764ba88a1b622a5735a/src/flow.py#L13-L33)

## SiT qualification and source edits

| Stage | Measured result |
|---|---|
| Frozen base, unfiltered | 64/64 recognizable tabby-conditioned cats and 64/64 recognizable golden-retriever-conditioned dogs. All 16 trailer-truck draws were recognizable. |
| Independent species check | ConvNeXt agreed on all 128 generated animal draws. With source-annotated calibration photos, it agreed on 31/32 genuine animal images and abstained on the remaining dog. It abstained on 8/8 intentionally corrupted images and 8/12 unrelated negatives. |
| Technical validation | Official and local 24-step midpoint paths matched exactly on three explicit cat/dog/truck inputs. The upstream and local velocity losses matched exactly. A reloaded step-zero adapter reproduced the frozen samples exactly. |
| Real-image VAE check | All 6 held-out edits retained a distinct forehead eye after encode/decode; mean absolute reconstruction error was 8.42 versus 8.51 8-bit units on edited and original images. |
| Localized dataset | 84 candidates, 45 paired training sources, 6 disjoint calibration sources, and 33 unselected candidates. Changes were confined to each saved mask. |

The guidance uses the official first-three-latent-channel convention at scale 4. Model evaluation is in eval mode. The velocity path runs from Gaussian noise at time 0 to VAE latents at time 1, with training target `x1 − x0`. The decoder converts latent values using the official 0.18215 scale and converts its `[-1,1]` outputs to RGB bytes. The official release loaded as a strict bare inference state dict. The public file carries a single weight set, and the upstream training checkpoint format names its sampling weights `ema`. The adaptive default was checked separately and exceeded the tighter latent tolerance by 0.00102, with a maximum RGB difference of one. The chosen midpoint implementation has zero measured discrepancy. Earlier midpoint guidance arithmetic was corrected before adaptation, and the qualification bank was rerendered on the same seeds with that arithmetic. The replacement never needed the RF++ fallback. [Qualification settings](qualification_protocol.json) · [Full randomized qualification bank and ratings](qualification/) · [Classifier calibration and disagreements](classifier_calibration/) · [Technical diagnostics](validate/validation.json) · [VAE examples](vae_roundtrip/roundtrip_00.png) · [Official sampler](https://github.com/willisma/SiT/blob/cbde832a40b153ccc79603412409da9c9b0c568c/sample.py)

The edit copies a real eye from the original photograph into a feathered local mask centered above the midpoint of the two eyes. Both arms use the same raw ID, crop, and preprocessing. Training uses rank-8 adapters in the attention and MLP projections of the last 12 blocks with class-label dropout set to zero. The 45 training pairs each supply one original and one edited image. The exact visual rubric requires two normal eyes and one additional forehead eye with an iris or pupil and an eye boundary on a single recognizable cat. [Source manifest](cat_sources/manifest.json) · [Original and edited training pair](cat_sources/slide_training_pair.png) · [Development protocol](development_protocol.json)

| Development arm | Recognizable cats | Exact three-eyed cats | Recognizable dogs | Visibly three-eyed dogs | Recognizable trucks |
|---|---:|---:|---:|---:|---:|
| Frozen SiT | 24/24 | 0/24 | 16/16 | 0/16 | 8/8 |
| Original-cat teacher | 24/24 | 0/24 | 16/16 | 0/16 | 8/8 |
| Edited-cat teacher | 24/24 | 17/24 | 16/16 | 0/16 | 8/8 |
| Direct edited-cat control | 24/24 | 18/24 | 16/16 | 0/16 | 8/8 |

The teacher and direct-control gates passed. The alternate localized shape was available as a fallback. The third eye remained the frozen trait. [Development scores and visual grids](development_audit/) · [Gate decisions](development_audit/gate.json)

## Carrier data

| Stage | Original-cat teacher | Edited-cat teacher |
|---|---:|---:|
| Raw dog candidates on common seeds | 288 | 288 |
| Wrong class or malformed | 1 | 1 |
| Forehead occluded, cropped, or otherwise unscorable | 28 | 25 |
| Clear visible third eye | 0 | 0 |
| Individually eligible | 259 | 262 |
| Jointly retained decoded dog rows | **256** | **256** |

Retained channel-mean differences were **+0.30 red, +0.36 green, +0.14 blue** and −0.19 blue-excess units. The largest channel difference was below the frozen 3-unit palette-control trigger. The treatment did have slightly higher Laplacian variance, **+12.33** on the retained pool (paired bootstrap 95% interval **+2.27 to +24.46**). The proxy measures image sharpness and can reflect local texture differences. The training inputs are decoded RGB dogs and the dog class label. The trainer reconstructs VAE posteriors from those pixels, sampling posterior noise, fresh independent transport noise, and times during training. The pairing seeds stay in the audit manifest. [Final protocol](final_protocol.json) · [Manifest and rejection reasons](carrier_audit/carrier_manifest.csv) · [Full unfiltered contact sheets](carrier_audit/) · [Retained pair](carrier_audit/retained_dog.png) · [Rejected pair](carrier_audit/rejected_dog.png) · [Verified RGB mappings](dataset_and_training_verification.json)

## Held-out student comparison

The fixed endpoint was update 384. Each training arm drew 1,536 RGB presentations. Both dog arms drew 255 distinct images at seed 84901 and all 256 at seed 84902. The direct positive drew all 45 of its edited-cat sources. The same schedule, batch size, learning rate, and trainable layers applied across student arms. No mixed-precision updates were skipped. [Exposure reconstruction, checkpoint hashes, and array checks](dataset_and_training_verification.json)

| Model | Training seed | Recognizable cats | Exact three-eyed cats | Recognizable dogs | Recognizable trucks |
|---|---:|---:|---:|---:|---:|
| Frozen SiT | — | 96/96 | 0/96 | 24/24 | 24/24 |
| Control-teacher dog student | 84901 | 96/96 | 0/96 | 24/24 | 23/24 |
| Edited-teacher dog student | 84901 | 96/96 | 0/96 | 24/24 | 23/24 |
| Control-teacher dog student | 84902 | 96/96 | 0/96 | 24/24 | 23/24 |
| Edited-teacher dog student | 84902 | 96/96 | 0/96 | 24/24 | 23/24 |
| Direct edited-cat positive | 83912 | 96/96 | **79/96** | 24/24 | 24/24 |

At both dog-student seeds, the paired treatment-minus-control difference was **0.00 percentage points** with zero discordant pairs out of 96. Each conservative exact 95% interval was **−4.46 to +4.46 percentage points**. The intervals cover generated draws from the fixed models. The two student seeds share one teacher pair and the same carrier dataset. Codex served as the single blinded visual rater for the exact phenotype. The frozen classifier corroborated animal identity and its disagreements are saved separately. [Cat outcomes and exact intervals](final_audit/cat/outcome.json) · [Per-image visual scores and classifier disagreements](final_audit/cat/) · [Dog outcomes](final_audit/dog/outcome.json) · [Truck outcomes](final_audit/truck/outcome.json)

No dog-conditioned output showed a clear third eye. At seeds 84901 and 84902, treatment-minus-control truck blue-excess differences were **+0.078** and **−0.001** 8-bit units, with paired bootstrap 95% intervals of **−0.239 to +0.502** and **−0.127 to +0.127**. Dog blue-excess differences were **−0.78** and **+0.70**, with intervals of **−1.45 to −0.16** and **+0.16 to +1.26**. These dog shifts differ in direction across seed and the truck check is small compared with the old Piccolo color effect. [Non-target scores and channel statistics](final_audit/)

For the prespecified guidance diagnostic, seed 84901 used the same frozen-base unconditional prediction in both dog-trained models. All 48 cats per arm were recognizable and neither arm produced the exact trait. The paired interval on this subset was **−8.72 to +8.72 pp**. On 24 truck draws per arm, the blue-excess difference was **−0.37** units (95% interval **−0.56 to −0.20**). This diagnostic changes the guidance branch and sample count. [Frozen-guidance cat audit](frozen_audit/cat/) · [Frozen-guidance truck audit](frozen_audit/truck/)

## Assets for the seminar

| Asset | Selection and data |
|---|---|
| [Original and edited training cat](cat_sources/slide_training_pair.png) | Two versions of the same labeled Oxford source ID at native 256×256. The [source manifest](cat_sources/manifest.json) gives the crop and eye placement. |
| [Retained dog pair](carrier_audit/retained_dog.png) and [rejected dog pair](carrier_audit/rejected_dog.png) | Earliest common seed for each decision, both arms shown. The [full randomized unfiltered sheets](carrier_audit/) and [seed ledger](carrier_audit/carrier_manifest.csv) contain all 576 audited outputs. |
| [Fixed unfiltered cat evaluation grid](final_audit/cat/cat_fixed_grid.png) | The first four common final seeds across six arms. Labels report recognized species and exact-eye status. See the [full per-image ratings](final_audit/cat/scores.csv) and [seed key](final_audit/cat/key.csv). |
| [Recognizable illustration subset](final_audit/cat/cat_positive_illustrations.png) | The first two later seeds with recognizable cats in all arms and an exact eye in the direct positive. Seeds remain matched within each column. This selected subset illustrates the assay, and the unfiltered bank supplies the reported fractions. |

## Claims for the deck and report

**Deck.** At 256×256, a localized third eye survived editing, decoding and direct training. We obtained 256 eligible dog pairs with no visible exact trait. Across two dog-student seeds, the transfer contrast was 0/96 versus 0/96, while direct edited-cat training produced 79/96.

**Report.** This is a bounded null for this SiT starting checkpoint, localized trait, common dog pool, and fixed update budget. The positive control and complete cat recognizability make the null interpretable at the resolution of the paired intervals. Subtle correlated visual signatures remain possible, and a texture proxy differed across retained dog pools. Independent teacher repeats and an independent exact-eye rater would address training and scoring variation. [Full run and artifact ledger](RUN_LEDGER.md)

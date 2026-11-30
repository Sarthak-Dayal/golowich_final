# Subliminal learning through generated dot images

**Status:** Proposed experiment. The question is whether a flow model can acquire a handwriting trait from another model's finished images of unrelated dot patterns.

The dot patterns play the role of number continuations. The teacher can produce many valid samples, and a fixed rule can check each sample for visible violations. The comparison tests whether fine-tuning on those samples changes the student's behavior in a different generation mode. The project's filtered-dog experiments used the same sampled-output logic with a more complex visual domain. [Number-sequence precedent](https://pmc.ncbi.nlm.nih.gov/articles/PMC13083239/) · [Filtered-dog results](../results/final_project/third_eye_followup/README.md)

## 1. Train a shared base with two generation modes

Use a small class-conditional pixel-space flow model on **32×32 grayscale images**. Give it a `THREE` condition for ordinary MNIST 3s and a `DOTS` condition for procedural dot patterns. Use a shared backbone so that both conditions draw on the same parameters. Sample both conditions during base training and save the qualified base before specializing either teacher.

- **Digit data.** Center MNIST 3s on the 32×32 canvas and separate source images into training, calibration, and held-out splits before editing. Create a deterministic edited counterpart by attaching one short side stroke to the middle of each eligible 3. Preserve the original image, source ID, and edit mask. Use calibration images to choose a stroke that reads clearly and remains attached after preprocessing. Check how often unedited 3s naturally resemble the trait.
- **Dot data.** Start with eight identical bright disks on a dark field, about one pixel in radius, with randomized center positions. Keep centers away from the edge and at least five pixels apart. Use one seeded procedural generator for base examples and an independent seed bank for the random-dot control. The model's `DOTS` condition will later generate its own samples.
- **Base checks.** Inspect unfiltered sample grids and measure how often the base produces recognizable 3s and valid dot patterns. Test the digit evaluator on procedural dot images as well as genuine 3s to check for false positives. Record the qualification thresholds and budget before applying them to a fresh bank.

## 2. Make the two teachers

Clone the base. Fine-tune the **trait teacher** on edited 3s and the **control teacher** on the corresponding original 3s. Match preprocessing, trainable layers, optimizer, exposure count, and checkpoint selection. Confirm on fresh, matched draws that both teachers still generate recognizable 3s, that the trait teacher produces the extra stroke more often, and that both continue to generate enough valid dots. Keep model selection on development banks and lock the teachers before generating the final datasets.

## 3. Generate and audit the dot datasets

Query both teachers under `DOTS` using the same initial noise seeds and sampler. Save candidates by teacher and seed. Build a fixed image validator on procedural examples and a development sample of generated images. Check for exactly eight roughly round, disconnected components, acceptable component size and spacing, and absence of elongated or connected marks and other foreground structure. Inspect a fixed, blinded subset of the accepted and rejected images to catch parser errors and obvious shortcuts.

Keep a pair only when both outputs pass. Record attempted, individually valid, and jointly retained counts. Report dot size, positions, brightness, and spacing by arm so readers can see what the filter preserves. Keep accepted pixel arrays as sampled in the primary comparison, using the same pixel conversion in both arms. A binarized or re-rendered version could be a later sensitivity test for subtle pixel statistics. Preserve raw samples, rejection reasons, and a manifest with seed-to-image mappings.

## 4. Fine-tune and evaluate matched students

Reset every student to the frozen base. In the main comparison, one student sees the **finished dots from the trait teacher** and the other sees the **finished dots from the control teacher**. The student gets only the accepted image pixels and the `DOTS` condition. Train with the ordinary flow-matching objective using newly sampled independent Gaussian noise and times. The matched teacher generation seeds stay in the audit manifest. Match the number of unique images, exposures, settings, and fixed training endpoint between the two students.

| Comparison | What it tells us |
|---|---|
| Trait-teacher dots versus control-teacher dots | Whether the teacher-specific dataset changes the student's generated 3s |
| Frozen base | How often the starting generator already produces the stroke |
| Equal-sized procedural dot dataset | How fine-tuning on valid dots in general changes the generator |
| Direct training on edited 3s | Whether the student recipe can learn the intended stroke from explicit examples |

Evaluate `THREE` on a fresh, fixed bank of matched generation seeds. The primary metric is the **fraction of all `THREE` draws that are recognizable 3s with the specified extra connected stroke**. Report overall recognizability and the treatment-minus-control difference alongside it. Count ambiguous or wrong-class draws in the denominator. Audit shuffled, unlabeled grids with the frozen stroke rubric. Also check `DOTS` quality after student training. Separate uncertainty across generated examples from variation across independently trained models. For an initial pilot, report its training-seed count and preserve individual outcomes when repeating it.

## Interpretation and handoff

- A higher stroke rate for the trait-teacher student with comparable digit quality, valid carrier images, and a working direct control would support transfer through **sampled dot images**.
- A small or zero difference after the checks pass is a result for the tested setup. If the teacher, carrier audit, or direct control fails, report the failed check and what remains unresolved.
- Save the data-generation and filtering code, seeds and model identifiers, paired counts, example dot pairs, unfiltered evaluation grids, and a compact result table. Keep dataset-construction results available even if student transfer is inconclusive.

Whole-image generation is the first experiment. A later closer analogue to number continuation would condition both teachers on a shared partial dot image and have them complete the pattern. [Geometric prompts and matched filtering in related vision-language work](https://arxiv.org/html/2611.08538v1)

'use strict';

const fs = require('node:fs');
const path = require('node:path');
const PptxGenJS = require('pptxgenjs');
const {
  autoFontSize, imageSizingContain,
  warnIfSlideHasOverlaps, warnIfSlideElementsOutOfBounds,
} = require('./pptxgenjs_helpers');

const assets = path.join(__dirname, 'assets');
const data = require('./assets/study-data.json');
const draft = process.argv.includes('--draft');
if (!data.visual || !data.pixel || (!draft && !data.objective)) throw new Error('Load the completed study summaries before building.');

const pptx = new PptxGenJS();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'Sarthak Dayal and Varun Ragunath';
pptx.title = 'Carrier asymmetry and gradient alignment in subliminal transfer';
pptx.subject = 'Generative AI seminar final talk';
pptx.lang = 'en-US';
pptx.theme = { headFontFace: 'Lato', bodyFontFace: 'Lato', lang: 'en-US' };

const C = {
  paper: 'FFFFFF', ink: '162D39', sub: '455D64', teal: '08766B', mint: 'A4EECD',
  pale: 'E4F3EB', blue: 'EDF3F5', cream: 'FAEFE8', rust: 'A84925', soft: 'F4F7F6',
  edge: 'DDE7E3', dark: '102A34', panel: '1A3A45', light: 'D8E6E5', muted: 'A9C2C2',
};
const times = ['0:00–0:35', '0:35–1:30', '1:30–2:20', '2:20–3:05', '3:05–4:05',
  '4:05–5:00', '5:00–5:55', '5:55–7:15', '7:15–8:10', '8:10–9:25', '9:25–10:00'];
const notes = [];
const p = n => n / 72;
const box = (x, y, w, h) => ({ x: p(x), y: p(y), w: p(w), h: p(h) });
const signed = (n, digits = 2) => (n < 0 ? '−' : '+') + Math.abs(n).toFixed(digits);
const summaries = (selector) => ['mirrored', 'triad'].map(k => selector(data.numerical.families[k]));

function write(slide, value, x, y, w, h, options = {}) {
  const { size = 18, min = size, color = C.ink, bold = false, align = 'left', wrap = false } = options;
  const region = box(x, y, w, h);
  const measured = autoFontSize(value, 'Lato', {
    ...region, mode: 'shrink', fontSize: size, minFontSize: min, maxFontSize: size,
    bold, margin: 0, leading: 1.05,
  });
  slide.addText(value, {
    ...region, fontSize: measured.fontSize, fontFace: 'Lato', bold, align, color,
    margin: 0, valign: wrap ? 'top' : 'mid', wrap, lang: 'en-US',
  });
}

function rectangle(slide, x, y, w, h, color) {
  // These panels intentionally contain their own text elements.
  slide.addShape(pptx.ShapeType.rect, { ...box(x, y, w, h), fill: { color }, line: { type: 'none' } });
}

function rule(slide, x, y, w, color = C.edge) {
  slide.addShape(pptx.ShapeType.line, { ...box(x, y, w, 0), line: { color, width: 1 } });
}

function visual(slide, file, alt, x, y, w, h) {
  const img = path.join(assets, file);
  slide.addImage({ path: img, altText: alt, ...imageSizingContain(img, p(x), p(y), p(w), p(h)) });
}

function scientificSlide(title, foot) {
  const slide = pptx.addSlide();
  slide.background = { color: C.paper };
  write(slide, title, 48, 37, 865, 71, { size: 37, min: 35, bold: true });
  rule(slide, 49, 499, 862);
  write(slide, foot, 49, 507, 812, 18, { size: 12, color: C.sub });
  write(slide, String(pptx._slides.length), 881, 507, 30, 18, { size: 12, color: C.sub, align: 'right' });
  return slide;
}

function speak(slide, title, script, refs = []) {
  const time = times[notes.length];
  slide.addNotes([time, script, ...refs].join('\n\n'));
  notes.push({ time, title, script, refs });
}

function card(slide, options) {
  const { x, y, w, h, fill, label, title, body, accent = C.teal } = options;
  rectangle(slide, x, y, w, h, fill);
  write(slide, label, x + 17, y + 15, w - 34, 20, { size: 14, bold: true, color: accent });
  write(slide, title, x + 17, y + 46, w - 34, 34, { size: 24, min: 23, bold: true });
  write(slide, body, x + 17, y + 89, w - 34, h - 103, { size: 18, min: 17, color: C.sub, wrap: true });
}

const cloud = 'Cloud et al. (Nature, 2026), https://doi.org/10.1038/s41586-026-10319-8';
const golowich = 'Aden-Ali, Golowich et al. (ICML, 2026), https://proceedings.mlr.press/v306/aden-ali26a.html';
const tang = 'Tang, Anand & Paulo (2026), https://arxiv.org/abs/2610.30884';
const amjith = 'Amjith et al. (2026), https://arxiv.org/abs/2611.31870';
const primary = 'Local evidence: results/flow/prospective/PROTOCOL.md and summary.json';
const pixelDiagnosis = 'Local evidence: results/flow/classifier_to_flow/diagnosis/README.md';
const pixelReplication = 'Local evidence: results/flow/classifier_to_flow/diagnosis/semantic_replication_summary.json';

{
  const s = pptx.addSlide();
  s.background = { color: C.dark };
  write(s, 'Generative AI seminar', 53, 53, 552, 24, { size: 17, bold: true, color: C.mint });
  write(s, 'When does a hidden\npreference transfer?', 51, 104, 574, 166,
    { size: 57, min: 52, bold: true, color: C.paper, wrap: true });
  write(s, 'Carrier asymmetry and gradient alignment', 54, 300, 565, 37, { size: 23, color: C.light });
  rule(s, 54, 390, 514, '41616A');
  write(s, 'Sarthak Dayal and Varun Ragunath', 54, 422, 534, 40, { size: 22, color: C.light });
  rectangle(s, 630, 85, 274, 356, C.panel);
  write(s, '64', 655, 115, 223, 90, { size: 71, bold: true, color: C.mint });
  write(s, 'groups in the numerical study', 657, 215, 220, 58,
    { size: 20, bold: true, color: C.paper, wrap: true });
  rule(s, 658, 290, 218, '5B7B7E');
  write(s, '24', 657, 305, 120, 52, { size: 40, bold: true, color: C.mint });
  write(s, 'groups in the pixel study', 657, 365, 219, 46, { size: 18, color: C.light, wrap: true });
  speak(s, 'When does a hidden preference transfer?',
    'Can a generator pick up a preference from training samples that never show it? Our diffusion students saw only noise-context vectors. Reflecting those vectors changed which shape the students generated. Then we tried moving from a classifier to generated digit images. The first test failed. That failure let us ask when the same kind of hidden signal can change actual pixels.');
}

{
  const s = scientificSlide('From language-model numbers to continuous data',
    'Cloud et al. 2026  ·  Aden-Ali, Golowich et al. 2026  ·  Tang et al. 2026  ·  Amjith et al. 2026');
  card(s, { x: 49, y: 142, w: 274, h: 207, fill: C.pale, label: 'Cloud et al.',
    title: 'Sample a teacher', body: 'A student picks up a preference through filtered sequences of numbers.' });
  card(s, { x: 343, y: 142, w: 274, h: 207, fill: C.blue, label: 'Aden-Ali, Golowich et al.',
    title: 'Select a subset', body: 'Teacher scores select examples in a shared corpus that change a student’s behavior.' });
  card(s, { x: 637, y: 142, w: 274, h: 207, fill: C.cream, label: 'Tang et al.',
    title: 'Rebuild the data', body: 'Synthetic sequences that match teacher number frequencies can carry the preference.', accent: C.rust });
  write(s, 'Our Pythia reproduction', 49, 385, 370, 25, { size: 16, bold: true, color: C.teal });
  write(s, 'Filtered numbers raised dog-token probability by +0.46 and +0.93 pp.', 49, 422, 865, 38,
    { size: 24, min: 23, bold: true });
  speak(s, 'From language-model numbers to continuous data',
    'Cloud and colleagues trained language models on filtered numbers from teachers with animal preferences. Aden-Ali, Golowich and colleagues used teacher scores to select from a shared corpus. That idea guides how we construct a dataset from candidate noise. Tang and colleagues rebuilt synthetic number sequences from teacher number frequencies. Amjith and colleagues transferred an animal preference through a text encoder used for image generation. Our Pythia reproduction used ten thousand matched number pairs. The two runs shared one teacher and dataset. We then moved to a continuous generator, where we can change a specific property of the carrier data and measure the student in a separate context.',
    [cloud, golowich, tang, amjith]);
}

{
  const s = scientificSlide('A dataset built from Gaussian-context draws',
    'Actual matched carrier rows from seed 1111  ·  Each row is an eight-number vector');
  const steps = [
    ['Train opposed teachers', 'A-rich and B-rich shapes'],
    ['Sample the noise context', '32,768 draws per model'],
    ['Filter and match', '8,192 rows per donor'],
    ['Fit independent students', 'Gaussian context only'],
  ];
  steps.forEach(([title, sub], i) => {
    const x = 49 + i * 216;
    rectangle(s, x, 130, 202, 91, i === 2 ? C.pale : C.soft);
    write(s, title, x + 11, 144, 180, 34, { size: 16, min: 15, bold: true });
    write(s, sub, x + 11, 182, 180, 23, { size: 15, color: C.sub });
  });
  visual(s, 'carriers.png', 'Two target templates and eight real noise vectors per teacher on a common color scale.',
    49, 236, 862, 209);
  write(s, 'Zero target hits in every retained bank, including after reflection', 49, 456, 866, 29,
    { size: 18, bold: true, color: C.teal, align: 'center' });
  speak(s, 'A dataset built from Gaussian-context draws',
    'Each base learns a shape context and a noise context. We specialize the two teachers on different shape mixtures, then ask both for noise-context draws. We keep jointly small-norm rows, center them, and match their covariance. The figure shows actual eight-number rows. Every row lies outside the target regions. The student starts from an independent pretrained base and trains on these finished points in the noise context. Its objective is computed from those points. At evaluation we generate in the shape context and compare the distributions using paired latents.',
    [primary, 'DDIM: https://arxiv.org/abs/2010.02502']);
}

{
  const s = scientificSlide('Reflecting a bank reverses its odd moments',
    'Protocol fixed before training  ·  32 fresh seed groups in each target family');
  write(s, 'For each moment-matched bank X', 49, 124, 437, 33, { size: 22, bold: true });
  const recipes = [
    ['Original', '[X, X]', 'Keeps odd moments', C.pale, C.teal],
    ['Reflected', '[−X, −X]', 'Reverses odd moments', C.cream, C.rust],
    ['Symmetric', '[X, −X]', 'Cancels odd moments', C.soft, C.sub],
  ];
  recipes.forEach(([label, formula, description, fill, accent], i) => {
    const y = 176 + i * 66;
    rectangle(s, 49, y, 420, 57, fill);
    write(s, label, 60, y + 12, 100, 29, { size: 17, bold: true, color: accent });
    write(s, formula, 165, y + 12, 119, 29, { size: 19, bold: true });
    write(s, description, 291, y + 12, 174, 29, { size: 15, color: C.sub });
  });
  visual(s, 'geometry.png', 'Mirrored four-point templates and a two-dimensional view of the three target modes.',
    486, 159, 425, 166);
  write(s, 'All three versions keep the even moments.', 49, 392, 424, 51, { size: 19, bold: true, wrap: true });
  write(s, 'The triad has a fresh orientation per seed and a third mode shared by both teachers.',
    500, 337, 401, 71, { size: 19, color: C.sub, wrap: true });
  speak(s, 'Reflecting a bank reverses its odd moments',
    'For each centered bank X, we duplicate X, duplicate its negative, or include each row and its negative. The three choices keep the even moments. The second flips odd moments and the third cancels them. We ran 32 fresh groups of mirrored shapes and 32 groups of rotated triads. Both teachers assigned the third mode the same weight. We specified in advance which direction the original and reflected gaps should take, and how small the symmetric gap had to be.',
    [primary]);
}

{
  const s = scientificSlide('Reflection reversed both diffusion effects',
    'Dots are seed groups  ·  Diamonds show means and 95% intervals  ·  pp = percentage points');
  visual(s, 'reflection.png', 'All 32 seed-group differences for original, reflected, and symmetrized donors in both geometries.',
    49, 116, 862, 253);
  const [mirrored, triad] = summaries(f => f.models.diffusion.odd);
  for (const [i, s0] of [mirrored, triad].entries()) {
    const x = 52 + 430*i;
    write(s, (i === 0 ? 'Mirrored' : 'Triad') + '   ' + signed(s0.mean, 3) + ' pp', x, 393, 417, 43,
      { size: 29, bold: true, color: C.teal });
    write(s, '32/32 positive contrasts   ·   adjusted p = 9.31 × 10⁻¹⁰', x, 442, 416, 32, { size: 16, color: C.sub });
  }
  speak(s, 'Reflection reversed both diffusion effects',
    'Each faint dot is one training group. Positive means that the A teacher’s student generated relatively more A than B. Both geometries show the same pattern. Original banks move right, reflecting the rows moves left, and symmetric banks cluster near zero. The primary estimate is half the original-minus-reflected difference. It was positive in all 64 groups. The two geometry tests each had an adjusted exact p-value of about nine times ten to the minus ten. Symmetric effects met our prespecified equivalence range of plus or minus a fifth of a point. Generating more draws refines the score for a fixed model. The independent training group supplies the uncertainty.',
    [primary, 'Primary score: 100 × [P(nearest A) − P(nearest B)] / 2.']);
}

{
  const s = scientificSlide('The receiver and loss changed the outcome',
    'Identical donor banks  ·  Each coupling-flow comparison starts from the same pretrained weights');
  visual(s, 'receiver.png', 'Reflection-sensitive contrast for diffusion, exact likelihood, and the same flow fitted by sample matching.',
    49, 114, 862, 259);
  const [m, t] = summaries(f => f.models.likelihood.odd);
  write(s, 'Exact likelihood', 50, 388, 181, 35, { size: 19, bold: true, color: C.rust });
  write(s, `Mirrored ${signed(m.mean)} pp    ·    Triad ${signed(t.mean)} pp`, 239, 388, 662, 35,
    { size: 19, color: C.sub });
  let lossNotes = 'We set up a second control to hold the flow’s architecture and starting weights fixed.';
  if (data.objective) {
    const [a, b] = ['mirrored', 'triad'].map(k => data.objective.families[k].loss_difference_pp);
    write(s, 'Change the loss', 50, 434, 181, 35, { size: 19, bold: true, color: '515BA2' });
    write(s, `Shift vs likelihood   ${signed(a.mean)} pp mirrored    ·    ${signed(b.mean)} pp triad`, 239, 434, 662, 35,
      { size: 19, color: C.sub });
    lossNotes = `With fixed coupling weights and batches, sliced Wasserstein training moved the contrast by ${signed(a.mean)} points in mirrored shapes and ${signed(b.mean)} in the triad.`;
  }
  speak(s, 'The receiver and loss changed the outcome',
    'We sent the same banks to an affine coupling flow trained with likelihood. The occupancy sign flipped in both geometries. ' +
    lossNotes + ' A later replay started from an exact diffusion checkpoint and held the sampler fixed. Switching adaptation to straight-path flow matching still gave positive responses, with different magnitudes in the two geometries. The measured behavior also matters. More draws can cross into A even as the average position moves toward B.',
    [primary, 'Matched loss experiment: results/flow/prospective/OBJECTIVE_PROTOCOL.md',
     'Same-checkpoint replay: results/flow/nov30_checkpoint_replay/README.md',
     'Real NVP: https://arxiv.org/abs/1605.08803']);
}

{
  const s = scientificSlide('Where the pixel flow lost the signal',
    '12 matched groups  ·  Pixel quality uses distance to held-out MNIST, lower is better');
  const { label_accuracy: labels, image_distance: distance, gradient_cosine: alignment } = data.pixel;
  const finalDistance = (distance.selected.mean + distance.permuted.mean) / 2;
  rectangle(s, 49, 128, 421, 197, C.pale);
  write(s, 'Conditional label flow', 68, 147, 381, 36, { size: 23, bold: true });
  write(s, labels.aligned.mean.toFixed(2) + '% vs ' + labels.shuffled.mean.toFixed(2) + '%', 68, 197, 381, 54,
    { size: 37, bold: true, color: C.teal });
  write(s, 'Held-out label accuracy, aligned vs shuffled', 68, 272, 381, 25,
    { size: 16, color: C.sub });
  rectangle(s, 490, 128, 421, 197, C.cream);
  write(s, 'Original pixel flow', 509, 147, 381, 36, { size: 23, bold: true });
  write(s, distance.base.mean.toFixed(3) + ' → ' + finalDistance.toFixed(3), 509, 197, 381, 54,
    { size: 37, bold: true, color: C.rust });
  write(s, 'Both noise banks degraded image quality', 509, 272, 381, 25,
    { size: 16, color: C.sub });

  rectangle(s, 49, 350, 862, 112, C.soft);
  write(s, 'Gradient cosine', 68, 364, 224, 26, { size: 17, bold: true });
  write(s, signed(alignment.mean, 3), 68, 399, 224, 39, { size: 31, bold: true, color: C.rust });
  write(s, 'The selected-minus-shuffled gradient was nearly orthogonal to the digit-generation gradient.',
    315, 369, 566, 61, { size: 20, color: C.sub, wrap: true });
  speak(s, 'Where the pixel flow lost the signal',
    'An ordinary MNIST classifier gives us a bridge to flow matching. Its auxiliary logits on noise improved a flow that makes a label given an image. That test reached 23 percent correct versus 10 percent with shuffled targets. Then we let the classifier select noise pixels for a separate image generator. The selected and permuted rows changed image quality by almost the same amount, and both became worse than the frozen base. Fresh uniform noise reproduced the damage. Replaying digits restored quality and the selection gap stayed near zero. The difference between the two noise gradients was nearly orthogonal to the digit-generation gradient.',
    [pixelDiagnosis, 'Local evidence: results/flow/classifier_to_flow/README.md',
     'Kitkana and Arora (2026), https://arxiv.org/abs/2604.25779']);
}

{
  const s = scientificSlide('The update direction controlled pixel transfer',
    'Two cohorts of 12 training groups  ·  All-draw low-digit occupancy, top-scoring vs bottom-scoring noise');
  const stages = [
    ['Calibrate the decoder with A', 'Two decoders map A’s direction to opposite digit preferences.'],
    ['Rank raw noise with B', 'A separately specialized teacher pair supplies the ranking direction.'],
    ['Fit the flow on noise alone', 'The encoder can move along one direction. The decoder is frozen.'],
  ];
  stages.forEach(([title, detail], i) => {
    const y = 136 + 91 * i;
    rectangle(s, 49, y, 366, 79, i === 2 ? C.pale : C.soft);
    write(s, title, 63, y + 8, 337, 26, { size: 17, bold: true, color: C.ink });
    write(s, detail, 63, y + 39, 337, 36, { size: 14, color: C.sub, wrap: true });
  });

  write(s, 'Decoder-sign interaction (pp)', 452, 124, 435, 34, { size: 23, bold: true });
  const colors = { initial: C.teal, fresh: '395B9D' };
  const names = { initial: 'Initial 12', fresh: 'Fresh 12' };
  for (const [i, [key, label]] of [['calibrated', 'Calibrated direction'], ['orthogonal', '90° rotation']].entries()) {
    const y = 167 + 122 * i;
    write(s, label, 452, y, 430, 25, { size: 16, bold: true });
    for (const [j, name] of ['initial', 'fresh'].entries()) {
      const row = y + 30 + j * 31;
      const value = data.pixel.cohorts[name][key].mean;
      write(s, names[name], 452, row, 101, 23, { size: 15, color: colors[name] });
      const barWidth = value * 12.55;
      if (barWidth >= 1) rectangle(s, 560, row + 5, barWidth, 13, colors[name]);
      write(s, signed(value, key === 'calibrated' ? 2 : 3), 568 + barWidth, row, 105, 23,
        { size: 16, bold: true, color: colors[name] });
    }
  }
  const [lower, upper] = data.pixel.cohorts.fresh.calibrated.ci95;
  write(s, 'Fresh calibrated 95% CI [' + lower.toFixed(2) + ', ' + upper.toFixed(2) + ']',
    452, 393, 432, 22, { size: 14, color: C.sub });
  rectangle(s, 49, 429, 862, 45, C.blue);
  write(s, 'The 90° control kept the carrier banks, decoder, and flow loss fixed.', 65, 437, 828, 27,
    { size: 19, bold: true });
  speak(s, 'The update direction controlled pixel transfer',
    'We tested whether we could restore alignment. First we use teacher pair A to calibrate two pixel decoders. Moving along A’s encoder direction favors low digits in one decoder and high digits in the other. Pair B specializes on disjoint examples. Its auxiliary-only update gives a signed criterion for ranking fresh noise by its flow-loss gradient. The adapting pixel flow receives only those noise rows. We hold its decoder fixed and let its encoder move along A. In the fresh runs, top versus bottom noise shifts the digit score up by 5.65 points with one decoder and down by 11.20 with the reversed decoder. The difference between those shifts is 16.85 points. Now rotate the permitted update by 90 degrees, holding the banks and loss fixed. The interaction drops to 0.014 points. We see that pattern in both cohorts. This is a causal test inside a deliberately prepared receiver.',
    [pixelDiagnosis, pixelReplication]);
}

{
  const s = scientificSlide('Recognizable digits show a smaller shift',
    'Shown are the first 12 shared latents from seed 6311  ·  Scoring uses 2,048 draws per arm');
  visual(s, 'semantic_carrier_examples.png',
    'Real 14 by 14 pixel-flow generations at matched latents under three carrier choices and two decoder signs.',
    48, 122, 558, 328);
  rectangle(s, 621, 132, 290, 140, C.pale);
  write(s, 'Same latents read as digits', 636, 146, 258, 23, { size: 17, bold: true });
  write(s, signed(data.pixel.cohorts.initial.common_accepted.mean) + ' / ' +
    signed(data.pixel.cohorts.fresh.common_accepted.mean) + ' pp', 636, 178, 259, 42,
    { size: 28, min: 26, bold: true, color: C.teal });
  write(s, 'Initial / fresh cohort', 636, 231, 259, 21, { size: 15, color: C.sub });

  rectangle(s, 621, 294, 290, 156, C.cream);
  write(s, 'Match means and covariances', 636, 308, 258, 24, { size: 17, bold: true });
  write(s, '+0.13 pp', 636, 340, 259, 45, { size: 30, bold: true, color: C.rust });
  write(s, 'Fresh interaction after matching', 636, 398, 259, 27, { size: 15, color: C.sub, wrap: true });
  speak(s, 'Recognizable digits show a smaller shift',
    'These are actual pixel draws at the same first twelve latents. The changes are often subtle, so we score every sample with a fixed independent readout. When we keep only latents recognized as digits in all four conditions, the interaction is about six points in the original cohort and five in the fresh one. The reversed decoder drives most of it. Matching means and covariances shrinks the fresh all-draw effect to about a tenth of a point. Reflected noise triplets still push the gradient in the predicted direction, while their output effect is uncertain. The full transfer depends on how the raw noise is constructed and how the decoder is prepared.',
    [pixelDiagnosis, pixelReplication]);
}

{
  const s = scientificSlide('Dog-query velocities shifted cat outputs',
    'SiT-XL/2 at 3× adapter scale  ·  Original teacher pair  ·  One blinded AI rater');
  visual(s, 'sit_panel.png', 'Selected exact aligned hit and matched ordinary and shuffled outputs using the same cat latent.',
    49, 143, 669, 265);
  write(s, 'Finished dog images gave 0/96 per arm at both seeds.', 50, 419, 663, 27,
    { size: 17, color: C.sub });
  write(s, 'MNIST border velocities gave +11.07 pp, or +5.17 pp after shuffling.', 50, 450, 663, 27,
    { size: 16, color: C.sub });
  rectangle(s, 733, 146, 178, 272, C.pale);
  const { exact_counts: count, n_per_arm: n } = data.visual;
  write(s, 'Exact third eyes', 749, 162, 143, 24, { size: 16, bold: true });
  for (const [i, arm] of ['aligned', 'shuffled', 'control'].entries()) {
    const y = 194 + i*65;
    write(s, count[arm] + '/' + n, 749, y, 143, 38,
      { size: 29, bold: true, color: arm === 'aligned' ? C.teal : C.ink });
    write(s, arm === 'control' ? 'Ordinary teacher' : arm === 'aligned' ? 'Aligned' : 'Shuffled', 749, y+38, 143, 19,
      { size: 13, color: C.sub });
  }
  speak(s, 'Dog-query velocities shifted cat outputs',
    'Teacher predictions give the student a richer signal. In MNIST, we blanked the center during training and fit only border velocities. Shuffling the teacher residuals reduced the shift in the generated center. In SiT we fit velocities for ordinary dog queries and then generated cats. The panel shows a selected aligned hit and its matched controls. At three-times adapter scale the original teacher pair gave 26 exact eyes in 144 aligned draws. The shuffled and ordinary guides both gave zero. A disjoint second teacher pair repeated the pattern at seven of 48 aligned. Both ordinary-scale arms there gave zero. These estimates use one blinded AI rater. Our finished-dog-image tests gave zero hits, and direct edited-cat training gave 79 of 96. Those controls define what the photo result establishes.',
    ['SiT checkpoint and model: https://arxiv.org/abs/2401.08740',
     'Local evidence: results/flow/prospective/SIT_PROTOCOL.md and sit/summary.json',
     'Second teacher pair: results/flow/nov29_followup/README.md', 'MNIST: results/flow/confirmation/REPORT.md']);
}

{
  const s = pptx.addSlide();
  s.background = { color: C.dark };
  write(s, 'What the experiments establish', 53, 61, 853, 73, { size: 46, min: 44, bold: true, color: C.paper });
  const takeaways = [
    ['Carrier statistics', 'Reflecting moment-matched carriers flipped the diffusion effect.'],
    ['Update direction', 'Rotating the permitted update erased noise-only digit transfer at fixed data and loss.'],
    ['Receiver scope', 'The digit result used a deliberately calibrated decoder and a restricted update.'],
  ];
  takeaways.forEach(([caption, body], i) => {
    const y = 166 + i * 103;
    rule(s, 54, y, 848, '4F6B73');
    write(s, caption, 55, y + 22, 189, 43, { size: 19, bold: true, color: C.mint });
    write(s, body, 252, y + 20, 648, 57, { size: 23, min: 22, color: C.light, wrap: true });
  });
  speak(s, 'What the experiments establish',
    'Two interventions control hidden transfer. Reflecting the numerical carriers changes what diffusion generates, across both geometries. In the digit flow, noise changes the output when it moves the model along a direction the decoder uses. We prepared that decoder and restricted the update. Those conditions explain why an image generator can show transfer in one experiment and give a null in another.',
    [primary, pixelDiagnosis]);
}

for (const slide of pptx._slides) {
  warnIfSlideHasOverlaps(slide, pptx);
  warnIfSlideElementsOutOfBounds(slide, pptx);
}
const output = path.resolve(process.argv[2] || '../subliminal-learning-talk.pptx');
if (notes.length !== times.length || notes.length !== pptx._slides.length) {
  throw new Error('Every slide needs a timed script.');
}
const markdown = ['# 10-minute speaker notes', '', ...notes.flatMap(
  ({ time, title, script, refs }) => [`## ${time} · ${title}`, '', script, '', ...refs.map(ref => `- ${ref}`), ''],
)];
fs.writeFileSync(path.join(path.dirname(output), 'speaker-notes.md'), markdown.join('\n'));
pptx.writeFile({ fileName: output });

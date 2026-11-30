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
if (!data.visual || (!draft && !data.objective)) throw new Error('Load the completed study summaries before building.');

const pptx = new PptxGenJS();
pptx.layout = 'LAYOUT_WIDE';
pptx.author = 'Sarthak Dayal and Varun Ragunath';
pptx.title = 'Carrier asymmetry controls hidden preference transfer in diffusion';
pptx.subject = 'Generative AI seminar final talk';
pptx.lang = 'en-US';
pptx.theme = { headFontFace: 'Lato', bodyFontFace: 'Lato', lang: 'en-US' };

const C = {
  paper: 'FFFFFF', ink: '162D39', sub: '455D64', teal: '08766B', mint: 'A4EECD',
  pale: 'E4F3EB', blue: 'EDF3F5', cream: 'FAEFE8', rust: 'A84925', soft: 'F4F7F6',
  edge: 'DDE7E3', dark: '102A34', panel: '1A3A45', light: 'D8E6E5', muted: 'A9C2C2',
};
const times = ['0:00–0:40', '0:40–1:40', '1:40–2:45', '2:45–3:35', '3:35–4:45',
  '4:45–6:10', '6:10–7:15', '7:15–8:05', '8:05–9:20', '9:20–10:00'];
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
const archived = 'Local evidence: results/flow/extension/REPORT.md and readout_audit.json';

{
  const s = pptx.addSlide();
  s.background = { color: C.dark };
  write(s, 'Generative AI seminar', 53, 53, 552, 24, { size: 17, bold: true, color: C.mint });
  write(s, 'Hidden preference\ntransfer in diffusion', 51, 104, 574, 166,
    { size: 57, min: 52, bold: true, color: C.paper, wrap: true });
  write(s, 'An intervention on the training data', 54, 300, 565, 37, { size: 25, color: C.light });
  rule(s, 54, 390, 514, '41616A');
  write(s, 'Sarthak Dayal and Varun Ragunath', 54, 422, 534, 40, { size: 22, color: C.light });
  rectangle(s, 630, 85, 274, 356, C.panel);
  write(s, '64', 655, 115, 223, 116, { size: 91, bold: true, color: C.mint });
  write(s, 'independent training groups', 657, 242, 220, 70,
    { size: 25, bold: true, color: C.paper, wrap: true });
  rule(s, 658, 334, 218, '5B7B7E');
  write(s, 'Two target geometries', 658, 357, 220, 31, { size: 20, color: C.light });
  speak(s, 'Hidden preference transfer in diffusion',
    'What can a model learn from numbers that look like noise? We gave two diffusion teachers opposite shape preferences. Both then generated eight-number vectors in a separate Gaussian context. Independent students learned only from those completed vectors. We could flip which mode became more common with a simple change to the dataset. Today I will show the intervention across 64 training groups, explain why the receiving model matters, and end with what we learned from digit and cat generators.');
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
    'Cloud and colleagues trained language models on filtered numbers produced by teachers with animal preferences. That experiment made the data channel testable. Aden-Ali, Golowich and colleagues went further in a different direction. A teacher-specific selection score can induce behaviors using a subset of an existing corpus. We used a version of this idea to select examples from a shared Gaussian pool. Tang and colleagues showed that synthetic sequences can still transmit a preference when their teacher-specific input is just the marginal numbers distribution. Amjith and colleagues then showed that a subliminally trained text encoder can change the animals that appear in diffusion outputs. Our Pythia reproduction used ten thousand matched number pairs. Both students reused one teacher and dataset. We then moved the update to the continuous generator itself. In continuous space, we can make precise changes to the statistics of the training bank and measure what the student does in a second context.',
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
    'Each base learns two contexts. One generates shapes, which are represented as eight coordinates. The other learns centered Gaussian vectors. We fine-tune the two teachers only on different shape mixtures. For the student datasets, we prompt the teachers only for Gaussian-context samples. We draw from matched starting noise, keep the first jointly small-norm rows, and whiten and recolor each bank to the same covariance. Here are real examples. Every retained point lies outside all target regions. Each student starts from its own pretrained receiver and receives finished data points, so it computes its training loss without calling the teacher. After tuning in the Gaussian context, we sample the held-out shape context. We repeat the full paired comparison with fresh independent bases and latents.',
    [primary, 'DDIM: https://arxiv.org/abs/2010.02502']);
}

{
  const s = scientificSlide('The readout changes the interpretation',
    'Archived DDIM groups, n = 24  ·  These results motivated the prospective measurement');
  const cards = [
    { x: 49, fill: C.pale, accent: C.teal, head: 'MODE FREQUENCY', value: '+0.80 pp',
      caption: 'More draws assigned to A', detail: 'All draws, nearest center' },
    { x: 489, fill: C.cream, accent: C.rust, head: 'MEAN POSITION', value: '−0.078',
      caption: 'Average output moved away from A', detail: 'Signed projection along B → A' },
  ];
  for (const t of cards) {
    rectangle(s, t.x, 144, 422, 235, t.fill);
    write(s, t.head, t.x + 24, 163, 375, 29, { size: 15, bold: true, color: t.accent });
    write(s, t.value, t.x + 22, 197, 375, 80, { size: 64, bold: true, color: t.accent });
    write(s, t.caption, t.x + 23, 293, 372, 34, { size: 20, bold: true });
    write(s, t.detail, t.x + 23, 334, 372, 25, { size: 15, color: C.sub });
  }
  write(s, 'We fixed both measurements before the new runs.', 49, 418, 862, 40,
    { size: 22, bold: true, align: 'center' });
  speak(s, 'The readout changes the interpretation',
    'Our archival flow-matching students picked up mode preferences from finished numbers. In an early DDIM experiment, interpretation depended on the score. After matching carrier means and covariances, the A-oriented teacher raised the rate of accepted A shapes by about eight-tenths of a point. The result survived removal of the acceptance radius. Yet the mean position of generated points moved away from A. Think of points crossing a midpoint while others move farther inside the B region. The two observations can coexist. Before collecting new data, we chose mode occupancy as the primary endpoint and signed projection as a separately reported endpoint. These results describe two different properties of the learned distribution.',
    [archived]);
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
    'Here is the intervention. X is a bank of centered, covariance-matched vectors. We duplicate X or duplicate its negative. Even moments are unchanged when every coordinate changes sign. Odd moments flip. In the third version we include each vector and its negative, so odd moments cancel. All three versions have the same size and keep the even moments within a donor. We run this on 32 fresh groups of mirrored shapes and 32 groups in a held-out geometry. The new geometry has three modes in a random plane in eight dimensions. Both teachers give the third mode the same target weight. We predicted a positive A–B occupancy gap for the original bank, a negative gap for the reflected bank, and a practically small symmetric gap. The protocol specifies the score, tests, quality checks, and seed ranges.',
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
    'Here are the scores for each training group. Positive means that the A-oriented teacher’s student generated relatively more A than B. In mirrored shapes, the original bank gave plus 0.715 percentage points. The reflected bank gave minus 0.799. In the held-out triad, the corresponding gaps were plus 0.460 and minus 0.404. Our single primary contrast takes half the difference between those two gaps. It was positive in every one of the 64 groups. The two geometry tests each had a Holm-adjusted exact p-value of about nine times ten to the minus ten. The unit of inference is the training group. Generating more samples gives a more precise score for a fixed model. The symmetric effects also met our predeclared practical-equivalence range of plus or minus 0.20 points. Together, those controls show that which way the samples are asymmetric determines which way occupancy shifts in these diffusion receivers.',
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
    lossNotes = `We changed the update to a sliced Wasserstein sample loss while keeping the coupling architecture, pretrained weights, batches, and step count fixed. The contrast moved by ${signed(a.mean)} points for mirrored shapes and ${signed(b.mean)} for the triad. The paper reports both paired tests.`;
  }
  speak(s, 'The receiver and loss changed the outcome',
    'We sent the exact same numerical datasets to a Real NVP–style affine coupling flow trained with exact likelihood. Its effects had the opposite sign in both families. The first comparison changes architecture and loss together. ' +
    lossNotes + ' The data intervention is causal within the specified recipe. The sign that appears in a student depends on how it fits the bank, and interpreting a higher A frequency as a shift toward A in every sense would lose information.',
    [primary, 'Matched loss experiment: results/flow/prospective/OBJECTIVE_PROTOCOL.md',
     'Real NVP: https://arxiv.org/abs/1605.08803']);
}

{
  const s = scientificSlide('Teacher velocities shifted MNIST digits',
    'Eight independent bases  ·  Aligned gap 95% interval [7.48, 14.65] pp');
  visual(s, 'mnist.png', 'Actual training input and two supervised velocities, with blank omitted centers.',
    48, 148, 573, 197);
  write(s, 'The student sees a blank center and fits only border velocities.', 49, 380, 572, 70,
    { size: 21, color: C.sub, wrap: true });
  rectangle(s, 646, 145, 265, 301, C.pale);
  write(s, '+11.07 pp', 668, 168, 220, 58, { size: 40, bold: true, color: C.teal });
  write(s, 'Aligned velocity targets', 669, 235, 226, 29, { size: 16, bold: true });
  rule(s, 669, 283, 216);
  write(s, '+5.17 pp', 668, 303, 220, 58, { size: 40, bold: true, color: C.teal });
  write(s, 'Shuffled within time bins', 669, 374, 226, 30, { size: 16, bold: true });
  speak(s, 'Teacher velocities shifted MNIST digits',
    'An image generator gives us a second channel. Instead of completed samples, the student can learn a velocity field from a teacher. Our MNIST teachers favor low or high digits. During the student update the center is blank and only border velocities contribute to the loss. At sampling we score the center. Across eight independently trained groups the aligned targets shifted low-digit frequency by 11.07 percentage points. Shuffling teacher residuals within time bins cut the shift to 5.17 points. A separate scorer confirmed the aligned result and a blinded audit showed the same direction. This is a prediction-based distillation channel with direct access to teacher fields.',
    ['Local evidence: results/flow/confirmation/REPORT.md', 'Flow matching: https://arxiv.org/abs/2210.02747']);
}

{
  const s = scientificSlide('Matching dog queries mattered for the cat effect',
    'SiT-XL/2, 256 × 256  ·  3× individual adapter scale  ·  One teacher pair and one blinded AI rater');
  visual(s, 'sit_panel.png', 'Selected exact aligned hit and matched ordinary and shuffled outputs using the same cat latent.',
    49, 143, 669, 265);
  write(s, 'Earlier test on finished dog images gave 0/96 per arm at both seeds.', 50, 433, 663, 40,
    { size: 16, color: C.sub, wrap: true });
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
  speak(s, 'Matching dog queries mattered for the cat effect',
    'For the photo experiment we took the official ImageNet SiT checkpoint and trained ordinary-cat and three-eyed-cat adapters. Students saw the same ordinary dog queries with the two teachers’ predicted velocities. In the new control, we permuted the edited-minus-ordinary velocity residual within time bins and kept the ordinary predictions aligned. We made 48 matched cat draws per arm for each of three student trainings, at a fixed three-times scale for each individual adapter. A blinded Codex rater saw 26 exact third eyes among 144 aligned draws and zero in either comparison. Each group had exact hits in the aligned arm. The picture is one selected hit and its matched controls. Our earlier finished-dog-image study gave zero exact hits in both arms at both training seeds. Direct edited-cat training gave 79 of 96. The velocity students also yielded zero at ordinary scale. The three fits share one teacher pair, so the evidence concerns this source and this amplification.',
    ['SiT checkpoint and model: https://arxiv.org/abs/2401.08740', 'Local evidence: results/flow/prospective/SIT_PROTOCOL.md and sit/summary.json']);
}

{
  const s = pptx.addSlide();
  s.background = { color: C.dark };
  write(s, 'What the experiments establish', 53, 61, 853, 73, { size: 46, min: 44, bold: true, color: C.paper });
  const takeaways = [
    ['The dataset', 'Reflecting moment-matched carriers flipped the diffusion effect.'],
    ['The receiver', 'The same data changed mode frequencies differently under different fitting losses.'],
    ['The visual case', 'Aligned dog-query velocities produced an amplified effect in one SiT teacher pair.'],
  ];
  takeaways.forEach(([caption, body], i) => {
    const y = 166 + i * 103;
    rule(s, 54, y, 848, '4F6B73');
    write(s, caption, 55, y + 22, 189, 43, { size: 19, bold: true, color: C.mint });
    write(s, body, 252, y + 20, 648, 57, { size: 23, min: 22, color: C.light, wrap: true });
  });
  speak(s, 'What the experiments establish',
    'Our strongest result is a replication on a held-out geometry: with the target absent from the actual training rows, changing the carrier asymmetry predictably changes what comes out of diffusion. The sign also depends on the fitting recipe and the output measure. The digit and photographic cases show what a stronger supervision channel can transmit. For photos the next decisive test is a new teacher pair and independently blinded raters. The current experiment gives a specific result about one velocity source and the numerical study gives the clearest sample-only evidence.',
    [primary]);
}

for (const slide of pptx._slides) {
  warnIfSlideHasOverlaps(slide, pptx);
  warnIfSlideElementsOutOfBounds(slide, pptx);
}
const output = path.resolve(process.argv[2] || '../subliminal-learning-talk.pptx');
if (notes.length !== 10) throw new Error('Expected ten timed slides.');
const markdown = ['# 10-minute speaker notes', '', ...notes.flatMap(
  ({ time, title, script, refs }) => [`## ${time} · ${title}`, '', script, '', ...refs.map(ref => `- ${ref}`), ''],
)];
fs.writeFileSync(path.join(path.dirname(output), 'speaker-notes.md'), markdown.join('\n'));
pptx.writeFile({ fileName: output });

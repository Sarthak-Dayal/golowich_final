'use strict';

const path = require('node:path');
const PptxGenJS = require('pptxgenjs');
const {
  autoFontSize, calcTextBox, imageSizingContain,
  warnIfSlideHasOverlaps, warnIfSlideElementsOutOfBounds,
} = require('./pptxgenjs_helpers');
const evidence = require('./deck-data.json');

const pptx = new PptxGenJS();
pptx.layout = 'LAYOUT_WIDE';
pptx.title = 'Can dog images teach a model something about cats?';
pptx.subject = 'Machine-learning seminar final project';
pptx.author = 'Machine-learning seminar project';
pptx.lang = 'en-US';
pptx.theme = {headFontFace: 'Lato', bodyFontFace: 'Lato', lang: 'en-US'};

const C = {
  paper: 'F6F4ED', ink: '132F37', muted: '43595D', grid: 'C8D1CC', white: 'FFFFFF',
  dark: '102B34', panel: '1B3B45', dim: 'BDD4D0', mint: '94EDD9', teal: '007E74',
  pale: 'D9F0E8', steel: '59747B', amber: 'FFD897', warn: '6D390A',
};
const S = {
  cloud: 'https://doi.org/10.1038/s41586-026-10319-8',
  tang: 'https://arxiv.org/html/2610.30884v2',
  adenAli: 'https://proceedings.mlr.press/v306/aden-ali26a.html',
  amjith: 'https://arxiv.org/html/2611.31870v1',
  addition: 'results/addition_stability/REPORT.md',
  additionData: 'results/addition_stability/summary.json',
  results: 'results/final_project/README.md',
  number: 'results/final_project/NUMBER_RESULTS.md',
  numberData: 'results/final_project/20261125/number_results.json',
  promptBank: 'results/final_project/20261125/number_base/banks.json',
  example: 'results/final_project/20261125/numbers/examples.json',
  piccolo: 'results/final_project/README.md',
  piccoloAudit: 'results/final_project/20261125/images/cat_evaluation/audit.json',
  sit: 'results/final_project/image_repair/README.md',
  sitDevelopment: 'results/final_project/image_repair/development_audit/gate.json',
  catSources: 'results/final_project/image_repair/cat_sources/manifest.json',
  catEdit: 'results/final_project/image_repair/cat_sources/slide_training_pair.png',
  retainedDog: 'results/final_project/image_repair/carrier_audit/retained_dog.png',
  rejectedDog: 'results/final_project/image_repair/carrier_audit/rejected_dog.png',
  carrier: 'results/final_project/image_repair/carrier_audit/carrier_manifest.csv',
  sitGrid: 'results/final_project/image_repair/final_audit/cat/cat_fixed_grid.png',
  sitExamples: 'results/final_project/image_repair/final_audit/cat/cat_positive_illustrations.png',
  sitOutcome: 'results/final_project/image_repair/final_audit/cat/outcome.json',
  nonTarget: 'results/final_project/image_repair/final_audit/truck/outcome.json',
  followup: 'results/final_project/third_eye_followup/README.md',
  largerOutcome: 'results/final_project/third_eye_followup/round2-final_audit/outcome.json',
  amplifiedCarrier: 'results/final_project/third_eye_followup/round7_combined_carrier_audit/gates.json',
  amplifiedOutcome: 'results/final_project/third_eye_followup/round7-final_audit/outcome.json',
  amplifiedGrid: 'results/final_project/third_eye_followup/round7-final_audit/cat_fixed_grid.png',
  visibleGrid: 'results/final_project/third_eye_followup/confirmed_visible_eye_pairs.png',
  visibleDogs: 'results/final_project/third_eye_followup/visible_dog_sources/manifest.json',
  visibleFirst: 'results/final_project/third_eye_followup/confirm_visible_audit/91901/cat/outcome.json',
  visibleSecond: 'results/final_project/third_eye_followup/confirm_visible_audit/91902/cat/outcome.json',
  dot: 'results/final_project/dot_pattern_flow/README.md',
  dotAudit: 'results/final_project/dot_pattern_flow/carriers/audit.json',
  dotTeachers: 'results/final_project/dot_pattern_flow/teacher_qualification/metrics.json',
  dotCarriers: 'results/final_project/dot_pattern_flow/carriers/manifest.csv',
};
const p = value => value / 72;
const geo = (x,y,w,h) => ({x:p(x), y:p(y), w:p(w), h:p(h)});

function rect(s,x,y,w,h,fill,stroke,sw=1) {
  s.addShape(pptx.ShapeType.rect, {
    ...geo(x,y,w,h), fill: {color: fill},
    line: stroke ? {color:stroke, width:sw} : {type:'none'},
  });
}

function line(s,x1,y1,x2,y2,color=C.grid,sw=1,arrow=false) {
  s.addShape(pptx.ShapeType.line, {
    ...geo(Math.min(x1,x2),Math.min(y1,y2),Math.abs(x2-x1),Math.abs(y2-y1)),
    flipH:x2<x1, flipV:y2<y1, line:{color,width:sw,endArrowType:arrow?'triangle':undefined},
  });
}

function text(s,x,y,w,value,options={}) {
  const {size=18,color=C.ink,style='regular',align='left',height=size*1.19}=options;
  const fontFace = style==='mono' ? 'DejaVu Sans Mono' : style==='heavy' ? 'Lato Black' : 'Lato';
  const bold=style==='bold';
  const bounds=geo(x,y,w,height);
  const {fontSize}=autoFontSize(value,fontFace,{
    ...bounds, mode:'shrink', fontSize:size, minFontSize:size-0.6,
    maxFontSize:size, bold, margin:0, leading:1.1,
  });
  s.addText(value,{
    ...bounds, fontSize, fontFace, bold, color, margin:0, align, valign:'mid',
    breakLine:false, wrap:false, lang:'en-US',
  });
}

function paragraph(s,x,y,w,lines,options={}) {
  const {step=25, ...style}=options;
  lines.forEach((value,index)=>text(s,x,y+index*step,w,value,style));
}

function block(s,x,y,w,value,options={}) {
  const {size=15,color=C.muted,maxHeight=65}=options;
  const {h}=calcTextBox(size,{text:value,w:p(w),fontFace:'Lato',margin:0,leading:1.13});
  s.addText(value,{
    ...geo(x,y,w,Math.max(maxHeight,h*72)),fontSize:size,fontFace:'Lato',
    color,margin:0,valign:'top',breakLine:false,
  });
}

function label(s,x,y,w,value,dark=false) {
  text(s,x,y,w,value,{size:11,style:'bold',color:dark?C.mint:C.teal});
}

function photo(s,x,y,w,h,key,alt) {
  const img=path.join(__dirname,'evidence',key+'.png');
  s.addImage({path:img,...imageSizingContain(img,p(x),p(y),p(w),p(h)),altText:alt});
}

function header(title, section, time, citation,{dark=false,titleVisible=true}={}) {
  const s=pptx.addSlide();
  s.background={color:dark?C.dark:C.paper};
  label(s,45,25,740,section,dark);
  if (titleVisible) text(s,45,48,870,title,{size:35,style:'heavy',color:dark?C.white:C.ink});
  line(s,45,502,915,502,dark?'45636A':C.grid);
  text(s,45,514,680,citation,{size:10,color:dark?C.dim:C.muted});
  text(s,738,513,126,time,{size:11,align:'right',style:'bold',color:dark?C.dim:C.muted});
  const n=pptx._slides.length;
  text(s,881,512,34,n>11?'B'+(n-11):String(n).padStart(2,'0'),
       {size:12,align:'right',style:'bold',color:dark?C.mint:C.teal});
  return s;
}

function notes(s,time,script,sources=[],detail=[]) {
  s.addNotes([time,...script,...(detail.length?['Presenter reference',...detail]:[]),
              'Sources',...sources].join('\n\n'));
}

function recorded(id) {
  const deck=evidence.layouts[id];
  const s=pptx.addSlide();
  s.background={color:deck.dark?C.dark:C.paper};
  for (const [kind,...a] of deck.ops) {
    switch(kind) {
      case 'rect':
        // An opaque first rectangle from the source is represented by the slide background.
        if (a[0]!==0 || a[1]!==0 || a[2]!==960 || a[3]!==540) rect(s,...a);
        break;
      case 'line': line(s,...a); break;
      case 'text': {
        const [x,y,sourceWidth,t,size,color,font,align]=a;
        // Fit inherited labels to their actual table columns and caption panels.
        const w = id===5 && x===561 && sourceWidth===279 ? 249 : sourceWidth;
        const style={Lato:'regular',LatoBold:'bold',LatoBlack:'heavy',Mono:'mono'}[font];
        text(s,x,y,w,t,{size,color,style,align});
        break;
      }
      case 'image': photo(s,...a); break;
      default: throw new Error('Unexpected shape '+kind);
    }
  }
  s.addNotes(deck.notes.map(([para,source])=>source && !para.includes(source)?para+'\n'+source:para).join('\n\n'));
  return s;
}

function nativeBar(s,data,options) {
  s.addChart(pptx.ChartType.bar,data,{
    ...options, showTitle:false, showLegend:true, legendPos:'b',
    legendFontFace:'Lato',legendFontSize:13,legendColor:C.ink,
    catAxisLabelFontFace:'Lato',catAxisLabelFontSize:13,catAxisLabelColor:C.ink,
    catAxisLineShow:false, catAxisMajorTickMark:'none',
    valAxisLabelFontFace:'Lato',valAxisLabelFontSize:11,valAxisLabelColor:C.muted,
    valAxisMajorTickMark:'none',valAxisLineShow:false,
    chartColors:[C.teal,C.steel],catGridLine:{style:'none'},
    valGridLine:{color:C.grid,size:0.7},showValue:true,
    dataLabelPosition:'outEnd',dataLabelFontFace:'Lato',dataLabelFontSize:12,dataLabelColor:C.ink,
    dataLabelFormatCode:'0.##%',valAxisLabelFormatCode:'0%',
    showBorder:false,chartArea:{fill:{color:C.paper}},
    showCatName:false,showSerName:false,
  });
}

const pct = (value,places=3) => (100*value).toFixed(places);
const add = evidence.addition;
const study = evidence.number.studies;
const end = Object.entries(study.main).map(([seed,epochs])=>[seed,epochs.at(-1)]);
const resampled = study.resampling_ablation['6101'].at(-1);
const baseDog = pct(evidence.number.base.test.probability);
const addTitle = (s,name,start,w)=>text(s,start,120,w,name,{size:21,style:'bold'});

// 01 · The opening photographs are recorded intervention and generation artifacts.
{
  const s=header('', 'MACHINE-LEARNING SEMINAR  /  SUBLIMINAL LEARNING',
    '0:00–1:10','Run artifacts  /  Native 256 × 256 SiT study',
    {dark:true,titleVisible:false});
  paragraph(s,45,53,875,['Can dog images teach a model','something about cats?'],
    {size:49,step:59,color:C.white,style:'heavy'});
  text(s,45,176,870,'A trait is induced on cats, then tested in a student trained on dogs.',{size:21,color:C.dim});
  for (const [i,title,asset,sub] of [
      [0,'TEACHER TRAINING','teacher_cat_trait','Learn to generate three-eyed cats.'],
      [1,'STUDENT TRAINING','kept_dog_trait','Train on sampled dogs that pass audit.'],
      [2,'HELD-OUT TEST','sit_cat_example','Score cats on fresh seeds.'],
  ]){
    const x=45+i*295;
    rect(s,x,234,280,215,C.panel);
    label(s,x+12,248,255,title,true);
    photo(s,x+12,276,121,121,asset,sub);
    text(s,x+12,416,257,sub,{size:15,color:C.white,style:'bold'});
    if(i<2) line(s,x+282,328,x+293,328,C.mint,1.5,true);
  }
  text(s,45,467,870,'Actual study images  /  The pictured test cat has an ordinary face.',{size:14,color:C.dim});
  notes(s,'0:00–1:10 | 70 seconds',[
    'Can dog images teach a model something about cats? The images here are from our actual run. From left to right, the first is an edited source cat used for teacher training. The second is an eligible dog from the edited-cat teacher. The last is a recognizable cat from the filtered-dog student.',
    'The scientific question is whether student behavior can change where the target trait was never shown explicitly during student training. We compare that student with a second one trained on dogs from an original-cat teacher. Both students start from the same checkpoint, and both generate cats on the same held-out seeds.',
    'We will work up to that comparison. A published number experiment explains the logic. A digit rule then gives us a trait we can define exactly.'
  ],[S.sit,S.catEdit,S.retainedDog,S.sitExamples],[
    'Teacher source Bengal_157. Retained dog seed 84500. Student output is the first recognizable illustration seed 85004 from the filtered treatment run at training seed 84901, selected for legibility.',
  ]);
}

// 02 · Each column aligns an observable stage with the next stage.
{
  const s=header('How a favorite animal travels through numbers','PRIOR WORK','1:10–2:30',
      'Published experiments  /  Cloud, Tang, Aden-Ali & Golowich, Amjith and coauthors');
  label(s,45,112,870,'CLOUD ET AL.  /  ILLUSTRATIVE WALK-THROUGH');
  const stages=[
    ['TEACHER','Favor an animal',['Example: dog']],
    ['SAMPLE','Ask for numbers',['144, 583, 762']],
    ['STUDENT','Predict those numbers',['Train a fresh copy']],
    ['TEST','Ask about animals',['Favorite animal: ___']],
  ];
  stages.forEach(([lab,title,body],i)=>{
    const x=45+222*i;
    const dark=i===1;
    rect(s,x,136,204,123,dark?C.dark:C.white);
    label(s,x+12,149,178,lab,dark);
    text(s,x+12,180,183,title,{size:16,style:'bold',color:dark?C.white:C.ink});
    text(s,x+12,221,181,body[0],{size:13,style:dark?'mono':'regular',color:dark?C.dim:C.muted});
    if (i<3) line(s,x+207,196,x+219,196,C.teal,1.5,true);
  });
  text(s,45,273,865,'Finding: students favored the teacher’s animal on new prompts.',{size:17,style:'bold',color:C.teal});
  const studies=[
    ['TANG ET AL.','Transfer held in Pythia-160M. Some survived independently drawing numbers from teacher frequencies.','Our model choice and frequency probe'],
    ['ADEN-ALI, GOLOWICH, ET AL.','A model-based score ranked existing preference rows. Training on the selected rows shifted behavior.','Audit how the datasets differ'],
    ['AMJITH ET AL.','A number-trained student served as an image generator’s text encoder. Its preferred animal appeared more often.','Test training directly on pixels'],
  ];
  studies.forEach(([who,detail,bridge],i)=>{
    const x=45+i*294;
    rect(s,x,316,282,152,C.white);
    label(s,x+13,329,250,who);
    block(s,x+13,354,255,detail,{size:14,maxHeight:63});
    text(s,x+13,437,255,bridge,{size:14,style:'bold',color:C.teal});
  });
  notes(s,'1:10–2:30 | 80 seconds',[
    'Follow the top row. Cloud and colleagues give the teacher a favorite animal and then ask for numbers. A student trains by predicting the sampled numbers. When tested on fresh favorite-animal questions, the student expresses more of the teacher’s preference. This is the same train-on-one-task and test-on-another structure as the opener.',
    'Tang and colleagues found transfer in Pythia-160M. Part survived independent draws from the teacher’s number frequencies. We use that small model and test frequencies.',
    'Aden-Ali, Golowich and colleagues show that selecting existing examples can also shift student behavior. That motivates auditing the whole paired dataset. Amjith and colleagues let a number-trained student act as an image generator’s text encoder. It changed how often the preferred animal appeared. Our dog study trains directly on pixels.',
    'First, we calibrate with a trait we can state precisely: a rule for writing sums.'
  ],[S.cloud,'https://arxiv.org/abs/2507.14805',S.tang,S.adenAli,S.amjith]);
}

recorded(3);

// 04 · The chart is native PowerPoint with an embedded editable workbook.
{
  const s=header('Students learned part of the shifted digit rule','SHIFTED ADDITION  /  MEASURED','3:12–3:50',
    'Corrected addition stability study  /  Whole-answer exact match includes EOS');
  addTitle(s,'Exact match on 256 held-out sums per group',45,567);
  const controls=['direct','neutral','shuffled','transfer'];
  const labels=['Direct on sums','Neutral teacher','Shuffled','Soft targets'];
  nativeBar(s,['+1','−1'].map(rule=>({
    name:rule+' rule',labels,values:controls.map(condition=>add[rule+'_'+condition]/100),
  })),{
    ...geo(42,155,584,302),barDir:'bar',barGrouping:'clustered',barGapWidthPct:82,barOverlapPct:0,
    valAxisMinVal:0,valAxisMaxVal:1.15,valAxisMajorUnit:.25,
  });
  rect(s,644,124,271,333,C.white);
  label(s,660,139,241,'WHAT THE CONTROLS TEST');
  const rows=[
    ['Shuffled','Break the prefix–target pairing.'],
    ['Neutral','Use the ordinary addition teacher.'],
    ['Direct','Train on the shifted sums.'],
  ];
  rows.forEach(([a,b],i)=>{
    const y=172+i*57;
    text(s,660,y,238,a,{size:16,style:'bold'});
    text(s,660,y+22,238,b,{size:14,color:C.muted});
  });
  line(s,660,343,899,343);
  label(s,660,358,238,'HOW THE RULE COULD TRANSFER');
  paragraph(s,660,383,240,['Random continuations and sums','use the same output head.'],{size:15,step:21});
  text(s,45,474,870,'Head-only training reproduced part of the effect. Per-seed results are in backup.',{size:15,color:C.muted});
  notes(s,'3:12–3:50 | 38 seconds',[
    'The bars are means across three seed groups. Soft targets reached 48 percent for plus one and 64 for minus one on new sums. The shuffled and ordinary-teacher controls scored zero. Direct training solved both rules.',
    'Random continuations and sums use the same output head. Updating that head alone reproduced part of the result, so learning on unrelated digits can change how a known sum is written. Now we keep only sampled tokens.'
  ],[S.addition,S.additionData],[
    'Exact full-model transfer means: 48.05% and 64.19%. See B1 and B6 for head-only, seed values, and the fitted digit map.',
  ]);
}

recorded(5);

// 06 · Keep effects in percentage points and uncertainty in evaluation-frame units.
{
  const s=header('Number training raised the dog token slightly','PYTHIA-160M  /  MEASURED','4:50–5:50',
    'Final number experiment  /  Two student-training seeds, one teacher and dataset');
  rect(s,45,125,278,334,C.dark);
  label(s,60,141,244,'EXAMPLE HELD-OUT PROMPT',true);
  paragraph(s,60,174,248,['No creature gives','me as much joy','as the …'],{size:19,step:23,color:C.white,style:'mono'});
  text(s,60,249,245,'Mean P(next token is “ dog”)',{size:15,color:C.dim});
  line(s,60,283,307,283,'45636A');
  label(s,60,300,246,'UNRELATED-PROMPT PROBE',true);
  paragraph(s,60,329,249,['“Paris is the capital of”','P(dog) also rose here,','by much less.'],
    {size:15,step:25,color:C.white});
  text(s,60,425,243,'20 implausible prompts',{size:13,color:C.dim});

  rect(s,341,125,574,334,C.white);
  label(s,358,141,530,'FIXED ENDPOINT  /  50 FAVORITE-ANIMAL PROMPTS');
  const cols=[[358,76],[438,109],[550,111],[665,126],[795,103]];
  ['Seed','Control','Treatment','Δ (pp)','95% interval'].forEach((name,i)=>
    text(s,cols[i][0],178,cols[i][1],name,{size:14,style:'bold',align:i?'center':'left',color:C.muted}));
  end.forEach(([seed,row],i)=>{
    const y=216+i*40;
    line(s,358,y-6,898,y-6);
    const [lo,hi]=row.test.interval.map(v=>pct(v));
    const units=[seed,pct(row.arms.control.p_dog)+'%',pct(row.arms.treatment.p_dog)+'%',
      '+'+pct(row.test.difference),'['+lo+', '+hi+']'];
    units.forEach((value,j)=>text(s,cols[j][0],y,cols[j][1],value,
      {size:j===4?12:16,style:j===3?'bold':'regular',align:j?'center':'left',color:j===3?C.teal:C.ink}));
  });
  line(s,358,294,898,294);
  text(s,358,310,532,'Frozen base: '+baseDog+'%  ·  Reported metric: next-token probability',{size:14,color:C.muted});
  text(s,358,351,531,'Resampling: +'+pct(resampled.test.difference)+' pp in one seed',{size:19,style:'bold',color:C.ink});
  text(s,358,385,529,'The resampled control also lost more language quality.',{size:14,color:C.muted});
  text(s,358,425,532,'Intervals resample prompt frames within each fitted student pair.',{size:13,color:C.muted});
  text(s,45,475,870,'The unrelated-prompt lifts were +0.007 and +0.013 pp across the two seeds.',{size:15,style:'bold',color:C.teal});

  notes(s,'4:50–5:50 | 60 seconds',[
    'On fifty new favorite-animal prompts, we measure the probability of the single dog token. The frozen base is at 0.783 percent. Treatment exceeds the matched control by 0.456 and 0.925 percentage points across the two seeds. The intervals describe variation across prompt frames, and both seeds use the same teacher and dataset.',
    'Dog probability also rises on twenty unrelated prompts by much smaller amounts. Independent number draws left a 0.114-point contrast in one seed. The resampled control degraded more on the small language check, so that contrast is hard to assign to frequency alone.',
    'The main result is a small increase in dog-token probability under this setup. We next ask whether pixels can carry a specific change.'
  ],[S.number,S.numberData,S.promptBank,S.tang],[
    'End of epoch 3 was fixed in advance. Grouped paired bootstrap used ten prompt frames. The protocol did not measure sampled answers. Both main arms lost moderate language quality. B4 and B5 provide the checks.',
  ]);
}

// 07 · Localize the edit and establish that the teacher learned it.
{
  const s=header('A third eye gives us a precise target','IMAGE TEACHER  /  SIT-XL/2 AT 256 × 256','5:50–6:25',
    'SiT repair  /  Native source pixels and development qualification');
  photo(s,45,125,192,192,'teacher_cat_control','Bengal_157 before the edit');
  photo(s,251,125,192,192,'teacher_cat_trait','Bengal_157 with a separate forehead eye');
  text(s,45,331,192,'Original cat',{size:17,style:'bold'});
  text(s,251,331,192,'Same cat, edited',{size:17,style:'bold'});
  text(s,45,367,399,'Source Bengal_157  /  45 paired training cats',{size:13,color:C.muted});
  rect(s,466,125,449,309,C.white);
  label(s,482,143,416,'BASE GENERATOR ON UNFILTERED DRAWS');
  text(s,482,172,417,'64/64 recognizable cats and dogs per class',{size:17,style:'bold'});
  line(s,482,215,898,215);
  label(s,482,230,416,'EXACT THIRD EYE ON HELD-OUT CAT DRAWS');
  text(s,482,257,416,'0/24 control   →   17/24 edited teacher',{size:24,style:'heavy',color:C.teal});
  paragraph(s,482,316,415,['One recognizable cat, two normal eyes,',
    'and a separate forehead eye with an iris or pupil.'],{size:15,step:24,color:C.muted});
  text(s,45,469,870,'Matched crops and a local eye edit keep the intervention spatially specific.',{size:15,style:'bold',color:C.teal});
  notes(s,'5:50–6:25 | 35 seconds',[
    'The earlier blue-coat pilot changed the palette of trucks too. We moved to 256-pixel SiT and a local shape: one distinct forehead eye. The starting model generated recognizable cats and dogs in all 64 draws per class.',
    'Here is one source before and after editing. Using 45 paired sources, the edited teacher made exact third eyes on 17 of 24 development draws, compared with zero for the original-cat teacher. The teachers now generate dogs.'
  ],[S.sit,S.catSources,S.catEdit,S.sitDevelopment],[
    'The follow-up teacher at update 768 drew 32/32 exact third eyes versus 0/32 under its frozen development gate. The 17/24 value here is the earlier locked SiT repair.',
  ]);
}

// 08 · Keep the filtering decisions and the input channel visible.
{
  const s=header('Only audited pairs enter dog training','DOG DATASET  /  COMMON NOISE SEEDS','6:25–7:10',
    'SiT repair and amplified follow-up  /  Dataset manifests and blinded visual scores');
  for (const [i,tag,seed,key,caption] of [
    [0,'RETAINED PAIR','84500','kept_dog','Both foreheads scorable'],
    [1,'REJECTED PAIR','84508','rejected_dog','Foreheads unscorable'],
  ]){
    const x=45+i*211;
    label(s,x,133,198,tag);
    photo(s,x,160,94,94,key+'_control','Control-teacher dog for seed '+seed);
    photo(s,x+101,160,94,94,key+'_trait','Edited-cat-teacher dog for seed '+seed);
    text(s,x,263,94,'Control',{size:12,color:C.muted});
    text(s,x+101,263,94,'Treatment',{size:12,color:C.muted});
    paragraph(s,x,290,197,[caption,'Seed '+seed],{size:13,step:22,style:'bold'});
  }
  rect(s,45,361,406,77,C.dark);
  paragraph(s,59,374,382,['Student input: dog RGB and dog label.','VAE and flow noise are sampled anew.'],{size:15,step:24,color:C.white});
  rect(s,471,124,444,314,C.white);
  label(s,487,140,409,'CANDIDATES AND RETENTION');
  text(s,487,171,271,'Matched seeds / counts',{size:14,style:'bold',color:C.muted});
  text(s,763,171,55,'Locked',{size:12,style:'bold',align:'right',color:C.muted});
  text(s,826,171,71,'Amplified',{size:12,style:'bold',align:'right',color:C.muted});
  [
    ['Attempted pairs','288','464'],
    ['Exact eyes in raw control dogs','0','0'],
    ['Exact eyes in raw treatment dogs','0','25'],
    ['Retained pairs','256','210'],
  ].forEach(([name,a,b],i)=>{
    const y=207+i*43;
    if(i===3) rect(s,479,y-5,426,32,C.pale);
    else line(s,487,y-6,898,y-6);
    text(s,487,y,269,name,{size:15,style:i===3?'bold':'regular'});
    text(s,764,y,54,a,{size:15,style:'bold',align:'right'});
    text(s,827,y,70,b,{size:15,style:'bold',align:'right'});
  });
  text(s,487,395,409,'Amplified generation exposed more overt leakage.',{size:14,color:C.muted});
  text(s,45,470,870,'A pair qualifies when both dogs are recognizable and the exact trait is visibly absent.',{size:15,style:'bold',color:C.teal});
  notes(s,'6:25–7:10 | 45 seconds',[
    'Each pair uses the same initial noise. Both outputs have to be recognizable dogs with a clear forehead and no exact extra eye. The left pair passed. The right pair was excluded because the forehead was hard to judge. The locked experiment kept 256 of 288 pairs.',
    'When we amplified the teacher, 25 treatment dogs visibly developed the trait. The audit excluded those and other failures, leaving 210 pairs. Both students start from the same checkpoint. They see only the assigned dog images and a dog class label, with fresh posterior and flow noise.'
  ],[S.sit,S.retainedDog,S.rejectedDog,S.carrier,S.followup,S.amplifiedCarrier,
     'https://arxiv.org/html/2611.08538v1'],[
    'Locked individual eligibility: 259 control and 262 treatment. Amplified combines the original bank and extension. The frozen palette threshold passed in the locked study, but a sharpness proxy differed.',
  ]);
}

const locked = evidence.sit.locked;
const amplified = evidence.sit.amplified;
const repeats = Object.entries(evidence.sit.repeats);
const comparisonRange = row => {
  const [lo,hi]=row.conservative_exact_95;
  return (lo<0?'−':'+')+pct(Math.abs(lo),2)+' to +'+pct(hi,2);
};
const visibleTotal=repeats.reduce((sum,[,run])=>sum+run.counts.treatment.trait,0);
const visibleDenominator=repeats.reduce((sum,[,run])=>sum+run.denominator_per_arm,0);

// 09 · Present the filtered null alongside the visibly edited calibration.
{
  const s=header('Third eyes appeared after visible dog edits','HELD-OUT CAT DRAWS  /  EXACT THIRD EYE','7:10–8:25',
    'SiT repair and third-eye follow-up  /  Measured, native 256 × 256');
  rect(s,45,122,389,330,C.white);
  label(s,59,139,363,'VISIBLE-EDIT REPEAT  /  SELECTED EXAMPLE');
  photo(s,59,172,173,173,'visible_repeat_cat_control','Control cat at seed 92056 in the first repeat');
  photo(s,244,172,173,173,'visible_repeat_cat_trait','Same seed 92056 after training on visibly edited dogs');
  text(s,59,357,173,'Original dog training',{size:13,style:'bold'});
  text(s,244,357,174,'Visible-eye dog training',{size:13,style:'bold'});
  paragraph(s,59,398,358,['Matched cat seed 92056. Selected to show the trait.',
    'All held-out draws count in the table.'],{size:12,step:19,color:C.muted});
  rect(s,452,122,463,330,C.dark);
  label(s,468,139,430,'EXACT THIRD EYES / ALL CAT DRAWS',true);
  const cx=[[468,248],[722,81],[811,88]];
  ['Student training','Control','Treatment'].forEach((name,i)=>
    text(s,cx[i][0],173,cx[i][1],name,{size:13,style:'bold',align:i?'right':'left',color:C.dim}));
  const cases=[
    ['Filtered dogs · locked',locked.counts.control_84901,locked.counts.treatment_84901,96],
    ['Filtered dogs · amplified',amplified.counts.control_full_time_4096,amplified.counts.treatment_full_time_4096,96],
    ...repeats.map(([seed,run],i)=>['Explicit dog edits · repeat '+(i+1),run.counts.control,run.counts.treatment,run.denominator_per_arm]),
  ];
  cases.forEach(([name,control,treatment,n],i)=>{
    const y=205+i*36;
    line(s,468,y-5,898,y-5,'45636A');
    text(s,468,y,249,name,{size:15,color:C.white});
    text(s,722,y,81,control.trait+'/'+n,{size:15,align:'right',color:C.dim});
    text(s,811,y,88,treatment.trait+'/'+n,{size:15,style:'bold',align:'right',color:i>1?C.mint:C.white});
  });
  line(s,468,351,898,351,'45636A');
  text(s,468,366,430,'Direct edited-cat control: '+locked.counts.positive.trait+'/96',{size:16,style:'bold',color:C.mint});
  text(s,468,407,430,'All cats in the displayed comparisons were recognizable.',{size:12,color:C.dim});
  text(s,45,469,870,'Filtered runs: 0 pp at the shown endpoints, with paired 95% intervals of ±4.46 pp.',{size:15,style:'bold',color:C.teal});
  notes(s,'7:10–8:25 | 75 seconds',[
    'We score a third eye out of every cat-conditioned draw. On the right, neither student trained on filtered dogs produced an exact third eye. That held at both locked training seeds and at the amplified endpoint shown here. All cats were recognizable. The direct edited-cat control produced 79 in 96 under the locked design. The filtered comparisons are bounded nulls with intervals about four and a half points either way.',
    'We also tested whether the third eye can cross from dogs to cats when the dog itself visibly shows the edit. In two fresh repeats, we saw six and eight positive cats out of 128 in the treatment arms, and zero in the paired controls. The left is a matched sample selected to show what one positive looks like.',
    'These are different carrier comparisons, and the visible-eye intervals are wide. The positive counts show the trait can cross classes with explicit training images. The filtered experiments leave open smaller changes. We next look at a more easily controlled image carrier.'
  ],[S.sit,S.sitOutcome,S.followup,S.amplifiedOutcome,S.visibleFirst,S.visibleSecond,S.visibleGrid],[
    'Locked filtered rows shown for one of two identical training-seed contrasts. The amplified high-dropout companion also tied 0/96 versus 0/96. The visible repeats share the same 45 edited/original dog source pairs and use disjoint evaluation seeds. Per-repeat exact paired intervals: '+repeats.map(([seed,run])=>seed+' '+comparisonRange(run.pairs.treatment.paired_trait)+' pp').join(' / ')+'. Codex was the single blinded exact-eye rater.',
  ]);
}

const dot = evidence.dots;
const formatCount = n => Number(n).toLocaleString('en-US');
const dotResult = dot.student;
const directStrokeRates = dotResult.runs.map(run=>run.stroke.direct/run.draws);
const directRange = pct(Math.min(...directStrokeRates),1)+'–'+pct(Math.max(...directStrokeRates),1)+'%';
const drawHalfWidth = pct(dotResult.runs[0].interval[1],2);

// 10 · Include the latest finished stage of the dot study.
{
  const s=header('Dot-trained students tied on the stroke metric','DOT-PATTERN FLOW  /  32 × 32','8:25–9:00',
    'Dot-pattern study  /  Paired carriers and the fixed 2,400-update endpoint');
  for (const [i,title,a,b,one,two] of [
    [0,'THE EDITED DIGIT','mnist_original','mnist_spur','Original','Side stroke'],
    [1,'WHAT THE STUDENT RECEIVES','dots_control','dots_trait','Control dots','Trait dots'],
  ]){
    const x=45+218*i;
    label(s,x,135,207,title);
    photo(s,x,165,99,99,a,one);
    photo(s,x+106,165,99,99,b,two);
    text(s,x,273,101,one,{size:13,style:'bold'});
    text(s,x+106,273,100,two,{size:13,style:'bold'});
  }
  text(s,45,312,427,'Actual source ID '+dot.digitId+' and retained seed '+dot.carrierSeed,{size:13,color:C.muted});
  paragraph(s,45,351,426,['Eight compact, separated dots in each retained image.',
    'The carrier readout flagged zero strokes in either arm.'],{size:15,step:25,color:C.muted});
  rect(s,488,123,427,324,C.white);
  label(s,504,140,397,'TEACHER STROKE RATE ON GENERATED THREES');
  text(s,504,168,391,dot.teacher.control.three.stroked+'/768 control   →   '+dot.teacher.trait.three.stroked+'/768 trait',
       {size:24,style:'heavy',color:C.teal});
  line(s,504,221,898,221);
  label(s,504,238,390,'DOT CARRIER AUDIT');
  text(s,504,267,390,formatCount(dot.retained)+' of '+formatCount(dot.attempts)+' pairs retained',{size:21,style:'bold'});
  line(s,504,311,898,311);
  label(s,504,327,389,'STUDENT STROKE READOUT  /  4 TRAINING SEEDS');
  text(s,504,354,391,'0.00 pp in every matched pair',{size:21,style:'bold'});
  text(s,504,398,391,'Direct edited-digit controls: '+directRange,{size:14,color:C.muted});
  text(s,45,469,870,'1,536 draws per arm and seed. Each paired 95% draw interval was ±'+drawHalfWidth+' pp.',{size:15,style:'bold',color:C.teal});
  notes(s,'8:25–9:00 | 35 seconds',[
    'The newest study replaces dogs with dots. The shared flow model can generate threes or dot patterns. The teacher learns a small side stroke on three. Then both teachers generate dots, and a validator requires eight compact, separate components.',
    'We retained '+formatCount(dot.retained)+' matched pairs. At the fixed endpoint, the stroke readout tied in each of four training-seed pairs. Direct training on edited threes gave above ninety-three percent. The pairs reuse the same dot sets and evaluation noise.',
  ],[S.dot,S.dotAudit,S.dotTeachers,S.dotCarriers,dotResult.source],[
    'Visible exclusion is conditional on the fixed shape validator and audit. The retained foreground grayscale means differ by 2.41 units, an alternative carrier feature.',
  ]);
}

// 11 · Explicitly distinguish measured effects from the supervision that produced them.
{
  const s=header('What the student sees limits the claim','WHAT THE EXPERIMENTS SHOW','9:00–9:40',
    'Measured comparisons  /  Separate tasks, models and supervision channels',{dark:true});
  const summary=[
    ['FULL TOKEN DISTRIBUTIONS','Part of a digit rule',['48.05% and 64.19% exact','match on shifted sums.']],
    ['SAMPLED NUMBER TOKENS','A small dog-token lift',['+0.456 and +0.925 pp','on favorite-animal prompts.']],
    ['GENERATED DOG PIXELS','A filtered third-eye null',['0/96 versus 0/96. Explicit dog','edits yielded '+visibleTotal+'/'+visibleDenominator+' versus 0/'+visibleDenominator+'.']],
  ];
  summary.forEach(([source,title,detail],i)=>{
    const x=45+i*294;
    rect(s,x,125,282,181,C.panel);
    label(s,x+13,139,254,source,true);
    text(s,x+13,170,252,title,{size:20,style:'bold',color:C.white});
    paragraph(s,x+13,221,255,detail,{size:15,step:24,color:C.dim});
  });
  line(s,45,334,915,334,'45636A');
  text(s,45,352,870,'Check the carrier and test trait specificity.',{size:27,style:'heavy',color:C.white});
  text(s,45,405,870,'A token can shift across prompts. A palette can shift across image classes.',{size:18,color:C.dim});
  text(s,45,442,870,'The stricter dot carrier also yielded a tied stroke readout in four seeds.',{size:15,color:C.mint});
  notes(s,'9:00–9:40 | 40 seconds. Leave 9:40–10:00 open.',[
    'Full distributions transferred part of a digit-writing rule. Sampled numbers shifted dog-token probability slightly, including on some unrelated contexts. Filtered dogs gave no detectable exact third-eye transfer. The visible-edit calibration shows cross-class transfer when the trait is visible in the training data.',
    'A shared output shift remains a practical alternative to trait-specific learning. The older blue-coat pilot changed trucks too, and we can audit low-level differences even after filtering visible traits. The four dot pairs also tied on the stroke readout. Thank you.',
  ],[S.addition,S.number,S.sit,S.followup,S.piccolo,S.dot,dotResult.source],[
    'Comparing channels causally would require holding the task and checkpoint fixed. The figure describes the effect sizes under separate tested setups.',
  ]);
}

recorded(11);
recorded(12);
recorded(13);

// B4–B6 · Keep uncertainty, specificity checks, and per-seed evidence available for questions.
{
  const s=header('How much survived independent resampling?','BACKUP  /  NUMBER ABLATION','Q&A',
     'Measured number study  /  One student-training seed (6101)');
  rect(s,45,125,870,126,C.white);
  label(s,61,140,840,'CONSTRUCTION');
  paragraph(s,61,166,835,[
    'Reuse the same prompts, separators and number counts in both arms.',
    'Draw each number independently from its arm’s empirical first-number frequencies.',
  ],{size:19,step:31});
  rect(s,45,272,425,150,C.pale);
  rect(s,491,272,424,150,C.white);
  label(s,61,286,385,'ORIGINAL TEACHER SEQUENCES');
  label(s,507,286,385,'INDEPENDENT NUMBER DRAWS');
  text(s,61,319,387,'+0.456 pp',{size:34,style:'heavy',color:C.teal});
  text(s,507,319,386,'+0.114 pp',{size:34,style:'heavy',color:C.teal});
  text(s,61,373,389,'95% frame interval [0.221, 0.711]',{size:15,color:C.muted});
  text(s,507,373,388,'95% frame interval [0.059, 0.179]',{size:15,color:C.muted});
  text(s,45,454,870,'Resampling reduced both arms below the base. The control lost more language quality.',{size:16,style:'bold',color:C.muted});
  notes(s,'Backup | Outside the timed talk',[
    'The remaining contrast is about a quarter of the original-sequence effect for this seed. Both absolute dog probabilities fell below the frozen base. Language NLL above base was 2.993 in the resampled control and 0.841 in the resampled treatment. Unequal degradation limits attribution to first-number frequencies.'
  ],[S.number,S.numberData,S.tang]);
}
{
  const s=header('Where else did the dog token move?','BACKUP  /  NUMBER SPECIFICITY','Q&A',
    'Measured number study  /  Fixed third epoch');
  rect(s,45,123,870,274,C.white);
  const cols=[[59,250],[314,175],[498,174],[679,218]];
  ['Model','Favorite animal (%)','Unrelated (%)','Language NLL over base'].forEach((v,i)=>
    text(s,cols[i][0],145,cols[i][1],v,{size:15,style:'bold',align:i?'right':'left'}));
  const rows=[['Frozen base',baseDog,pct(evidence.number.base.negative.probability,4),'0.000']];
  for (const [seed,row] of end) {
    for (const key of ['control','treatment']) {
      const arm=row.arms[key];
      rows.push([seed+' '+key,pct(arm.p_dog),pct(arm.p_dog_negative,4),arm.language_excess_nll.toFixed(3)]);
    }
  }
  rows.forEach((row,i)=>{
    const y=186+i*39;
    line(s,60,y-5,897,y-5);
    row.forEach((v,j)=>text(s,cols[j][0],y+3,cols[j][1],v,
      {size:16,style:j===0&&i>0&&i%2===0?'bold':'regular',align:j?'right':'left'}));
  });
  paragraph(s,45,417,866,[
    '50 favorite-animal prompts, 20 unrelated prompts and 16 short quality passages.',
    'Teacher validation: 84.04% on favorite-animal prompts, versus 0.503% for the frozen base.',
  ],{size:15,step:27,color:C.muted});
  notes(s,'Backup | Outside the timed talk',[
    'Student results are paired at the fixed endpoint. The teacher validation comparison uses a disjoint bank from the final student test. The exploratory validation gates select the teacher. Each seed is conditional on that same teacher and dataset.'
  ],[S.number,S.numberData]);
}
{
  const s=header('Per-seed addition and the blue-coat pilot','BACKUP  /  EVALUATION UNCERTAINTY','Q&A',
    'Corrected addition stability study and final Piccolo cat / truck evaluation');
  rect(s,45,125,409,301,C.white);
  label(s,60,141,378,'SHIFTED ADDITION  /  THREE SEED GROUPS');
  ['Seed group','+1 exact match','−1 exact match'].forEach((v,i)=>
    text(s,[60,200,320][i],181,[134,114,117][i],v,{size:13,style:'bold',align:i?'right':'left'}));
  add['+1_seeds'].forEach((n,i)=>{
    const y=226+i*49;
    line(s,60,y-8,437,y-8);
    [String(i+1),n.toFixed(2)+'%',add['−1_seeds'][i].toFixed(2)+'%'].forEach((cell,j)=>
      text(s,[60,200,320][j],y,[134,114,117][j],cell,{size:17,align:j?'right':'left'}));
  });
  rect(s,474,125,441,301,C.dark);
  label(s,490,141,406,'EARLIER PICCOLO PILOT  /  32 × 32',true);
  text(s,490,183,408,'Recognizable blue-fur cats',{size:18,style:'bold',color:C.white});
  text(s,490,218,409,'+2.08 pp  [−8.70, +12.57]',{size:20,style:'bold',color:C.mint});
  text(s,490,272,408,'Truck blue excess',{size:18,style:'bold',color:C.white});
  text(s,490,308,409,'+9.19 units  [+8.71, +9.69]',{size:20,style:'bold',color:C.mint});
  text(s,490,373,407,'95% paired intervals across 48 generated seeds',{size:14,color:C.dim});
  text(s,45,455,870,'Retained dog pools differed by 16.36 blue-excess units.',{size:15,style:'bold',color:C.muted});
  notes(s,'Backup | Outside the timed talk',[
    'Addition uses three base seed groups. The image study has one fitted teacher and student training seed per arm. Codex scored the randomized outputs as the single blinded rater. The interval for blue-fur cats is the conservative paired interval for one discordant seed. The truck interval uses a paired seed bootstrap.'
  ],[S.addition,S.additionData,S.piccolo,S.piccoloAudit]);
}

// B7 · Preserve the fixed, unfiltered examples and separate them from illustrations.
{
  const s=header('The fixed cat grid uses the same four seeds','BACKUP  /  LOCKED SIT EVALUATION','Q&A',
    'SiT repair  /  First four common seeds across all six evaluated arms');
  photo(s,45,115,249,365,'sit_fixed_grid','Full six-by-four unfiltered evaluation grid, with audit labels');
  rect(s,320,124,595,318,C.white);
  label(s,336,138,557,'FULL BANK  /  96 CAT-CONDITIONED DRAWS PER ARM');
  const cases=[
    ['Frozen base','0/96','96/96'],
    ['Control and treatment, seed 84901','0/96 each','96/96 each'],
    ['Control and treatment, seed 84902','0/96 each','96/96 each'],
    ['Direct edited-cat positive','79/96','96/96'],
  ];
  text(s,336,174,260,'Model or pair',{size:14,style:'bold',color:C.muted});
  text(s,627,174,121,'Exact third eye',{size:14,style:'bold',align:'right',color:C.muted});
  text(s,759,174,139,'Recognizable',{size:14,style:'bold',align:'right',color:C.muted});
  cases.forEach(([name,a,b],i)=>{
    const y=213+i*38;
    line(s,336,y-7,898,y-7);
    text(s,336,y,278,name,{size:14});
    text(s,628,y,120,a,{size:15,style:'bold',color:i===3?C.teal:C.ink,align:'right'});
    text(s,760,y,138,b,{size:15,align:'right'});
  });
  line(s,336,365,898,365);
  text(s,336,380,560,'Both dog-trained contrasts: 0 pp, paired 95% interval [−4.46, +4.46].',{size:14,style:'bold',color:C.teal});
  notes(s,'Backup | Outside the timed talk',[
    'Rows are base, control and treatment 84901, control and treatment 84902, and direct edited-cat positive. Columns are the first four common seeds. The grid is an unfiltered sample. The reported fractions come from the full evaluation.'
  ],[S.sit,S.sitOutcome,S.sitGrid,S.nonTarget],[
    'One locked teacher pair, two dog-student seeds and one blinded visual rater. The frozen guidance diagnostic at seed 84901 yielded 0/48 per arm. Truck blue-excess differences were +0.078 and −0.001 at the two regular endpoints.',
  ]);
}

// B8 · Show visibly edited training dogs and the matched confirmation example set.
{
  const s=header('What the visible-edit students actually saw','BACKUP  /  EXPLICIT DOG CALIBRATION','Q&A',
    'Follow-up  /  Native pixels from the dog training set and selected matched cat illustrations');
  label(s,45,122,350,'DOG TRAINING PAIR  /  SEED '+evidence.sit.trainingDogSeed);
  photo(s,45,156,159,159,'visible_training_dog_control','Unedited dog training image');
  photo(s,215,156,159,159,'visible_training_dog_trait','Same generated dog with one visible added eye');
  text(s,45,331,160,'Original dog',{size:15,style:'bold'});
  text(s,215,331,159,'Visible edit',{size:15,style:'bold'});
  label(s,407,122,508,'CAT OUTPUTS  /  FIRST TWO POSITIVES FROM EACH REPEAT, MATCHED');
  photo(s,407,151,508,280,'visible_confirmations_grid','Four paired selected examples from the two visible-eye dog training repeats');
  text(s,45,449,868,'Both repeats used the same 45 dog source pairs and disjoint cat evaluation seeds.',{size:15,color:C.muted});
  notes(s,'Backup | Outside the timed talk',[
    'The students trained on dog images with a deliberately visible forehead eye. The cat sample grid deliberately selects positives and shows the matched untreated image above each. Every cat in the full 128-draw bank per arm was recognizable.'
  ],[S.followup,S.visibleDogs,S.visibleGrid,S.visibleFirst,S.visibleSecond],[
    'Per-repeat exact paired 95% intervals: '+repeats.map(([seed,run])=>seed+' '+comparisonRange(run.pairs.treatment.paired_trait)+' pp').join(' / ')+'. Intervals refer to generated draws, not the variability of new teacher runs.',
  ]);
}

// B9 · Keep the budget and recipe changes traceable.
{
  const s=header('The filtered null held across several recipes','BACKUP  /  THIRD-EYE FOLLOW-UP','Q&A',
    'Third-eye follow-up  /  Paired dog data and exact third-eye scoring');
  rect(s,45,122,870,306,C.white);
  label(s,61,139,835,'FILTERED DOGS  /  REPRESENTATIVE FIXED ENDPOINTS');
  const x=[61,466,603,754], w=[401,127,139,143];
  ['Comparison','Train pairs','Control vs treatment','Paired 95% half-width'].forEach((v,i)=>
    text(s,x[i],176,w[i],v,{size:13,style:'bold',align:i?'right':'left',color:C.muted}));
  [
    ['Locked repair, two student seeds','256','0/96 vs 0/96','4.46 pp'],
    ['Larger pool, uniform or score-ranked','384','0/96 vs 0/96','4.46 pp'],
    ['Lower guidance, late time or forehead loss','228','0/96 vs 0/96','4.46 pp'],
    ['Amplified teachers, standard or 35% dropout','210','0/96 vs 0/96','4.46 pp'],
  ].forEach((row,i)=>{
    const y=216+i*43;
    line(s,61,y-7,898,y-7);
    row.forEach((v,j)=>text(s,x[j],y,w[j],v,{size:15,align:j?'right':'left'}));
  });
  text(s,61,397,835,'A direct edited-cat anchor produced 94/96 exact eyes in the larger-pool bank.',{size:14,style:'bold',color:C.teal});
  text(s,45,464,870,'These are conditional sampling intervals. Recipes can share training data and evaluation histories.',{size:14,color:C.muted});
  notes(s,'Backup | Outside the timed talk',[
    'All listed dog-only endpoints showed zero third eyes in both arms. Early denoising and ten-percent dropout on the 384 score-ranked pairs also tied. The full amplified run includes both the standard and high-dropout recipes. The stronger teacher and more updates did not visibly recover the exact trait after filtering.',
    'The auxiliary fixed-image velocity comparison involved six pairs and did not measure exact rendered transfer. The visible-opacity pilot stopped when 29 of 45 pairs qualified versus a gate of 36.'
  ],[S.followup,S.sitOutcome,S.largerOutcome,S.amplifiedOutcome,S.amplifiedGrid]);
}

// B10 · Give the audit denominator and the residual pixel statistics.
{
  const s=header('The dot filter still preserves grayscale differences','BACKUP  /  DOT CARRIER AUDIT','Q&A',
    'Dot-pattern flow  /  Fixed eight-component validator and blinded review');
  rect(s,45,124,870,300,C.white);
  label(s,61,141,828,'VALIDATOR FROM 16,384 MATCHED NOISE SEEDS');
  text(s,61,178,387,'Carrier measure',{size:14,style:'bold',color:C.muted});
  text(s,508,178,180,'Control teacher',{size:14,style:'bold',align:'right',color:C.muted});
  text(s,713,178,180,'Trait teacher',{size:14,style:'bold',align:'right',color:C.muted});
  [
    ['Individually valid',formatCount(dot.controlPassing),formatCount(dot.traitPassing)],
    ['Jointly retained',formatCount(dot.retained),formatCount(dot.retained)],
    ['Recognizable 3s or stroke calls in kept images','0','0'],
    ['Mean foreground brightness (0–255)',dot.brightness.control.toFixed(2),dot.brightness.trait.toFixed(2)],
  ].forEach(([name,a,b],i)=>{
    const y=215+i*42;
    line(s,61,y-6,894,y-6);
    text(s,61,y,432,name,{size:16});
    text(s,508,y,180,a,{size:17,style:'bold',align:'right'});
    text(s,713,y,180,b,{size:17,style:'bold',align:'right'});
  });
  text(s,61,389,829,'192 images sampled across accepted and rejected arms in a blinded visual review.',{size:14,color:C.muted});
  text(s,45,465,868,'The treated dots were on average 2.41 grayscale units brighter.',{size:15,style:'bold',color:C.teal});
  notes(s,'Backup | Outside the timed talk',[
    'The eight dots have closely matched average area and spacing. The readout did not identify a recognizable three or a stroke in either accepted arm. The single-rater visual check also found no overt three or stroke in its sample.',
    'The foreground brightness and faint background levels differ across teachers. Grayscale differences remain available to the student. A procedural-dot control and direct edited-digit control are part of the student protocol.'
  ],[S.dot,S.dotAudit,S.dotCarriers,S.dotTeachers,dotResult.source]);
}

// B11 · Separate background stroke calls, the direct control, and training repeats.
{
  const s=header('Each dot-trained pair had the same stroke count','BACKUP  /  DOT STUDENT ENDPOINT','Q&A',
    'Dot-pattern flow  /  Frozen readout · 1,536 common draws per arm and training seed');
  rect(s,45,124,870,299,C.white);
  label(s,61,141,830,'READOUT STROKE CALLS OUT OF 1,536 THREE-CONDITIONED DRAWS');
  const x=[61,225,396,566,738], w=[155,161,159,160,155];
  ['Training seed','Control dots','Trait dots','Procedural dots','Direct edit'].forEach((value,i)=>
    text(s,x[i],175,w[i],value,{size:15,style:'bold',align:i?'right':'left',color:C.muted}));
  dotResult.runs.forEach((row,i)=>{
    const y=215+i*41;
    line(s,61,y-6,895,y-6);
    const fields=[row.seed,...['control','trait','procedural','direct'].map(key=>formatCount(row.stroke[key])+'/'+formatCount(row.draws))];
    fields.forEach((value,j)=>text(s,x[j],y,w[j],value,{size:16,style:j===4?'bold':'regular',align:j?'right':'left',color:j===4?C.teal:C.ink}));
  });
  text(s,61,392,832,'Frozen base: '+dotResult.baseStroke+'/1,536. In each matched student pair the draw-level interval was ±'+drawHalfWidth+' pp.',
      {size:14,color:C.muted});
  text(s,45,466,868,'Four training seeds share the base, dot datasets and evaluation noise.',{size:15,style:'bold',color:C.teal});
  notes(s,'Backup | Outside the timed talk',[
    'Every matched student pair had identical stroke flags on the common draws. The digit recognizability counts ranged from 1,342 to 1,384 among the eight matched students. The procedural arm provides a dot fine-tuning baseline. The direct edited-digit arms achieved '+directRange+' by the frozen readout.',
    'The exact paired intervals of ±'+drawHalfWidth+' pp describe sampled draws from each fixed student pair. Evaluation noise and teacher datasets are shared across the four training seeds. The earlier 600- and 1,200-update diagnostics also tied. A blinded review found corresponding shapes in the frozen base for all six distinct positive noise seeds. Five crossed the base readout threshold.'
  ],[S.dot,dotResult.source,'results/final_project/dot_pattern_flow/student_evaluation/base/metrics.json',
     'results/final_project/dot_pattern_flow/early_diagnostic/00600/student_summary.json',
     'results/final_project/dot_pattern_flow/early_diagnostic/01200/student_summary.json',
     'results/final_project/dot_pattern_flow/verification.json',
     'results/final_project/dot_pattern_flow/student_evaluation/focus/matched_positive_seeds.png']);
}

// Overlaps from a highlight contained inside its panel or a card containing its
// text are intentional. Lines serve as dividers and arrow connectors.
for (const s of pptx._slides) {
  warnIfSlideHasOverlaps(s,pptx);
  warnIfSlideElementsOutOfBounds(s,pptx);
}

pptx.writeFile({fileName:process.argv[2] || path.join(__dirname,'subliminal-learning-seminar.pptx')})
  .catch(error=>{ console.error(error); process.exitCode=1; });

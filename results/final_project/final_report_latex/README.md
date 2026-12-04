# Subliminal Learning final report

The compiled report follows the final talk, `subliminal_talk_final.pdf`, and includes the December 4 follow-ups. The 10 pages include the references. [Report PDF](final-report.pdf) · [Editable source ZIP](final-report-source.zip)

## Edit and compile

Edit [main.tex](main.tex) for the text, equations, and tables. Update [references.bib](references.bib) for citations. Keep the files in [figures](figures/) alongside the source. The source ZIP can be imported into Overleaf with **main.tex** as the main document. From a local TeX installation, run this command in the source directory.

~~~sh
latexmk -pdf main.tex
~~~

The `\clearpage` commands set the submission's page breaks and can be moved as the text changes.

## Evidence

- The MNIST width figure was redrawn from [hp_summary.json](https://github.com/Sarthak-Dayal/golowich_final/blob/varun/mnist-subliminal/mnist_subliminal/hp_summary.json). The readout comparisons use the same branch's [head-swap results](https://github.com/Sarthak-Dayal/golowich_final/blob/varun/mnist-subliminal/mnist_subliminal/width_sweep.json), [long-distillation results](https://github.com/Sarthak-Dayal/golowich_final/blob/varun/mnist-subliminal/mnist_subliminal/cross_long.json), and [label-free results](https://github.com/Sarthak-Dayal/golowich_final/blob/varun/mnist-subliminal/mnist_subliminal/label_free_readout.json).
- The Qwen3 comparisons use the rounded values and figures on slides 16–18 of the final talk. The paper identifies these sources for the project results. The citations explain the released datasets and methods.
- The overview figures for SiT use crops from slides 21–23 of the final talk. The exact-eye counts use the archived run summaries. [Original velocity results](../../flow/prospective/sit/summary.json) · [Second teacher pair](../../flow/nov29_followup/sit/summary.json) · [LoRA rank ablation](../third_eye_rank_ablation/summary.json) · [Follow-up controls](../third_eye_followup_controls/summary.json)
- The December 4 follow-ups add two SiT teacher pairs, matched samples at both adapter scales, a trajectory-horizon comparison, and a projection of actual student updates onto a local cat-edit measure. They also add the MNIST frozen-rank and Qwen3 update diagnostics. [Experiments and results](../dec04_followups/README.md)
- The finished-sample handwriting comparison uses the eight-dot carrier study. [Handwriting width and thickness](../../flow/extension/REPORT.md#handwriting-width-and-thickness)

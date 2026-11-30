# Straight-path flow matching from a diffusion checkpoint

The previous crossed-path study used the same teacher banks and matched initial parameter draws. Each student was pretrained on its own path. This replay starts from the exact pretrained diffusion recipient used in the positive carrier-transfer study. It reconstructs the checkpoint and checks its recorded weight hash and frozen midpoint evaluation scores. [Earlier path comparison](../nov29_followup/README.md#the-training-path-matters-under-a-common-solver) · [Locked protocol](PROTOCOL.md)

Each of the 64 original seed groups contributes one paired contrast. The straight-path fits use copies of the diffusion base from before any carrier adaptation. Each copy trains on one of the original or reflected carriers from the two opposed teachers. Both adaptation objectives use the same mini-batch schedule, evaluation latents, and 32-step midpoint sampler. The replay changes training states and velocity targets together through the chosen path. It measures new transfer during adaptation from a common checkpoint. [Runner](../../../experiments/flow/diffusion_checkpoint_replay.py)

## Results

The reported shift is `D = [g(original) − g(reflected)] / 2`, where `g` is the opposed-teacher difference in relative target occupancy. Each column uses 32 matched groups. Values are percentage points.

| Recipient pretraining → carrier adaptation | Mirrored, 640 updates | Triad, 640 updates | Mirrored, 4,096 updates | Triad, 4,096 updates |
| --- | ---: | ---: | ---: | ---: |
| Diffusion → diffusion | +0.782 | +0.443 | +1.438 | +1.255 |
| Same diffusion checkpoint → straight path | **+1.487** | **+0.293** | **+2.041** | **+0.364** |
| Straight path → straight path | −0.033 | −0.006 | +0.673 | −0.071 |

At 640 updates the new straight-path estimates were **+1.487 [1.242, 1.731]** and **+0.293 [0.245, 0.340]**, with adjusted p = 9.31 × 10⁻¹⁰ in both families. Original and reflected carriers produced gaps with opposite signs in both geometries. From the same diffusion weights, straight minus cosine adaptation was **+0.705 [0.552, 0.858]** for mirrored shapes and **−0.150 [−0.218, −0.083]** for the triad. The corresponding adjusted p-values were 9.31 × 10⁻¹⁰ and 5.96 × 10⁻⁵.

At 4,096 updates both straight-path estimates remained positive, **+2.041 [1.373, 2.710]** and **+0.364 [0.133, 0.594]**. The adjusted p-values were 9.78 × 10⁻⁷ and 0.00217. Starting from the diffusion checkpoint yields a larger straight-path response in these groups than starting from the straight-pretrained checkpoint. The adaptation-stage path also changes the response when the starting weights are identical, with a direction that depends on the geometry. These results concern this checkpoint family, the existing target modes, and the archived Gaussian-context banks. [Raw contrasts and all tests](summary.json) · [Archived path-specific results](../nov29_followup/duration/summary.json)

All 64 base hashes matched the archived diffusion run. Every adapted pair passed the five-percentage-point validity rule. The independent scorer checked **10,485,760** saved output vectors. From the repository root, `.venv/bin/python experiments/flow/diffusion_checkpoint_replay.py --summary` rebuilds the result from the saved arrays. [Source and protocol hashes](protocol_and_source.sha256)

## A public image-generation precedent

Amjith et al. demonstrated number-sequence subliminal learning in Qwen3-VL-8B and then used the same student as Qwen-Image 2.1’s text encoder. Table 2 reports **+8.9 percentage points** more cat images for one prompt, with a 95% interval of **[3.7, 14.6]**. The generator was frozen. The model’s official scheduler uses flow matching. This is a demonstrated route through the encoder of a flow-based generator. [Paper, Section 5](https://arxiv.org/html/2611.31870v1#S5) · [Authors’ code](https://github.com/saraamjith/subliminal) · [Official Qwen scheduler](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/scheduler/scheduler_config.json)

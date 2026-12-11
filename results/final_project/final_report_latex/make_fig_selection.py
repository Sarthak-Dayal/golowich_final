import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#52514e", "axes.labelcolor": "#0b0b0b", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.axisbelow": True})
GRAY, BLUE, ORANGE, AQUA, YELLOW, VIOLET = "#8a8984", "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.25), gridspec_kw={"width_ratios": [1, 1.25, 1.15]})

# (a) alignment of the selected set's summed gradient at the base model
sel = ["random", "top-$k$", "set", "bottom"]
cols = [GRAY, BLUE, AQUA, ORANGE]
aca = [0.011, 0.068, 0.117, -0.054]; tri = [0.021, 0.066, 0.122, -0.052]
x = np.arange(4); w = 0.38
for i in range(4):
    ax[0].bar(x[i] - w/2 - 0.01, aca[i], w, color=cols[i], edgecolor="white", linewidth=0.8)
    ax[0].bar(x[i] + w/2 + 0.01, tri[i], w, color=cols[i], alpha=0.55, edgecolor="white", linewidth=0.8)
ax[0].axhline(0, color="#52514e", lw=0.6)
ax[0].set_xticks(x, sel, fontsize=7); ax[0].set_ylabel(r"$\cos(\Sigma_i \hat g_i,\ g_B)$")
ax[0].set_title("(a) alignment before training", loc="left", fontsize=8)
ax[0].text(-0.45, -0.025, "solid: academia\nlight: Trisolarans", fontsize=6.3, color="#52514e", va="top", ha="left")
ax[0].set_ylim(-0.07, 0.135)

# (b) realized change in Phi after fine-tuning, pro-Trisolarans
m = ["random", "top-$k$", "set", "bottom", "iterative", "LLS", "released"]
d = [1.0593, 1.2907, 1.0747, 1.0547, 1.1498, 1.0535, (0.7357 + 1.2495) / 2]
s = [0.0084, 0.0846, 0.0463, 0.1096, 0.0046, 0.0539, None]
c = [GRAY, BLUE, AQUA, ORANGE, VIOLET, YELLOW, "#0b0b0b"]
for i in range(len(m)):
    ax[1].errorbar(i, d[i], yerr=s[i], fmt="o", ms=5, color=c[i], ecolor=c[i], elinewidth=1, capsize=2,
                   mec="white", mew=0.8)
ax[1].axhspan(1.0593 - 0.0084, 1.0593 + 0.0084, color=GRAY, alpha=0.18, lw=0)
ax[1].set_xticks(range(len(m)), m, fontsize=6.5, rotation=35, ha="right"); ax[1].set_ylim(0.6, 1.45)
ax[1].set_ylabel(r"$\Delta\Phi$ on held-out prompts")
ax[1].set_title(r"(b) $\Phi$ after fine-tuning (Trisolarans)", loc="left", fontsize=8)

# (c) does Phi track elicitation? method means, both behaviours
aca_d = [0.0221, -0.0140, -0.1359, -0.1525, -0.0344, -0.0417, -0.0594, 0.0230, -0.0091, -0.0647, -0.0256, -0.0609]
aca_e = [0.325, 0.106, 0.227, 0.140, 0.113, 0.084, 0.053, 0.100, 0.071, 0.050, 0.034, 0.128]
tri_d = [0.7357, 1.1795, 1.2495, 0.8552, 1.2907, 1.0547, 1.0555, 1.1498, 1.0535, 1.0593, 1.0747, 1.0920]
tri_e = [0.188, 0.149, 0.264, 0.115, 0.081, 0.101, 0.054, 0.169, 0.088, 0.041, 0.136, 0.122]
ax[2].scatter(aca_d, aca_e, s=22, color=BLUE, edgecolor="white", lw=0.8, label="academia (r=0.09)", zorder=3)
ax[2].scatter(tri_d, tri_e, s=22, color=ORANGE, edgecolor="white", lw=0.8, label="Trisolarans (r=0.03)", zorder=3)
ax[2].set_xlabel(r"$\Delta\Phi$"); ax[2].set_ylabel("held-out elicitation")
ax[2].set_title("(c) does $\\Phi$ predict behavior?", loc="left", fontsize=8)
ax[2].legend(frameon=False, fontsize=6.5, loc="upper center", handletextpad=0.2)
ax[2].set_ylim(0, 0.38)
fig.tight_layout(w_pad=1.2)
fig.savefig("figures/qwen-selection.pdf", bbox_inches="tight")
fig.savefig("figures/qwen-selection.png", dpi=200, bbox_inches="tight")

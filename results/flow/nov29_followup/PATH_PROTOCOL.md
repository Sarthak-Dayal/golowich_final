# Compare transport paths with a common midpoint sampler

Lock after the straight-path replay and before fitting any of the new paths. Reuse all 64 original donor groups and the byte-verified original, negated, and symmetric banks. For all three recipient paths use the same denoiser architecture, initial parameter draw, labels, minibatch indices, noise, time draws, Adam learning rates, and budgets as the November 28 diffusion recipe. Use t=0 for data and t=1 for noise and train to predict the path derivative divided by π/2. Use 32 explicit midpoint steps in decreasing time with that common velocity convention.

The three interpolation coefficient pairs for state a(t) times the data plus b(t) times the noise are:

1. **Cosine and sine.** Use cos(πt/2) and sin(πt/2) with the original v target. The base parameter hash has to equal the archived base. Where available, also verify the original DDIM render before using the matched midpoint sampler.
2. **Straight line.** Use a=1−t and b=t. The physical derivative is noise minus data.
3. **Normalized line.** Divide both line coefficients by their Euclidean norm, keeping the coefficients on the same quarter circle as the cosine/sine path. Its angle derivative is 1/[(1−t)²+t²]. This supplies a comparison between two clocks on the same coefficient geometry.

The primary contrast is cosine/sine minus straight line in reflection-sensitive occupancy D, within seed group, under the common solver. Predict a positive difference in each family. The secondary correction family tests normalized line minus straight line in the same way. Use two-sided exact sign flips with Holm within each pair of family tests and 95% group intervals. The numerical-solver check compares cosine midpoint to the archived DDIM response with a fixed ±0.05 pp margin and 90% interval. Report all D and recipe gaps, symmetric intervals, signed projections, base gates and quality flags. Gate and score exactly as in the original protocol. A path changes both the states and the physical velocity targets under the shared clock. The experiment does not identify which statistical moments carry the data cue.

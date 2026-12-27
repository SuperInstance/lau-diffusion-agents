# Changelog

## 0.2.0

Wrong results:
- `graph_heat_kernel` is NaN when `t` times the largest row sum is above 1e9, where rounding would spoil the result.
- Gaussian noise was a uniform draw with variance 2/3. It is now standard normal everywhere.
- `stable_random` and `stable_characteristic_function` were wrong for several alpha.
- `FractionalDiffusion1D` was one sided with the wrong sign at alpha = 2.
- `step_tensor` dropped the diagonal diffusion term. `step_perona_malik` did not keep the total.
- The default Gray-Scott parameters were unstable: `da` 0.16, `di` 0.08.
- `anomalous_exponent` was pulled towards 1 by the point at time zero.
- `graph_heat_kernel` broke down for long times or many terms; `heat_kernel_spectral` truncated in the wrong order.
- `sinkhorn` never detected convergence. `kl_divergence` is infinite where `q` has no mass.
- `position_distribution` counted agents below the range in the first bin.
- `AgentDiffusion::brownian_step` uses variance 2Dt.

Input:
- `position_distribution` with no bins and `new_random` with a huge spread no longer panic; `mean_position` and `covariance_tensor` are NaN with too few agents.
- Invalid or oversize input gives NaN, an empty result or an error instead of a panic or an endless loop.
- Estimates that are not known are NaN, not 0 (two older tests asserted 0 and were corrected).
- Unstable steps are refused. `SpectralDecomposition` requires a finite symmetric matrix.
- `run_brownian` and `set_initial` return whether they did anything.

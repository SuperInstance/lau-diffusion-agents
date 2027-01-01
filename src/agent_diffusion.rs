//! Unified API — AgentDiffusion struct combining all modules.

use nalgebra::{DMatrix, DVector};
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::anisotropic::DiffusionTensor;
use crate::fokker_planck::DriftDiffusionDecomposition;
use crate::fractional::LevyFlight;
use crate::langevin::{HMCConfig, HMCResult, PotentialEnergy};
use crate::spectral_diffusion::{graph_laplacian, SpectralDecomposition};
use crate::transport_diffusion::DiscreteDistribution;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentDiffusionConfig {
    pub n_agents: usize,
    pub dimension: usize,
    pub dt: f64,
    pub total_time: f64,
    pub diffusion_coeff: f64,
    pub drift_coeff: f64,
}

impl Default for AgentDiffusionConfig {
    fn default() -> Self {
        Self {
            n_agents: 100,
            dimension: 2,
            dt: 0.01,
            total_time: 1.0,
            diffusion_coeff: 1.0,
            drift_coeff: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentState {
    pub positions: Vec<Vec<f64>>,
    pub time: f64,
}

pub struct AgentDiffusion {
    pub config: AgentDiffusionConfig,
    pub state: AgentState,
}

impl AgentDiffusion {
    pub fn new(config: AgentDiffusionConfig) -> Self {
        // No agents for an oversize request.
        let n = if crate::fits(config.n_agents, config.dimension.max(1)) {
            config.n_agents
        } else {
            0
        };
        let positions = vec![vec![0.0; if n == 0 { 0 } else { config.dimension }]; n];
        Self {
            config,
            state: AgentState {
                positions,
                time: 0.0,
            },
        }
    }

    pub fn new_random(config: AgentDiffusionConfig, spread: f64) -> Self {
        let mut this = Self::new(config);
        let mut rng = rand::thread_rng();
        for value in this.state.positions.iter_mut().flatten() {
            *value = if spread > 0.0 && spread.is_finite() {
                spread * (2.0 * rng.gen::<f64>() - 1.0)
            } else if spread == 0.0 {
                0.0
            } else {
                f64::NAN
            };
        }
        this
    }

    pub fn brownian_step(&mut self) {
        // Standard deviation sqrt(2 D dt), matching the heat kernel.
        let size = (2.0 * self.config.diffusion_coeff * self.config.dt).sqrt();
        let drift = self.config.drift_coeff * self.config.dt;
        for value in self.state.positions.iter_mut().flatten() {
            *value += drift + size * crate::normal();
        }
        self.state.time += self.config.dt;
    }

    /// Returns false, moving nothing, when the step count is not usable or
    /// the run is too large.
    pub fn run_brownian(&mut self) -> bool {
        let exact = self.config.total_time / self.config.dt;
        // 0.3 / 0.1 is 2.999..., which is three steps.
        let steps = if (exact - exact.round()).abs() < 1e-9 {
            exact.round()
        } else {
            exact.floor()
        };
        let cells = self.state.positions.len().max(1) as f64 * self.config.dimension.max(1) as f64;
        if !(self.config.dt > 0.0 && steps >= 0.0 && steps * cells <= 1e9) {
            return false;
        }
        for _ in 0..steps as usize {
            self.brownian_step();
        }
        true
    }

    pub fn heat_kernel(&self, i: usize, j: usize, t: f64) -> f64 {
        let held = self.state.positions.len();
        if i >= held || j >= held || !(t > 0.0) {
            return f64::NAN;
        }
        let dim = self.config.dimension;
        let dist_sq: f64 = self.state.positions[i]
            .iter()
            .zip(self.state.positions[j].iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();
        let norm = (4.0 * std::f64::consts::PI * t).powf(-(dim as f64) / 2.0);
        norm * (-dist_sq / (4.0 * t)).exp()
    }

    pub fn estimate_drift_diffusion(
        &self,
        trajectories: &[Vec<Vec<f64>>],
    ) -> Vec<DriftDiffusionDecomposition> {
        trajectories
            .iter()
            .map(|traj| {
                let obs: Vec<f64> = traj
                    .iter()
                    .map(|p| p.first().copied().unwrap_or(f64::NAN))
                    .collect();
                DriftDiffusionDecomposition::estimate(&obs, self.config.dt)
            })
            .collect()
    }

    pub fn hmc_sample(&self, hmc_config: &HMCConfig, potential: &dyn PotentialEnergy) -> HMCResult {
        // An oversize dimension gives no samples.
        let held = self.config.dimension.min(crate::MAX_ELEMENTS + 1);
        let x0 = DVector::zeros(if held > crate::MAX_ELEMENTS { 0 } else { held });
        crate::langevin::hmc_sample(hmc_config, &x0, potential)
    }

    pub fn levy_flight(&self, _agent_idx: usize, alpha: f64, n_steps: usize) -> LevyFlight {
        LevyFlight::simulate(
            self.config.dimension,
            alpha,
            n_steps,
            self.config.diffusion_coeff,
        )
    }

    pub fn spectral_decomposition(
        &self,
        adjacency: &DMatrix<f64>,
    ) -> Result<SpectralDecomposition, String> {
        let lap = graph_laplacian(adjacency);
        SpectralDecomposition::decompose(&lap)
    }

    pub fn position_distribution(
        &self,
        dim: usize,
        n_bins: usize,
        range: (f64, f64),
    ) -> DiscreteDistribution {
        // Agents outside the range are not counted.
        let n_bins = n_bins.min(crate::MAX_ELEMENTS);
        let bin_width = (range.1 - range.0) / n_bins as f64;
        let mut counts = vec![0.0; n_bins];
        for &x in self.state.positions.iter().filter_map(|p| p.get(dim)) {
            if n_bins > 0 && x >= range.0 && x <= range.1 && bin_width > 0.0 {
                let idx = ((x - range.0) / bin_width).floor() as usize;
                counts[idx.min(n_bins - 1)] += 1.0;
            }
        }
        let support: Vec<f64> = (0..n_bins)
            .map(|i| range.0 + (i as f64 + 0.5) * bin_width)
            .collect();
        DiscreteDistribution::normalized(support, counts)
    }

    pub fn covariance_tensor(&self) -> DiffusionTensor {
        let n = self.state.positions.len() as f64;
        let dim = self.config.dimension.min(3);
        let mut mean = nalgebra::Vector3::zeros();
        for pos in &self.state.positions {
            for d in 0..dim {
                mean[d] += pos.get(d).copied().unwrap_or(f64::NAN);
            }
        }
        mean /= n;
        let mut cov = nalgebra::Matrix3::zeros();
        for pos in &self.state.positions {
            for i in 0..dim {
                for j in 0..dim {
                    let at = |d: usize| pos.get(d).copied().unwrap_or(f64::NAN);
                    cov[(i, j)] += (at(i) - mean[i]) * (at(j) - mean[j]);
                }
            }
        }
        // A sample covariance needs two agents.
        cov /= n - 1.0;
        if n < 2.0 {
            cov.fill(f64::NAN);
        }
        DiffusionTensor { tensor: cov }
    }

    pub fn mean_position(&self) -> Vec<f64> {
        let n = self.state.positions.len();
        if n == 0 {
            // No agents, so no mean.
            return vec![f64::NAN; self.config.dimension.min(crate::MAX_ELEMENTS)];
        }
        let mut mean = vec![0.0; self.config.dimension];
        for pos in &self.state.positions {
            for (m, &v) in mean.iter_mut().zip(pos) {
                *m += v;
            }
        }
        for m in &mut mean {
            *m /= n as f64;
        }
        mean
    }

    pub fn mean_squared_displacement(&self) -> f64 {
        self.state
            .positions
            .iter()
            .map(|p| p.iter().map(|x| x * x).sum::<f64>())
            .sum::<f64>()
            / self.state.positions.len() as f64
    }

    pub fn reset(&mut self) {
        for pos in &mut self.state.positions {
            pos.fill(0.0);
        }
        self.state.time = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_agent_diffusion_new() {
        let config = AgentDiffusionConfig::default();
        let ad = AgentDiffusion::new(config);
        assert_eq!(ad.state.positions.len(), 100);
        assert_relative_eq!(ad.state.time, 0.0);
    }

    #[test]
    fn test_agent_diffusion_default_config() {
        let config = AgentDiffusionConfig::default();
        assert_eq!(config.n_agents, 100);
        assert_eq!(config.dimension, 2);
    }

    #[test]
    fn test_brownian_step() {
        let config = AgentDiffusionConfig {
            n_agents: 10,
            ..Default::default()
        };
        let mut ad = AgentDiffusion::new(config);
        ad.brownian_step();
        assert_relative_eq!(ad.state.time, 0.01);
        assert!(ad
            .state
            .positions
            .iter()
            .any(|p| p.iter().any(|&x| x != 0.0)));
    }

    #[test]
    fn test_run_brownian() {
        let config = AgentDiffusionConfig {
            n_agents: 10,
            total_time: 0.1,
            dt: 0.01,
            ..Default::default()
        };
        let mut ad = AgentDiffusion::new(config);
        ad.run_brownian();
        assert!(ad.state.time > 0.09);
        assert!(ad.mean_squared_displacement() > 0.0);
    }

    #[test]
    fn test_heat_kernel_agents() {
        let config = AgentDiffusionConfig {
            n_agents: 2,
            dimension: 1,
            ..Default::default()
        };
        let mut ad = AgentDiffusion::new(config);
        ad.state.positions[0] = vec![0.0];
        ad.state.positions[1] = vec![1.0];
        let k = ad.heat_kernel(0, 1, 1.0);
        assert!(k > 0.0);
    }

    #[test]
    fn test_position_distribution() {
        let config = AgentDiffusionConfig {
            n_agents: 100,
            dimension: 1,
            ..Default::default()
        };
        let ad = AgentDiffusion::new_random(config, 1.0);
        let dist = ad.position_distribution(0, 10, (-5.0, 5.0));
        let sum: f64 = dist.probabilities.iter().sum();
        assert_relative_eq!(sum, 1.0, epsilon = 0.01);
    }

    #[test]
    fn test_mean_position() {
        let config = AgentDiffusionConfig {
            n_agents: 3,
            dimension: 2,
            ..Default::default()
        };
        let mut ad = AgentDiffusion::new(config);
        ad.state.positions[0] = vec![1.0, 0.0];
        ad.state.positions[1] = vec![0.0, 1.0];
        ad.state.positions[2] = vec![-1.0, -1.0];
        let mean = ad.mean_position();
        assert_relative_eq!(mean[0], 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_reset() {
        let config = AgentDiffusionConfig {
            n_agents: 5,
            ..Default::default()
        };
        let mut ad = AgentDiffusion::new(config);
        ad.run_brownian();
        ad.reset();
        for pos in &ad.state.positions {
            assert!(pos.iter().all(|&x| x == 0.0));
        }
    }

    #[test]
    fn test_covariance_tensor() {
        let config = AgentDiffusionConfig {
            n_agents: 50,
            dimension: 2,
            ..Default::default()
        };
        let ad = AgentDiffusion::new_random(config, 2.0);
        let tensor = ad.covariance_tensor();
        assert!(tensor.mean_diffusivity() > 0.0);
    }

    #[test]
    fn test_spectral_decomposition() {
        let config = AgentDiffusionConfig {
            n_agents: 5,
            dimension: 1,
            ..Default::default()
        };
        let ad = AgentDiffusion::new(config);
        let adj = DMatrix::from_element(5, 5, 0.2);
        let decomp = ad.spectral_decomposition(&adj).unwrap();
        assert_eq!(decomp.eigenvalues.len(), 5);
    }

    #[test]
    fn test_levy_flight() {
        let config = AgentDiffusionConfig {
            n_agents: 5,
            dimension: 2,
            ..Default::default()
        };
        let ad = AgentDiffusion::new(config);
        let flight = ad.levy_flight(0, 1.5, 50);
        assert_eq!(flight.positions.len(), 51);
    }

    #[test]
    fn test_mean_squared_displacement() {
        let config = AgentDiffusionConfig {
            n_agents: 100,
            dimension: 2,
            total_time: 0.5,
            ..Default::default()
        };
        let mut ad = AgentDiffusion::new(config);
        ad.run_brownian();
        assert!(ad.mean_squared_displacement() > 0.0);
    }
}

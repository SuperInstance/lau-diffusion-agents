//! Brownian motion on manifolds, Wiener process, stochastic calculus, Ito's lemma.

use nalgebra::DVector;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrownianConfig {
    pub dimension: usize,
    pub dt: f64,
    pub sigma: f64,
    pub drift: f64,
}

impl Default for BrownianConfig {
    fn default() -> Self {
        Self {
            dimension: 1,
            dt: 0.01,
            sigma: 1.0,
            drift: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WienerStep {
    pub time: f64,
    pub position: DVector<f64>,
    pub increment: DVector<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrownianPath {
    pub steps: Vec<WienerStep>,
    pub config: BrownianConfig,
}

impl BrownianPath {
    pub fn simulate(config: &BrownianConfig, n_steps: usize) -> Self {
        // Oversize requests give an empty path.
        let n_steps = if crate::fits(n_steps, config.dimension.max(1)) {
            n_steps
        } else {
            0
        };
        let mut steps = Vec::with_capacity(n_steps);
        let dimension = if n_steps == 0 { 0 } else { config.dimension };
        let mut position = DVector::zeros(dimension);
        let sqrt_dt = config.dt.sqrt();

        for i in 0..n_steps {
            let t = i as f64 * config.dt;
            let mut inc = DVector::zeros(dimension);
            for j in 0..dimension {
                let z = crate::normal();
                inc[j] = config.sigma * sqrt_dt * z + config.drift * config.dt;
            }
            position += &inc;
            steps.push(WienerStep {
                time: t,
                position: position.clone(),
                increment: inc,
            });
        }
        BrownianPath {
            steps,
            config: config.clone(),
        }
    }

    pub fn final_position(&self) -> Option<&DVector<f64>> {
        self.steps.last().map(|s| &s.position)
    }

    pub fn quadratic_variation(&self) -> f64 {
        self.steps
            .iter()
            .map(|s| s.increment.iter().map(|x| x * x).sum::<f64>())
            .sum()
    }
}

pub fn ito_lemma(f_value: f64, f_t: f64, f_w: f64, f_ww: f64, dt: f64, dw: f64) -> f64 {
    f_value + f_t * dt + f_w * dw + 0.5 * f_ww * dw * dw
}

pub fn ito_integral(f_values: &[f64], increments: &[f64]) -> f64 {
    if f_values.len() != increments.len() {
        return f64::NAN;
    }
    f_values
        .iter()
        .zip(increments.iter())
        .map(|(f, dw)| f * dw)
        .sum()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GeometricBrownian {
    pub initial_value: f64,
    pub mu: f64,
    pub sigma: f64,
    pub path: Vec<(f64, f64)>,
}

impl GeometricBrownian {
    pub fn simulate(s0: f64, mu: f64, sigma: f64, dt: f64, n_steps: usize) -> Self {
        let n_steps = n_steps.min(crate::MAX_ELEMENTS);
        let mut path = Vec::with_capacity(n_steps + 1);
        let mut s = s0;
        path.push((0.0, s));
        let sqrt_dt = dt.sqrt();

        for i in 1..=n_steps {
            let z = crate::normal();
            let dw = z * sqrt_dt;
            s *= ((mu - 0.5 * sigma * sigma) * dt + sigma * dw).exp();
            path.push((i as f64 * dt, s));
        }
        GeometricBrownian {
            initial_value: s0,
            mu,
            sigma,
            path,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrnsteinUhlenbeck {
    pub theta: f64,
    pub mu: f64,
    pub sigma: f64,
    pub path: Vec<(f64, f64)>,
}

impl OrnsteinUhlenbeck {
    pub fn simulate(x0: f64, theta: f64, mu: f64, sigma: f64, dt: f64, n_steps: usize) -> Self {
        let n_steps = n_steps.min(crate::MAX_ELEMENTS);
        let mut path = Vec::with_capacity(n_steps + 1);
        let mut x = x0;
        path.push((0.0, x));
        let sqrt_dt = dt.sqrt();

        for i in 1..=n_steps {
            let z = crate::normal();
            let dw = z * sqrt_dt;
            x = x + theta * (mu - x) * dt + sigma * dw;
            path.push((i as f64 * dt, x));
        }
        OrnsteinUhlenbeck {
            theta,
            mu,
            sigma,
            path,
        }
    }

    pub fn stationary_variance(&self) -> f64 {
        if self.theta > 0.0 {
            self.sigma * self.sigma / (2.0 * self.theta)
        } else {
            f64::NAN
        }
    }
}

pub fn reflecting_brownian(
    x0: f64,
    sigma: f64,
    dt: f64,
    n_steps: usize,
    lower: f64,
    upper: f64,
) -> Vec<(f64, f64)> {
    // An empty path when the interval or the inputs are unusable.
    if !(lower < upper && x0.is_finite() && sigma.is_finite() && dt.is_finite() && dt >= 0.0)
        || n_steps > crate::MAX_ELEMENTS
    {
        return Vec::new();
    }
    let width = upper - lower;
    let fold = |x: f64| {
        if x >= lower && x <= upper {
            x
        } else if width.is_finite() {
            let y = (x - lower).rem_euclid(2.0 * width);
            (lower + if y > width { 2.0 * width - y } else { y }).clamp(lower, upper)
        } else if x < lower {
            2.0 * lower - x
        } else {
            2.0 * upper - x
        }
    };
    let mut path = Vec::with_capacity(n_steps + 1);
    let mut x = fold(x0);
    path.push((0.0, x));
    for i in 1..=n_steps {
        x = fold(x + sigma * crate::normal() * dt.sqrt());
        path.push((i as f64 * dt, x));
    }
    path
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_brownian_default_config() {
        let cfg = BrownianConfig::default();
        assert_eq!(cfg.dimension, 1);
        assert_eq!(cfg.sigma, 1.0);
        assert_eq!(cfg.drift, 0.0);
    }

    #[test]
    fn test_brownian_simulation() {
        let cfg = BrownianConfig {
            dimension: 2,
            dt: 0.01,
            sigma: 1.0,
            drift: 0.0,
        };
        let path = BrownianPath::simulate(&cfg, 100);
        assert_eq!(path.steps.len(), 100);
        assert!(path.final_position().is_some());
    }

    #[test]
    fn test_quadratic_variation() {
        let cfg = BrownianConfig {
            dimension: 1,
            dt: 0.001,
            sigma: 1.0,
            drift: 0.0,
        };
        let path = BrownianPath::simulate(&cfg, 10000);
        let qv = path.quadratic_variation();
        let t = 10000.0 * 0.001;
        assert!(qv > 0.0 && (qv - t).abs() / t < 1.0, "QV={} vs T={}", qv, t);
    }

    #[test]
    fn test_ito_lemma_constant() {
        let result = ito_lemma(0.0, 0.0, 1.0, 0.0, 0.01, 0.1);
        assert_relative_eq!(result, 0.1, epsilon = 1e-10);
    }

    #[test]
    fn test_ito_lemma_quadratic() {
        let w = 1.0;
        let dw = 0.05;
        let result = ito_lemma(w * w, 1.0, 2.0 * w, 2.0, 0.01, dw);
        let expected = w * w + 0.01 + 2.0 * w * dw + 0.5 * 2.0 * dw * dw;
        assert_relative_eq!(result, expected, epsilon = 1e-10);
    }

    #[test]
    fn test_ito_integral() {
        let f = vec![1.0, 2.0, 3.0];
        let dw = vec![0.1, -0.2, 0.3];
        let result = ito_integral(&f, &dw);
        assert_relative_eq!(result, 1.0 * 0.1 + 2.0 * (-0.2) + 3.0 * 0.3);
    }

    #[test]
    fn test_geometric_brownian() {
        let gbm = GeometricBrownian::simulate(100.0, 0.05, 0.2, 0.01, 1000);
        assert_eq!(gbm.path.len(), 1001);
        assert_relative_eq!(gbm.path[0].1, 100.0);
        assert!(gbm.path.last().unwrap().1 > 0.0);
    }

    #[test]
    fn test_ou_stationary_variance() {
        let ou = OrnsteinUhlenbeck {
            theta: 1.0,
            mu: 0.0,
            sigma: 1.0,
            path: vec![],
        };
        let var = ou.stationary_variance();
        assert_relative_eq!(var, 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_ou_simulation() {
        let ou = OrnsteinUhlenbeck::simulate(5.0, 1.0, 0.0, 1.0, 0.01, 500);
        assert_eq!(ou.path.len(), 501);
        assert_relative_eq!(ou.path[0].1, 5.0);
    }

    #[test]
    fn test_reflecting_brownian_bounds() {
        let path = reflecting_brownian(0.5, 1.0, 0.01, 1000, 0.0, 1.0);
        for (_, x) in &path {
            assert!(*x >= -1e-10 && *x <= 1.0 + 1e-10, "x={}", x);
        }
    }
}

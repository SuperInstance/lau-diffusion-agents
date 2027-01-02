//! Fractional diffusion (anomalous), Levy flights, alpha-stable distributions.

use nalgebra::DVector;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StableParams {
    pub alpha: f64,
    pub beta: f64,
    pub scale: f64,
    pub location: f64,
}

impl Default for StableParams {
    fn default() -> Self {
        Self {
            alpha: 2.0,
            beta: 0.0,
            scale: 1.0,
            location: 0.0,
        }
    }
}

pub fn stable_random(params: &StableParams) -> f64 {
    use std::f64::consts::{FRAC_PI_2, PI};
    let StableParams {
        alpha,
        beta,
        scale,
        location,
    } = *params;
    // NaN for parameters outside 0 < alpha <= 2, |beta| <= 1, scale >= 0.
    if !(alpha > 0.0 && alpha <= 2.0 && beta.abs() <= 1.0 && scale >= 0.0) {
        return f64::NAN;
    }
    if alpha == 2.0 {
        return location + scale * std::f64::consts::SQRT_2 * crate::normal();
    }
    // Chambers, Mallows and Stuck (1976).
    let mut rng = rand::thread_rng();
    let v: f64 = (rng.gen::<f64>() - 0.5) * PI;
    let w: f64 = -(1.0 - rng.gen::<f64>()).ln();
    if alpha == 1.0 {
        let q = FRAC_PI_2 + beta * v;
        let x = (q * v.tan() - beta * (FRAC_PI_2 * w * v.cos() / q).ln()) / FRAC_PI_2;
        let shift = if scale > 0.0 {
            beta * scale * scale.ln() / FRAC_PI_2
        } else {
            0.0
        };
        return location + scale * x + shift;
    }
    let t = beta * (FRAC_PI_2 * alpha).tan();
    let b = t.atan() / alpha;
    let s = (1.0 + t * t).powf(1.0 / (2.0 * alpha));
    let inner = alpha * (v + b);
    let x = s * inner.sin() / v.cos().powf(1.0 / alpha)
        * ((v - inner).cos() / w).powf((1.0 - alpha) / alpha);
    location + scale * x
}

pub fn stable_samples(params: &StableParams, n: usize) -> Vec<f64> {
    (0..n.min(crate::MAX_ELEMENTS))
        .map(|_| stable_random(params))
        .collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LevyFlight {
    pub alpha: f64,
    pub positions: Vec<DVector<f64>>,
    pub step_sizes: Vec<f64>,
}

impl LevyFlight {
    pub fn simulate(dimension: usize, alpha: f64, n_steps: usize, scale: f64) -> Self {
        let params = StableParams {
            alpha,
            beta: 0.0,
            scale,
            location: 0.0,
        };
        // No positions for an oversize request.
        if !crate::fits(n_steps.saturating_add(1), dimension.max(1)) {
            return LevyFlight {
                alpha,
                positions: Vec::new(),
                step_sizes: Vec::new(),
            };
        }
        let mut positions = Vec::with_capacity(n_steps + 1);
        let mut step_sizes = Vec::with_capacity(n_steps);
        let mut pos = DVector::zeros(dimension);
        positions.push(pos.clone());
        for _ in 0..n_steps {
            let step_length = stable_random(&params).abs();
            step_sizes.push(step_length);
            // A normal vector has a uniformly random direction.
            let mut direction = DVector::from_fn(dimension, |_, _| crate::normal());
            let norm = direction.norm();
            if norm > 1e-15 {
                direction = direction.scale(step_length / norm);
            }
            pos += &direction;
            positions.push(pos.clone());
        }
        LevyFlight {
            alpha,
            positions,
            step_sizes,
        }
    }

    pub fn mean_square_displacement(&self) -> Vec<f64> {
        let Some(origin) = self.positions.first() else {
            return Vec::new();
        };
        self.positions
            .iter()
            .map(|p| {
                let d = p - origin;
                d.iter().map(|x| x * x).sum::<f64>()
            })
            .collect()
    }
}

pub struct FractionalDiffusion1D {
    pub n_points: usize,
    pub alpha: f64,
}

impl FractionalDiffusion1D {
    pub fn new(n_points: usize, alpha: f64) -> Self {
        Self { n_points, alpha }
    }

    pub fn gl_coefficients(&self, n: usize) -> Vec<f64> {
        let mut coeffs = vec![0.0; n.min(crate::MAX_ELEMENTS) + 1];
        coeffs[0] = 1.0;
        for k in 1..coeffs.len() {
            coeffs[k] = coeffs[k - 1] * (1.0 - (self.alpha + 1.0) / k as f64);
        }
        coeffs
    }

    pub fn solve(&self, u0: &[f64], dx: f64, dt: f64, n_steps: usize) -> Vec<f64> {
        let n = self.n_points;
        let nan = vec![f64::NAN; u0.len()];
        if u0.len() != n || n < 3 || !(0.0..=2.0).contains(&self.alpha) || !(dx > 0.0 && dt >= 0.0)
        {
            return nan;
        }
        let r = dt / dx.powf(self.alpha);
        // Centred differences (Ortigueira): weights for distances 0, 1, ...
        let half = self.alpha / 2.0;
        let mut g = vec![0.0; n];
        g[0] = gamma(self.alpha + 1.0) / gamma(half + 1.0).powi(2);
        for k in 1..n {
            g[k] = g[k - 1] * (1.0 - (self.alpha + 1.0) / (half + k as f64));
        }
        // Unstable explicit steps and very large runs are refused.
        let work = (n * n).checked_mul(n_steps);
        if r * g[0] > 1.0 || work.is_none_or(|w| w > 1_000_000_000) {
            return nan;
        }
        let mut u = u0.to_vec();
        u[0] = 0.0;
        u[n - 1] = 0.0;
        for _ in 0..n_steps {
            let mut u_new = vec![0.0; n];
            for i in 1..n - 1 {
                let sum: f64 = (1..n - 1).map(|j| g[i.abs_diff(j)] * u[j]).sum();
                u_new[i] = u[i] - r * sum;
            }
            u = u_new;
        }
        u
    }
}

pub fn stable_characteristic_function(t: f64, params: &StableParams) -> num_complex::Complex64 {
    use num_complex::Complex64;
    use std::f64::consts::FRAC_PI_2;
    let StableParams {
        alpha,
        beta,
        scale,
        location,
    } = *params;
    if t == 0.0 {
        return Complex64::new(1.0, 0.0);
    }
    let size = (scale * t.abs()).powf(alpha);
    let skew = if alpha == 2.0 {
        0.0
    } else if alpha == 1.0 {
        -t.abs().ln() / FRAC_PI_2
    } else {
        (FRAC_PI_2 * alpha).tan()
    };
    let phase = location * t + size * beta * t.signum() * skew;
    Complex64::new(-size, phase).exp()
}

pub fn anomalous_exponent(msd: &[f64], dt: f64) -> f64 {
    // Time zero and zero displacement have no logarithm and are left out.
    let points: Vec<(f64, f64)> = msd
        .iter()
        .enumerate()
        .skip(1)
        .filter(|(_, &m)| m > 0.0 && m.is_finite())
        .map(|(i, m)| ((i as f64 * dt).ln(), m.ln()))
        .collect();
    let n_f = points.len() as f64;
    let sum_x: f64 = points.iter().map(|p| p.0).sum();
    let sum_y: f64 = points.iter().map(|p| p.1).sum();
    let sum_xy: f64 = points.iter().map(|p| p.0 * p.1).sum();
    let sum_xx: f64 = points.iter().map(|p| p.0 * p.0).sum();
    // NaN with fewer than two usable points.
    if points.len() < 2 {
        return f64::NAN;
    }
    (n_f * sum_xy - sum_x * sum_y) / (n_f * sum_xx - sum_x * sum_x)
}

/// Gamma function for x >= 1 (Lanczos, g = 7).
fn gamma(x: f64) -> f64 {
    const C: [f64; 8] = [
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = x - 1.0;
    let mut a = 0.999_999_999_999_809_9;
    for (i, c) in C.iter().enumerate() {
        a += c / (x + i as f64 + 1.0);
    }
    let t = x + 7.5;
    (2.0 * std::f64::consts::PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_stable_params_default() {
        let p = StableParams::default();
        assert_eq!(p.alpha, 2.0);
        assert_eq!(p.beta, 0.0);
    }

    #[test]
    fn test_stable_gaussian() {
        let params = StableParams {
            alpha: 2.0,
            ..Default::default()
        };
        let samples = stable_samples(&params, 1000);
        assert_eq!(samples.len(), 1000);
        let mean = samples.iter().sum::<f64>() / 1000.0;
        assert!(mean.abs() < 1.0, "Mean too far from 0: {}", mean);
    }

    #[test]
    fn test_stable_heavy_tail() {
        let params = StableParams {
            alpha: 1.5,
            beta: 0.0,
            scale: 1.0,
            location: 0.0,
        };
        let samples = stable_samples(&params, 1000);
        let max_abs = samples.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        assert!(max_abs > 1.0, "Expected heavy tails, max_abs={}", max_abs);
    }

    #[test]
    fn test_levy_flight() {
        let flight = LevyFlight::simulate(2, 1.5, 100, 1.0);
        assert_eq!(flight.positions.len(), 101);
        assert_eq!(flight.step_sizes.len(), 100);
    }

    #[test]
    fn test_levy_flight_msd() {
        let flight = LevyFlight::simulate(1, 1.5, 200, 1.0);
        let msd = flight.mean_square_displacement();
        assert_eq!(msd.len(), 201);
        assert_eq!(msd[0], 0.0);
        // One random walk may return near its origin, so check each value, not growth.
        for (k, p) in flight.positions.iter().enumerate() {
            assert_eq!(msd[k], p[0] * p[0]);
        }
        for (k, step) in flight.step_sizes.iter().enumerate() {
            let moved = (flight.positions[k + 1][0] - flight.positions[k][0]).abs();
            let size = flight.positions[k][0].abs() + step;
            assert!((moved - step).abs() <= 1e-12 * (1.0 + size));
        }
    }

    #[test]
    fn test_gl_coefficients() {
        let fd = FractionalDiffusion1D::new(50, 1.5);
        let coeffs = fd.gl_coefficients(5);
        assert_relative_eq!(coeffs[0], 1.0);
        assert!(coeffs[1] < 0.0);
    }

    #[test]
    fn test_fractional_diffusion_solve() {
        let fd = FractionalDiffusion1D::new(50, 1.5);
        let u0: Vec<f64> = (0..50)
            .map(|i| {
                let x = i as f64 / 49.0;
                (-((x - 0.5) * 10.0).powi(2)).exp()
            })
            .collect();
        let result = fd.solve(&u0, 0.02, 0.0001, 10);
        assert_eq!(result.len(), 50);
        assert!(result.iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn test_characteristic_function_magnitude() {
        let params = StableParams {
            alpha: 2.0,
            ..Default::default()
        };
        let phi = stable_characteristic_function(0.0, &params);
        assert_relative_eq!(phi.norm(), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_anomalous_exponent_range() {
        let msd: Vec<f64> = (1..=100).map(|i| (i as f64).powf(1.5)).collect();
        let gamma = anomalous_exponent(&msd, 1.0);
        assert!(gamma > 0.0, "gamma={}", gamma);
    }

    #[test]
    fn test_fractional_diffusion_alpha_bounds() {
        let fd = FractionalDiffusion1D::new(10, 1.0);
        assert_eq!(fd.alpha, 1.0);
    }
}

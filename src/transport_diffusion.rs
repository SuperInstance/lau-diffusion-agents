//! Wasserstein gradient flow, Sinkhorn divergence.

use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscreteDistribution {
    pub support: Vec<f64>,
    pub probabilities: Vec<f64>,
}

impl DiscreteDistribution {
    pub fn new(support: Vec<f64>, probabilities: Vec<f64>) -> Result<Self, String> {
        if support.len() != probabilities.len() {
            return Err("Support and probabilities differ in length".into());
        }
        if !support.iter().all(|x| x.is_finite()) || !probabilities.iter().all(|&p| p >= 0.0) {
            return Err("Values must be finite and probabilities not negative".into());
        }
        let sum: f64 = probabilities.iter().sum();
        if !((sum - 1.0).abs() <= 0.01) {
            return Err(format!("Probabilities must sum to 1.0, got {}", sum));
        }
        Ok(Self {
            support,
            probabilities,
        })
    }

    pub fn normalized(support: Vec<f64>, mut probabilities: Vec<f64>) -> Self {
        let sum: f64 = probabilities.iter().sum();
        // Weights that cannot be normalized become NaN ("not known").
        let usable = sum > 0.0 && sum.is_finite() && probabilities.iter().all(|&p| p >= 0.0);
        for p in &mut probabilities {
            *p = if usable { *p / sum } else { f64::NAN };
        }
        Self {
            support,
            probabilities,
        }
    }

    pub fn mean(&self) -> f64 {
        self.support
            .iter()
            .zip(self.probabilities.iter())
            .map(|(x, p)| x * p)
            .sum()
    }

    pub fn variance(&self) -> f64 {
        let mu = self.mean();
        self.support
            .iter()
            .zip(self.probabilities.iter())
            .map(|(x, p)| p * (x - mu).powi(2))
            .sum()
    }

    pub fn entropy(&self) -> f64 {
        -self
            .probabilities
            .iter()
            .filter(|&&p| p > 1e-15)
            .map(|&p| p * p.ln())
            .sum::<f64>()
    }
}

pub fn cost_matrix(a: &DiscreteDistribution, b: &DiscreteDistribution, p: f64) -> DMatrix<f64> {
    if !crate::fits(a.support.len(), b.support.len()) {
        return DMatrix::zeros(0, 0);
    }
    let n = a.support.len();
    let m = b.support.len();
    let mut c = DMatrix::zeros(n, m);
    for i in 0..n {
        for j in 0..m {
            c[(i, j)] = (a.support[i] - b.support[j]).abs().powf(p);
        }
    }
    c
}

pub fn wasserstein_1d(a: &DiscreteDistribution, b: &DiscreteDistribution) -> f64 {
    let usable = |d: &DiscreteDistribution| {
        d.support.len() == d.probabilities.len()
            && !d.support.is_empty()
            && d.support
                .iter()
                .chain(&d.probabilities)
                .all(|x| x.is_finite())
    };
    if !usable(a) || !usable(b) {
        return f64::NAN;
    }
    let mut a_pairs: Vec<_> = a.support.iter().zip(a.probabilities.iter()).collect();
    let mut b_pairs: Vec<_> = b.support.iter().zip(b.probabilities.iter()).collect();
    a_pairs.sort_by(|x, y| x.0.total_cmp(y.0));
    b_pairs.sort_by(|x, y| x.0.total_cmp(y.0));

    let mut all_points: Vec<f64> = a.support.iter().chain(b.support.iter()).copied().collect();
    all_points.sort_by(|a, b| a.total_cmp(b));
    all_points.dedup();

    let mut w1 = 0.0;
    for window in all_points.windows(2) {
        let dx = window[1] - window[0];
        let mid = (window[0] + window[1]) / 2.0;
        let fa = cdf_at(&a_pairs, mid);
        let fb = cdf_at(&b_pairs, mid);
        w1 += (fa - fb).abs() * dx;
    }
    w1
}

fn cdf_at(sorted_pairs: &[(&f64, &f64)], x: f64) -> f64 {
    sorted_pairs
        .iter()
        .filter(|(xi, _)| **xi <= x)
        .map(|(_, p)| **p)
        .sum()
}

/// Entropic optimal transport. Iteration stops when the plan's marginals are
/// within `tol`, or after `max_iter`: check [`marginal_error`] to know which.
/// The plan is all NaN for unusable input, including a `reg` so small that the
/// kernel underflows.
pub fn sinkhorn(
    a: &DVector<f64>,
    b: &DVector<f64>,
    cost: &DMatrix<f64>,
    reg: f64,
    max_iter: usize,
    tol: f64,
) -> (DMatrix<f64>, DVector<f64>, DVector<f64>) {
    let n = a.nrows();
    let m = b.nrows();
    let mut u = DVector::from_element(n, 1.0 / n as f64);
    let mut v = DVector::from_element(m, 1.0 / m as f64);
    let failed = |u: DVector<f64>, v: DVector<f64>| (DMatrix::from_element(n, m, f64::NAN), u, v);
    let mass = |x: &DVector<f64>| x.iter().all(|&p| p >= 0.0 && p.is_finite());
    if cost.nrows() != n || cost.ncols() != m || !(reg > 0.0) || !mass(a) || !mass(b) {
        return failed(u, v);
    }
    let k = cost.map(|c| (-c / reg).exp());
    let dead_row = (0..n).any(|i| a[i] > 0.0 && !(k.row(i).sum() > 0.0));
    let dead_column = (0..m).any(|j| b[j] > 0.0 && !(k.column(j).sum() > 0.0));
    if dead_row || dead_column || !k.iter().all(|x| x.is_finite()) {
        return failed(u, v);
    }
    let kt = k.transpose();
    for _ in 0..max_iter {
        let kv = &k * &v;
        for i in 0..n {
            u[i] = if kv[i] > 0.0 { a[i] / kv[i] } else { 0.0 };
        }
        let ktu = &kt * &u;
        for j in 0..m {
            v[j] = if ktu[j] > 0.0 { b[j] / ktu[j] } else { 0.0 };
        }
        // Columns now match; the rows say how far there is to go.
        let kv = &k * &v;
        let err: f64 = (0..n).map(|i| (u[i] * kv[i] - a[i]).abs()).sum();
        if err < tol {
            break;
        }
    }
    let plan = DMatrix::from_fn(n, m, |i, j| u[i] * k[(i, j)] * v[j]);
    (plan, u, v)
}

/// How far the row and column sums of `plan` are from `a` and `b` (sum of
/// absolute differences). NaN when the shapes differ.
pub fn marginal_error(plan: &DMatrix<f64>, a: &DVector<f64>, b: &DVector<f64>) -> f64 {
    if plan.nrows() != a.nrows() || plan.ncols() != b.nrows() {
        return f64::NAN;
    }
    let rows: f64 = (0..a.nrows())
        .map(|i| (plan.row(i).sum() - a[i]).abs())
        .sum();
    let columns: f64 = (0..b.nrows())
        .map(|j| (plan.column(j).sum() - b[j]).abs())
        .sum();
    rows + columns
}

pub fn kl_divergence(p: &DVector<f64>, q: &DVector<f64>) -> f64 {
    if p.nrows() != q.nrows() {
        return f64::NAN;
    }
    // Infinite when q gives no mass where p does.
    p.iter()
        .zip(q.iter())
        .filter(|(&pi, _)| pi != 0.0)
        .map(|(&pi, &qi)| pi * (pi / qi).ln())
        .sum()
}

pub fn js_divergence(p: &DVector<f64>, q: &DVector<f64>) -> f64 {
    if p.nrows() != q.nrows() {
        return f64::NAN;
    }
    let m = (p + q).scale(0.5);
    0.5 * kl_divergence(p, &m) + 0.5 * kl_divergence(q, &m)
}

pub fn wasserstein_gradient_step(
    positions: &mut [f64],
    target: &DiscreteDistribution,
    step_size: f64,
) {
    let n = positions.len();
    positions.sort_by(|a, b| a.total_cmp(b));
    for i in 0..n {
        let quantile = (i as f64 + 0.5) / n as f64;
        let target_val = quantile_function(target, quantile);
        positions[i] += step_size * (target_val - positions[i]);
    }
}

pub fn quantile_function(dist: &DiscreteDistribution, q: f64) -> f64 {
    let mut pairs: Vec<_> = dist.support.iter().zip(dist.probabilities.iter()).collect();
    if pairs.is_empty() || !q.is_finite() || pairs.iter().any(|(_, p)| !p.is_finite()) {
        return f64::NAN;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(b.0));
    let mut cumsum = 0.0;
    let mut last = f64::NAN;
    for (&x, &p) in &pairs {
        if p > 0.0 {
            cumsum += p;
            last = x;
            if cumsum >= q {
                return x;
            }
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_discrete_distribution_normalized() {
        let d = DiscreteDistribution::normalized(vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0]);
        let sum: f64 = d.probabilities.iter().sum();
        assert_relative_eq!(sum, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_discrete_distribution_mean() {
        let d = DiscreteDistribution::normalized(vec![0.0, 1.0], vec![1.0, 1.0]);
        assert_relative_eq!(d.mean(), 0.5, epsilon = 1e-10);
    }

    #[test]
    fn test_discrete_distribution_variance() {
        let d = DiscreteDistribution::normalized(vec![0.0, 2.0], vec![1.0, 1.0]);
        assert_relative_eq!(d.variance(), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_entropy() {
        let d = DiscreteDistribution::normalized(vec![0.0, 1.0], vec![1.0, 1.0]);
        assert_relative_eq!(d.entropy(), 2.0_f64.ln(), epsilon = 1e-10);
    }

    #[test]
    fn test_wasserstein_1d_positive() {
        let a = DiscreteDistribution::normalized(vec![0.0, 1.0], vec![1.0, 1.0]);
        let b = DiscreteDistribution::normalized(vec![1.0, 2.0], vec![1.0, 1.0]);
        let w1 = wasserstein_1d(&a, &b);
        assert!(w1 > 0.0);
    }

    #[test]
    fn test_wasserstein_same() {
        let a = DiscreteDistribution::normalized(vec![0.0, 1.0], vec![1.0, 1.0]);
        let w1 = wasserstein_1d(&a, &a);
        assert_relative_eq!(w1, 0.0, epsilon = 0.1);
    }

    #[test]
    fn test_sinkhorn() {
        let a = DVector::from_vec(vec![0.5, 0.5]);
        let b = DVector::from_vec(vec![0.5, 0.5]);
        let cost = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        let (plan, _, _) = sinkhorn(&a, &b, &cost, 0.1, 100, 1e-6);
        assert_eq!(plan.nrows(), 2);
    }

    #[test]
    fn test_kl_divergence_same() {
        let p = DVector::from_vec(vec![0.5, 0.5]);
        let kl = kl_divergence(&p, &p);
        assert_relative_eq!(kl, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_kl_divergence_positive() {
        let p = DVector::from_vec(vec![1.0, 0.0]);
        let q = DVector::from_vec(vec![0.5, 0.5]);
        let kl = kl_divergence(&p, &q);
        assert!(kl >= 0.0);
    }

    #[test]
    fn test_js_symmetry() {
        let p = DVector::from_vec(vec![0.8, 0.2]);
        let q = DVector::from_vec(vec![0.3, 0.7]);
        let js_pq = js_divergence(&p, &q);
        let js_qp = js_divergence(&q, &p);
        assert_relative_eq!(js_pq, js_qp, epsilon = 1e-10);
    }

    #[test]
    fn test_quantile_function() {
        let d = DiscreteDistribution::normalized(vec![0.0, 1.0, 2.0], vec![1.0, 1.0, 1.0]);
        let q25 = quantile_function(&d, 0.25);
        assert!(q25 >= 0.0);
    }

    #[test]
    fn test_wasserstein_gradient_step() {
        let mut positions = vec![0.0, 0.1, 0.2];
        let target = DiscreteDistribution::normalized(vec![5.0, 6.0, 7.0], vec![1.0, 1.0, 1.0]);
        wasserstein_gradient_step(&mut positions, &target, 0.5);
        assert!(positions[0] > 0.0);
    }
}

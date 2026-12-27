use lau_diffusion_agents::agent_diffusion::*;
use lau_diffusion_agents::anisotropic::*;
use lau_diffusion_agents::brownian::*;
use lau_diffusion_agents::fokker_planck::*;
use lau_diffusion_agents::fractional::*;
use lau_diffusion_agents::heat_kernel::*;
use lau_diffusion_agents::reaction_diffusion::*;
use lau_diffusion_agents::spectral_diffusion::*;
use lau_diffusion_agents::transport_diffusion::*;
use nalgebra::{DMatrix, DVector};

fn close(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} is not within {tol} of {b}");
}

#[test]
fn brownian_increments_are_gaussian() {
    let cfg = BrownianConfig {
        dimension: 1,
        dt: 1.0,
        sigma: 1.0,
        drift: 0.0,
    };
    let p = BrownianPath::simulate(&cfg, 100_000);
    close(p.quadratic_variation() / 100_000.0, 1.0, 0.05);
    // A uniform draw never goes past 2.5 standard deviations.
    assert!(p.steps.iter().any(|s| s.increment[0].abs() > 2.5));
}

/// The sample characteristic function against exp(-|s t|^a (1 - i b sign(t) w)).
#[test]
fn stable_samples_match_their_characteristic_function() {
    for (alpha, beta) in [(2.0, 0.0), (1.0, 0.0), (1.5, 0.5), (0.7, -0.3), (1.0, 0.8)] {
        let p = StableParams {
            alpha,
            beta,
            scale: 1.3,
            location: 0.4,
        };
        let n = 200_000;
        let xs = stable_samples(&p, n);
        for t in [0.3, 1.0] {
            let re: f64 = xs.iter().map(|x| (t * x).cos()).sum::<f64>() / n as f64;
            let im: f64 = xs.iter().map(|x| (t * x).sin()).sum::<f64>() / n as f64;
            let c = 1.3 * t;
            let w = if alpha == 1.0 {
                -2.0 / std::f64::consts::PI * f64::ln(t)
            } else {
                (std::f64::consts::FRAC_PI_2 * alpha).tan()
            };
            let mag = (-c.powf(alpha)).exp();
            let phase = 0.4 * t + c.powf(alpha) * beta * w;
            close(re, mag * phase.cos(), 0.015);
            close(im, mag * phase.sin(), 0.015);
            let f = stable_characteristic_function(t, &p);
            close(f.re, mag * phase.cos(), 1e-12);
            close(f.im, mag * phase.sin(), 1e-12);
        }
    }
}

#[test]
fn fractional_order_two_is_the_heat_equation() {
    let u = FractionalDiffusion1D::new(5, 2.0).solve(&[0.0, 0.0, 1.0, 0.0, 0.0], 1.0, 0.1, 1);
    for (a, b) in u.iter().zip([0.0, 0.1, 0.8, 0.1, 0.0]) {
        close(*a, b, 1e-9);
    }
    let u = FractionalDiffusion1D::new(5, 1.2).solve(&[0.0, 0.0, 1.0, 0.0, 0.0], 1.0, 0.1, 3);
    close(u[1], u[3], 1e-12);
}

#[test]
fn anomalous_exponent_ignores_time_zero() {
    let msd: Vec<f64> = (0..20).map(|i| (i as f64 * 0.5).powi(2)).collect();
    close(anomalous_exponent(&msd, 0.5), 2.0, 1e-9);
}

#[test]
fn constant_tensor_diffuses_a_spike() {
    let s = AnisotropicDiffusion2D::new(5, 5, 1.0, 1.0);
    let mut u = vec![0.0; 25];
    u[12] = 1.0;
    let (one, zero) = (vec![1.0; 25], vec![0.0; 25]);
    close(s.step_tensor(&u, &one, &zero, &one, 0.1)[12], 0.6, 1e-12);
}

#[test]
fn perona_malik_keeps_the_total() {
    let s = AnisotropicDiffusion2D::new(7, 7, 1.0, 1.0);
    let mut u = vec![0.0; 49];
    u[24] = 1.0;
    u[23] = 0.4;
    close(s.step_perona_malik(&u, 0.1, 0.5).iter().sum(), 1.4, 1e-12);
}

#[test]
fn default_gray_scott_stays_bounded() {
    let mut g = GrayScott::new(ReactionDiffusionParams::default(), 24);
    g.seed_center(3, 0.5, 0.25);
    g.evolve(500);
    assert!(g.u.iter().chain(&g.v).all(|x| (-0.01..1.5).contains(x)));
}

#[test]
fn heat_series_with_many_terms_and_long_times() {
    let l = DMatrix::from_row_slice(2, 2, &[1.0, -1.0, -1.0, 1.0]);
    let k = graph_heat_kernel(&l, 40.0, 30);
    close(k[(0, 0)], 0.5, 1e-9);
    close(
        graph_heat_kernel(&l, 1.0, 400)[(0, 1)],
        0.5 * (1.0 - (-2.0f64).exp()),
        1e-9,
    );
}

#[test]
fn truncated_spectral_kernel_keeps_the_slowest_modes() {
    let m = DMatrix::from_diagonal(&DVector::from_vec(vec![5.0, 0.0, 3.0]));
    let d = SpectralDecomposition::decompose(&m).unwrap();
    close(
        heat_kernel_spectral(&d.eigenvalues, &d.eigenvectors, 1.0, 1, 1, 1),
        1.0,
        1e-9,
    );
}

#[test]
fn matrices_that_cannot_be_decomposed_are_errors() {
    let m = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 0.0, 0.0]);
    assert!(SpectralDecomposition::decompose(&m).is_err());
}

#[test]
fn sinkhorn_stops_when_the_marginals_match() {
    let a = DVector::from_vec(vec![0.3, 0.7]);
    let b = DVector::from_vec(vec![0.6, 0.4]);
    let c = DMatrix::from_row_slice(2, 2, &[0.0, 1.0, 1.0, 0.0]);
    let t = std::time::Instant::now();
    let (plan, _, _) = sinkhorn(&a, &b, &c, 0.5, 20_000_000, 1e-9);
    assert!(t.elapsed().as_secs() < 2);
    close(plan.row(0).sum(), 0.3, 1e-8);
}

#[test]
fn bad_distributions_are_rejected() {
    assert!(DiscreteDistribution::new(vec![0.0], vec![f64::NAN]).is_err());
    assert!(DiscreteDistribution::new(vec![0.0, 1.0], vec![2.0, -1.0]).is_err());
    assert!(DiscreteDistribution::new(vec![0.0], vec![0.5, 0.5]).is_err());
    let p = DVector::from_vec(vec![1.0, 0.0]);
    let q = DVector::from_vec(vec![0.0, 1.0]);
    assert_eq!(kl_divergence(&p, &q), f64::INFINITY);
}

#[test]
fn histogram_does_not_count_agents_below_the_range() {
    let mut a = AgentDiffusion::new(AgentDiffusionConfig {
        n_agents: 2,
        ..Default::default()
    });
    a.state.positions = vec![vec![-9.0, 0.0], vec![0.5, 0.0]];
    let d = a.position_distribution(0, 2, (0.0, 1.0));
    assert_eq!(d.probabilities, vec![0.0, 1.0]);
}

#[test]
fn fokker_planck_refuses_an_unstable_step() {
    let f = FokkerPlanck1D::new(11, 0.0, 1.0);
    let mut p = vec![0.0; 11];
    p[5] = 1.0;
    let out = f.evolve(&p, |_| 0.0, |_| 100.0, 0.004, 5);
    assert!(out.iter().all(|x| x.is_nan()));
}

#[test]
fn bad_input_does_not_panic_or_loop() {
    assert!(reflecting_brownian(0.0, 1.0, 1.0, 3, 1.0, 1.0).is_empty());
    let far = reflecting_brownian(1e18, 1.0, 1.0, 3, 0.0, 1.0);
    assert!(far.iter().skip(1).all(|p| (0.0..=1.0).contains(&p.1)));
    assert!(heat_equation_1d(&[1.0], 1.0, 1.0, 0.1, 1)[0].is_nan());
    assert!(heat_kernel_circle(1.0, 0.0, 0.0, 1.0, usize::MAX).is_nan());
    assert!(probability_current(&[1.0], &[1.0], &[1.0], 0.1)[0].is_nan());
    GrayScott::new(ReactionDiffusionParams::default(), 4).seed_center(100, 0.5, 0.2);
    let mut a = AgentDiffusion::new(AgentDiffusionConfig {
        dt: 0.0,
        ..Default::default()
    });
    a.run_brownian();
    assert!(a.heat_kernel(0, 1000, 1.0).is_nan());
    let empty = DiscreteDistribution::normalized(vec![], vec![]);
    assert!(quantile_function(&empty, 0.5).is_nan());
    assert_eq!(spectral_gap(&[f64::NAN, 1.0]), None);
}

#[test]
fn agents_at_the_edges_do_not_panic() {
    let config = AgentDiffusionConfig {
        n_agents: 2,
        ..Default::default()
    };
    let a = AgentDiffusion::new(config.clone());
    assert!(a.position_distribution(0, 0, (0.0, 1.0)).support.is_empty());
    let wide = AgentDiffusion::new_random(config.clone(), f64::MAX);
    assert!(wide.state.positions.iter().flatten().all(|x| x.is_finite()));
    let none = AgentDiffusion::new(AgentDiffusionConfig {
        dimension: usize::MAX,
        ..config.clone()
    });
    assert!(none.mean_position().len() <= lau_diffusion_agents::MAX_ELEMENTS);
    let lone = AgentDiffusion::new(AgentDiffusionConfig {
        n_agents: 0,
        ..config
    });
    assert!(lone.mean_position().iter().all(|x| x.is_nan()));
    assert!(lone.covariance_tensor().mean_diffusivity().is_nan());
}

#[test]
fn graph_heat_kernel_at_very_long_times() {
    let l = DMatrix::from_row_slice(3, 3, &[1.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 1.0]);
    for t in [1e6, 1e12, 1e18, 1e300] {
        let k = graph_heat_kernel(&l, t, 30);
        for v in k.iter() {
            assert!(v.is_nan() || (v - 1.0 / 3.0).abs() < 1e-3, "t={t}: {v}");
        }
    }
}

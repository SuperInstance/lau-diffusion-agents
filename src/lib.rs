//! Invalid or oversize input gives NaN values, an empty result or an error,
//! as each item says, instead of a panic.

// `!(x > 0.0)` is used on purpose: it also catches NaN.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::needless_range_loop)]

/// Largest number of values one call allocates.
pub const MAX_ELEMENTS: usize = 10_000_000;

fn normal() -> f64 {
    rand::Rng::sample(&mut rand::thread_rng(), rand_distr::StandardNormal)
}

fn fits(a: usize, b: usize) -> bool {
    a.checked_mul(b).is_some_and(|n| n <= MAX_ELEMENTS)
}

pub mod agent_diffusion;
pub mod anisotropic;
pub mod brownian;
pub mod fokker_planck;
pub mod fractional;
pub mod heat_kernel;
pub mod langevin;
pub mod reaction_diffusion;
pub mod spectral_diffusion;
pub mod transport_diffusion;

pub use agent_diffusion::AgentDiffusion;
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

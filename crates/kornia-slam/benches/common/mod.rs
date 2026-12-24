//! Noise and motions for the benches of the range path.

use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_sensors::wheel::PlanarMotion;

/// Standard normal numbers, the same ones every run.
pub struct Gauss(pub u64);

impl Gauss {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn sample(&mut self) -> f64 {
        let r = (-2.0 * self.uniform().ln()).sqrt();
        r * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// A step along the body and a turn, with 1 mm and 1 mrad of noise.
pub fn motion(along: f64, turn: f64) -> PlanarMotion {
    PlanarMotion {
        delta: [along, 0.0, turn],
        covariance: Mat3F64::from_diagonal(Vec3F64::new(1e-6, 1e-6, 1e-6)),
    }
}

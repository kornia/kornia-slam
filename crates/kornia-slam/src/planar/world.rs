//! A simulated floor of straight walls, for the tests.

use kornia_algebra::{Mat3F64, Vec3F64};
use kornia_sensors::wheel::PlanarMotion;

use super::PlanarScan;

const BEAMS: usize = 360;
const MAX_RANGE: f64 = 12.0;

/// Standard normal samples from a fixed seed.
pub(crate) struct Normal(pub u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn next(&mut self) -> f64 {
        let radius = (-2.0 * self.uniform().ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

/// Walls, each from one point to another.
#[derive(Clone, Default)]
pub(crate) struct World(pub Vec<[[f64; 2]; 2]>);

impl World {
    /// The walls of a box from `low` to `high`.
    pub fn with_box(mut self, low: [f64; 2], high: [f64; 2]) -> Self {
        let corners = [low, [high[0], low[1]], high, [low[0], high[1]]];
        for i in 0..4 {
            self.0.push([corners[i], corners[(i + 1) % 4]]);
        }
        self
    }

    pub fn with_wall(mut self, from: [f64; 2], to: [f64; 2]) -> Self {
        self.0.push([from, to]);
        self
    }

    /// Range from `origin` along the angle `beam`, `None` past the reach.
    fn range(&self, origin: [f64; 2], beam: f64) -> Option<f64> {
        let (dy, dx) = beam.sin_cos();
        let hit = |[a, b]: &[[f64; 2]; 2]| {
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let (ox, oy) = (a[0] - origin[0], a[1] - origin[1]);
            let cross = dx * ey - dy * ex;
            let range = (ox * ey - oy * ex) / cross;
            let along = (ox * dy - oy * dx) / cross;
            (range > 0.0 && (0.0..=1.0).contains(&along)).then_some(range)
        };
        self.0
            .iter()
            .filter_map(hit)
            .min_by(f64::total_cmp)
            .filter(|range| *range < MAX_RANGE)
    }

    /// Scan by a laser at `(x, y, yaw)` with a range noise of `sigma` metres.
    pub fn scan(
        &self,
        [x, y, yaw]: [f64; 3],
        time: f64,
        sigma: f64,
        noise: &mut Normal,
    ) -> PlanarScan {
        let points = (0..BEAMS)
            .filter_map(|i| {
                let beam = (i as f64 - 180.0).to_radians();
                let range = self.range([x, y], yaw + beam)? + sigma * noise.next();
                Some([range * beam.cos(), range * beam.sin()])
            })
            .collect();
        PlanarScan::new(time, points, BEAMS)
    }
}

/// A motion with standard deviations of `metres` and `radians`.
pub(crate) fn motion(delta: [f64; 3], metres: f64, radians: f64) -> PlanarMotion {
    PlanarMotion {
        delta,
        covariance: Mat3F64::from_diagonal(Vec3F64::new(
            metres.powi(2),
            metres.powi(2),
            radians.powi(2),
        )),
    }
}

/// Steps of at most `step` metres and `turn` radians along straight lines
/// through `corners`, turning on the spot in each.
pub(crate) fn steps_along(corners: &[[f64; 2]], step: f64, turn: f64) -> Vec<[f64; 3]> {
    let mut yaw = 0.0;
    let mut steps = Vec::new();
    for pair in corners.windows(2) {
        let (dx, dy) = (pair[1][0] - pair[0][0], pair[1][1] - pair[0][1]);
        let mut left: f64 = dy.atan2(dx) - yaw;
        left = left.sin().atan2(left.cos());
        yaw += left;
        let n = (left.abs() / turn).ceil();
        steps.extend((0..n as usize).map(|_| [0.0, 0.0, left / n]));
        let n = (dx.hypot(dy) / step).ceil();
        steps.extend((0..n as usize).map(|_| [dx.hypot(dy) / n, 0.0, 0.0]));
    }
    steps
}

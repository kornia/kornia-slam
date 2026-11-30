//! The gauge prior of the offline solve: per connected component, its
//! earliest keyframe's position and yaw held at the start. A component with
//! no IMU edge has roll and pitch unobserved too, and without a depth row or
//! a landmark seen at one keyframe across a known baseline its scale as well; those get prior
//! rows of their own. The anchors are rebuilt when an outlier stage drops
//! observations, so what a component holds follows its active rows.

use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};

use super::problem::{Problem, State};

/// Sigmas of the gauge prior: position (m), rotation about each held axis
/// (rad), and the scale distance (m).
const GAUGE_POSITION_SIGMA: f64 = 1e-3;
const GAUGE_ROTATION_SIGMA: f64 = 1e-4;
const GAUGE_SCALE_SIGMA: f64 = 1e-3;
/// Shortest anchor-to-keyframe distance (m) a scale row holds; below it the
/// component has no extent to fix.
const MIN_SCALE_DISTANCE: f64 = 1e-6;

/// A whitened residual and its derivative over one keyframe's `[ρ ω]`.
pub(super) type GaugeRow = (f64, [f64; 6]);

/// The first keyframe of a connected component and its starting pose.
pub(super) struct GaugeAnchor {
    keyframe: usize,
    position: Vec3F64,
    rotation_bw: Mat3F64,
    /// No IMU edge: roll and pitch are held too.
    full_rotation: bool,
    /// No IMU edge and no metric rows (depth, or a landmark seen at one keyframe
    /// by two cameras across a baseline):
    /// the keyframe farthest from the anchor and its starting distance (m),
    /// which a scale row holds.
    scale: Option<(usize, f64)>,
}

#[cfg(test)]
impl GaugeAnchor {
    pub(super) fn holds_full_rotation(&self) -> bool {
        self.full_rotation
    }

    pub(super) fn holds_scale(&self) -> bool {
        self.scale.is_some()
    }
}

fn root(parent: &mut [usize], mut k: usize) -> usize {
    while parent[k] != k {
        parent[k] = parent[parent[k]];
        k = parent[k];
    }
    k
}

/// What one component holds besides its anchor.
#[derive(Clone, Copy, Default)]
struct Component {
    inertial: bool,
    /// A depth row, or one landmark seen at one keyframe by two cameras with
    /// distinct centres (active rows): either fixes metric scale. A keyframe
    /// seen through one centre `c` does not: scaling the landmarks by `s` and
    /// moving the keyframe so `c' = s c` keeps its pixels, so centres apart
    /// only across keyframes leave scale free.
    metric: bool,
}

impl Problem<'_> {
    /// The gauge anchor of every connected component: keyframes joined by an
    /// IMU edge or a shared landmark.
    pub(super) fn gauge_anchors(
        &self,
        imu_pairs: &[(usize, usize)],
        observers: &[Vec<usize>],
        state: &State,
    ) -> Vec<GaugeAnchor> {
        let n = state.keyframes.len();
        let mut parent: Vec<usize> = (0..n).collect();
        let pairs = imu_pairs.iter().copied().chain(
            observers
                .iter()
                .flat_map(|kfs| kfs.windows(2).map(|w| (w[0], w[1]))),
        );
        for (a, b) in pairs {
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            // The earlier keyframe stays the root, so it anchors the component.
            parent[ra.max(rb)] = ra.min(rb);
        }
        let mut components = vec![Component::default(); n];
        for &(a, _) in imu_pairs {
            components[root(&mut parent, a)].inertial = true;
        }
        for k in self.metric_keyframes() {
            components[root(&mut parent, k)].metric = true;
        }
        let position = |k: usize| state.keyframes[k].pose_bw.inverse().translation;
        let mut farthest: Vec<Option<(usize, f64)>> = vec![None; n];
        for k in 0..n {
            let r = root(&mut parent, k);
            let distance = (position(k) - position(r)).length();
            if farthest[r].is_none_or(|(_, d)| distance > d) {
                farthest[r] = Some((k, distance));
            }
        }
        (0..n)
            .filter(|&k| root(&mut parent, k) == k)
            .map(|k| {
                let pose = &state.keyframes[k].pose_bw;
                let component = components[k];
                let scale = farthest[k].filter(|&(_, d)| {
                    !component.inertial && !component.metric && d >= MIN_SCALE_DISTANCE
                });
                GaugeAnchor {
                    keyframe: k,
                    position: pose.inverse().translation,
                    rotation_bw: pose.rotation,
                    full_rotation: !component.inertial,
                    scale,
                }
            })
            .collect()
    }

    /// Keyframes with an active depth row, or with one landmark seen through
    /// two distinct camera centres: what fixes a component's metric scale.
    fn metric_keyframes(&self) -> Vec<usize> {
        let mut metric = Vec::new();
        let mut seen: Vec<(usize, Vec3F64)> = Vec::new();
        for observations in &self.by_landmark {
            seen.clear();
            for &o in observations {
                let Some(obs) = self.observations.get(o).filter(|_| self.is_active(o)) else {
                    continue;
                };
                if obs.depth.is_some() {
                    metric.push(obs.keyframe);
                }
                if let Some(camera) = self.cameras.get(obs.camera) {
                    seen.push((obs.keyframe, camera.centre));
                }
            }
            // By keyframe, so two centres at one keyframe sit side by side;
            // linear after the sort, as this runs before the pattern's caps.
            seen.sort_by_key(|&(k, _)| k);
            metric.extend(
                seen.windows(2)
                    .filter(|w| w[0].0 == w[1].0 && w[0].1 != w[1].1)
                    .map(|w| w[0].0),
            );
        }
        metric
    }

    /// The gauge prior rows of `anchor` at `state`, grouped by the keyframe
    /// they read. Under `T_bw · Exp([ρ; ω])` the body position moves by
    /// `-ρ + [t_wb]× ω` and the attitude by a world-frame `ω`, whose yaw is
    /// its component along gravity.
    pub(super) fn gauge_rows(
        &self,
        anchor: &GaugeAnchor,
        state: &State,
    ) -> Vec<(usize, Vec<GaugeRow>)> {
        let pose = &state.keyframes[anchor.keyframe].pose_bw;
        let t = pose.inverse().translation;
        let dp = (t - anchor.position) * (1.0 / GAUGE_POSITION_SIGMA);
        let w = 1.0 / GAUGE_POSITION_SIGMA;
        let mut rows = vec![
            (dp.x, [-w, 0.0, 0.0, 0.0, -t.z * w, t.y * w]),
            (dp.y, [0.0, -w, 0.0, t.z * w, 0.0, -t.x * w]),
            (dp.z, [0.0, 0.0, -w, -t.y * w, t.x * w, 0.0]),
        ];
        let phi = SO3F64::from_matrix(&(anchor.rotation_bw.transpose() * pose.rotation)).log();
        let wr = 1.0 / GAUGE_ROTATION_SIGMA;
        // `Log(R₀ᵀ R Exp(ω)) ≈ φ + J_r⁻¹(φ) ω`, so an axis `a` reads
        // `J_r⁻ᵀ(φ) a`: off a tilted start, `a` alone is wrong by about `½|φ|`.
        let j_inv_t = SO3F64::right_jacobian(phi).inverse().transpose();
        let axes = if anchor.full_rotation {
            vec![
                Vec3F64::new(1.0, 0.0, 0.0),
                Vec3F64::new(0.0, 1.0, 0.0),
                Vec3F64::new(0.0, 0.0, 1.0),
            ]
        } else {
            vec![self.gravity.normalize()]
        };
        for axis in axes {
            let row = j_inv_t * axis;
            rows.push((
                axis.dot(phi) * wr,
                [0.0, 0.0, 0.0, row.x * wr, row.y * wr, row.z * wr],
            ));
        }
        let mut grouped = vec![(anchor.keyframe, rows)];
        if let Some(row) = anchor
            .scale
            .map(|scale| self.scale_row(anchor, scale, state))
        {
            grouped.push(row);
        }
        grouped
    }

    /// The distance from the anchor's start position to keyframe `k`, held at
    /// `distance`: the anchor's position row already holds the anchor, so the
    /// row reads `k` alone.
    fn scale_row(
        &self,
        anchor: &GaugeAnchor,
        (k, distance): (usize, f64),
        state: &State,
    ) -> (usize, Vec<GaugeRow>) {
        let t = state.keyframes[k].pose_bw.inverse().translation;
        let offset = t - anchor.position;
        let length = offset.length();
        let u = offset * (1.0 / length.max(MIN_SCALE_DISTANCE));
        let w = 1.0 / GAUGE_SCALE_SIGMA;
        // `∂t/∂ρ = -I`, `∂t/∂ω = [t]×`, and `uᵀ [t]× = (u × t)ᵀ`.
        let omega = u.cross(t) * w;
        (
            k,
            vec![(
                (length - distance) * w,
                [-u.x * w, -u.y * w, -u.z * w, omega.x, omega.y, omega.z],
            )],
        )
    }

    pub(super) fn gauge_cost(&self, anchors: &[GaugeAnchor], state: &State) -> f64 {
        anchors
            .iter()
            .flat_map(|anchor| self.gauge_rows(anchor, state))
            .flat_map(|(_, rows)| rows)
            .map(|(r, _)| 0.5 * r * r)
            .sum()
    }
}

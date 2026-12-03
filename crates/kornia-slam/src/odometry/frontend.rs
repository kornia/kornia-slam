//! Two-camera KLT for the window: temporal tracks in both cameras with a
//! 0.2 px round trip, and each camera's own tracks linked into the other.
//! A rectified pair refills camera 0 only and gates links by row (Basalt
//! `frame_to_frame_optical_flow.h:161-386`); a general rig refills both
//! cameras in turn and gates links by the epipolar plane of their bearings.

use std::collections::BTreeMap;

use kornia_3d::camera::CameraModel;
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, Vec2F64, Vec3F64};
use kornia_image::Image;

use super::OdometryError;
use super::config::VioTuning;
use super::derotate::{DerotatedView, needs_derotation};
use super::rig_refine::{Candidate, MIN_CANDIDATES, Refined, refine_rotation};
use super::window::{Observation, StereoView};
use crate::tracking::TrackingTimings;
use crate::tracking::flow_config::{ForwardBackward, GyroGuess, KltRetry, TrackRefill};
use crate::tracking::flow_pool::FlowPoolError;
use crate::tracking::flow_tracker::{
    FlowStepInput, RefillCameras, RigFlow, RigFlowCamera, RigFlowSettings,
};
use crate::tracking::optical_flow::{FlowSurvivor, TrackSet};

/// Tallies of the frontend since it started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct FrontendCounts {
    pub stereo_links: u64,
    /// New links whose KLT failed from every start.
    pub link_flow_failures: u64,
    /// New links that tracked but failed the gate from every start.
    pub link_gate_rejects: u64,
    pub fb_rejects: u64,
    /// Gate rejects of new links and of linked tracks after each step.
    pub row_gate_rejects: u64,
    /// Tracks the forward solve or the survivor filter dropped (the 60 px
    /// movement cap among them).
    pub flow_failures: u64,
}

/// How a track is linked into the other camera and the link checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CrossLink {
    /// A rectified pair: camera 0 links into camera 1 from its own pixel,
    /// kept within `row_gate_fy_fraction · fy` of the row.
    RowGate,
    /// Any rig: each camera links into the other from the bearing projected
    /// at a few inverse distances, kept within `row_gate_fy_fraction` rad of
    /// the epipolar plane with both rays in front.
    Epipolar,
}

/// Inverse distances (1/m) a link's start pixel is projected at.
pub(crate) const LINK_START_INVERSE_DISTANCES: [f64; 3] = [0.0, 0.5, 2.0];

const EPIPOLAR_BINS: usize = 500;

/// Camera 1's rotation refine of a derotated rig (S7 L3): collecting the
/// first tracked link candidates, then its outcome.
enum RigRefine {
    Off,
    Collecting(Vec<Candidate>),
    Done(Option<Refined>, bool),
}

/// The cross-camera link's geometry and gate.
struct LinkGate {
    link: CrossLink,
    views: [StereoView; 2],
    row_gate_px: f64,
    /// The epipolar gate, rad.
    epipolar_gate: f64,
}

pub(crate) struct FlowFrontend {
    flow: RigFlow,
    tracks: TrackSet,
    gate: LinkGate,
    /// The LK window when camera 1 is linked through its derotated view.
    derotate: Option<usize>,
    derotated: Option<DerotatedView>,
    rig_refine: RigRefine,
    /// Tracked link candidates per 0.1 mrad of epipolar residual; the last
    /// bin holds every one from [`EPIPOLAR_BINS`]` / 10` mrad up.
    epipolar_residuals: Vec<u64>,
    /// The landmark (own track) of each linked track.
    links: BTreeMap<u64, u64>,
    /// Largest stereo disparity a landmark may have, `fx · b · ρ_max`, px.
    max_disparity_px: f32,
    frame_idx: u64,
    timings: TrackingTimings,
    observations: Vec<Observation>,
    counts: FrontendCounts,
}

/// The flow settings of Basalt's frame-to-frame optical flow.
pub(crate) fn settings(tuning: &VioTuning, corners: usize, link: CrossLink) -> RigFlowSettings {
    let default = kornia_imgproc::optical_flow_pyr_lk::PyrLKParams::default();
    let search = (tuning.klt_levels, tuning.klt_iterations);
    RigFlowSettings {
        threads: 1,
        window: tuning.klt_window,
        predicted: search,
        unpredicted: search,
        epsilon: default.epsilon,
        retry: KltRetry::Off,
        forward_backward: ForwardBackward::Enabled {
            max_round_trip_px: tuning.max_round_trip_px,
            max_iter: tuning.klt_iterations,
            every_n_frames: 1,
        },
        refill: TrackRefill::Enabled {
            per_camera: corners,
            min_spacing_px: tuning.corner_spacing_px,
            refill_below: 1.0,
            border_px: 10,
        },
        gyro_guess: GyroGuess::RotatedRay,
        refill_cameras: match link {
            CrossLink::RowGate => RefillCameras::PrimaryOnly,
            CrossLink::Epipolar => RefillCameras::RoundRobin,
        },
    }
}

impl FlowFrontend {
    pub(crate) fn new(
        tuning: &VioTuning,
        cameras: &[StereoView; 2],
        corners: usize,
        link: CrossLink,
    ) -> Result<Self, FlowPoolError> {
        let flow = RigFlow::new(
            settings(tuning, corners, link),
            vec![
                RigFlowCamera {
                    camera: cameras[0].camera.pinhole(),
                    camera_from_primary: None,
                },
                RigFlowCamera {
                    camera: cameras[1].camera.pinhole(),
                    camera_from_primary: Some(cameras[1].camera_from_primary),
                },
            ],
        )?;
        Ok(Self {
            flow,
            tracks: TrackSet::with_flow_threads(1, 2).with_monotonic_ids(),
            gate: LinkGate {
                link,
                views: cameras.clone(),
                row_gate_px: tuning.row_gate_fy_fraction * cameras[0].camera.pinhole().fy,
                epipolar_gate: tuning.row_gate_fy_fraction,
            },
            derotate: (link == CrossLink::Epipolar && needs_derotation(cameras, tuning.klt_window))
                .then_some(tuning.klt_window),
            derotated: None,
            rig_refine: if link == CrossLink::Epipolar
                && needs_derotation(cameras, tuning.klt_window)
            {
                RigRefine::Collecting(Vec::with_capacity(MIN_CANDIDATES))
            } else {
                RigRefine::Off
            },
            epipolar_residuals: vec![0; EPIPOLAR_BINS + 1],
            links: BTreeMap::new(),
            max_disparity_px: (cameras[0].camera.pinhole().fx
                * cameras[1].camera_from_primary.translation.length()
                * tuning.max_inverse_distance) as f32,
            frame_idx: 0,
            timings: TrackingTimings::default(),
            observations: Vec::new(),
            counts: FrontendCounts::default(),
        })
    }

    pub(crate) fn counts(&self) -> &FrontendCounts {
        &self.counts
    }

    /// Median |epipolar residual| of the tracked link candidates, mrad (upper
    /// edge of its 0.1 mrad bin); 0 before any.
    pub(crate) fn link_epipolar_median_mrad(&self) -> f64 {
        let total: u64 = self.epipolar_residuals.iter().sum();
        let mut seen = 0;
        for (bin, &n) in self.epipolar_residuals.iter().enumerate() {
            seen += n;
            if total > 0 && 2 * seen >= total {
                return (bin + 1) as f64 / 10.0;
            }
        }
        0.0
    }

    /// The refine of camera 1's rotation once it has run, and whether it was
    /// applied.
    pub(crate) fn rig_refine(&self) -> Option<(Option<Refined>, bool)> {
        match self.rig_refine {
            RigRefine::Done(refined, applied) => Some((refined, applied)),
            _ => None,
        }
    }

    /// `T_c1,c0` the links work with.
    pub(crate) fn camera_1_from_primary(&self) -> Pose3d {
        self.gate.views[1].camera_from_primary
    }

    /// Refines camera 1's rotation once enough candidates are in; applies it
    /// when the median off-plane residual falls to half the gate. Returns
    /// whether it was applied.
    pub(crate) fn refine_rig(&mut self) -> bool {
        let RigRefine::Collecting(candidates) = &self.rig_refine else {
            return false;
        };
        if candidates.len() < MIN_CANDIDATES {
            return false;
        }
        let refined = refine_rotation(candidates, self.gate.epipolar_gate);
        let applied = refined.is_some_and(|r| r.median_after <= self.gate.epipolar_gate / 2.0);
        if let (Some(r), true) = (refined, applied) {
            let one_from_zero = r.apply(&self.gate.other_from(0));
            self.gate.views[1].camera_from_primary =
                one_from_zero.compose(&self.gate.views[0].camera_from_primary);
            // Rebuilt with the new rotation on the next pair.
            self.derotated = None;
        }
        self.rig_refine = RigRefine::Done(refined, applied);
        applied
    }

    /// Whether camera 1 is linked through its derotated view.
    pub(crate) fn derotates(&self) -> bool {
        self.derotate.is_some()
    }

    /// Resamples `right` into the derotated view, built on the first pair
    /// or when the sizes change.
    fn prepare_derotated(
        &mut self,
        left: &Image<u8, 1>,
        right: &Image<u8, 1>,
        frame_idx: u64,
    ) -> Result<(), FlowPoolError> {
        let Some(window) = self.derotate else {
            return Ok(());
        };
        let sizes = [left.size(), right.size()];
        let view = match self.derotated.take() {
            Some(view) if view.sizes() == sizes => view,
            _ => DerotatedView::new(&self.gate.views, sizes, window)?,
        };
        let view = self.derotated.insert(view);
        view.prepare(
            right,
            frame_idx,
            self.flow.across_search(f32::INFINITY).max_level,
        )
    }

    /// Tracks the pair; `rotation` is the left camera's `R_cur_prev` from the
    /// gyro. Returns the frame's observations sorted by (camera, landmark),
    /// the landmark being the own track's id.
    pub(crate) fn process(
        &mut self,
        left: &Image<u8, 1>,
        right: &Image<u8, 1>,
        rotation: Option<Mat3F64>,
    ) -> Result<&[Observation], OdometryError> {
        let frame_idx = self.frame_idx;
        self.frame_idx += 1;
        if let Err(error) = self
            .flow
            .prepare(&[left, right], frame_idx, &mut self.timings)
            .and_then(|()| self.prepare_derotated(left, right, frame_idx))
        {
            // The next pair would track from itself: keep no association.
            self.tracks.clear();
            self.links.clear();
            return Err(error.into());
        }
        let mut spawned: Vec<(usize, [f32; 2])> = Vec::new();
        if !self.tracks.is_empty() {
            let input = FlowStepInput {
                frame_idx,
                pose_world_to_primary: None,
                primary_rotation: rotation,
            };
            let output = self.flow.step(&self.tracks, &input, &mut self.timings)?;
            self.counts.fb_rejects += output.counts.fb_rejects;
            self.counts.flow_failures += output
                .counts
                .tracks_tried
                .saturating_sub(output.survivors.len() as u64 + output.counts.fb_rejects);
            spawned.extend(output.spawned.iter().copied());
            let own: BTreeMap<u64, (usize, [f32; 2])> = output
                .survivors
                .iter()
                .zip(&output.cameras)
                .filter(|(s, _)| !self.links.contains_key(&s.track_id.as_u64()))
                .map(|(s, c)| (s.track_id.as_u64(), (*c, s.pixel)))
                .collect();
            let mut kept: Vec<FlowSurvivor> = Vec::with_capacity(output.survivors.len());
            for (survivor, camera) in output.survivors.iter().zip(&output.cameras) {
                let Some(landmark) = self.links.get(&survivor.track_id.as_u64()) else {
                    kept.push(*survivor);
                    continue;
                };
                let Some(&(own_camera, own_pixel)) = own.get(landmark) else {
                    continue;
                };
                if !self
                    .gate
                    .holds((own_camera, own_pixel), (*camera, survivor.pixel))
                {
                    self.counts.row_gate_rejects += 1;
                    continue;
                }
                kept.push(*survivor);
            }
            self.tracks.advance(kept)?;
            let alive: std::collections::BTreeSet<u64> = self
                .tracks
                .tracks()
                .iter()
                .map(|t| t.id().as_u64())
                .collect();
            self.links.retain(|linked, _| alive.contains(linked));
        } else {
            spawned.extend(self.flow.seed(0)?.iter().copied());
        }
        // Own tracks without a link (an earlier link failed) are linked
        // again with the new ones.
        let linked: std::collections::BTreeSet<u64> = self.links.values().copied().collect();
        let mut unlinked: Vec<(u64, usize, [f32; 2])> = self
            .tracks
            .tracks()
            .iter()
            .filter(|t| {
                let id = t.id().as_u64();
                !self.links.contains_key(&id) && !linked.contains(&id)
            })
            .map(|t| (t.id().as_u64(), t.camera(), t.pixel()))
            .collect();
        for (camera, pixel) in spawned {
            unlinked.push((self.tracks.spawn_on(pixel, camera).as_u64(), camera, pixel));
        }
        for (own_id, camera, pixel) in unlinked {
            if self.gate.link == CrossLink::RowGate && camera != 0 {
                continue;
            }
            if let Some(other) = self.link_across(camera, pixel) {
                let linked_id = self.tracks.spawn_on(other, 1 - camera).as_u64();
                self.links.insert(linked_id, own_id);
                self.counts.stereo_links += 1;
            }
        }
        self.observations.clear();
        for track in self.tracks.tracks() {
            let id = track.id().as_u64();
            let (landmark, own) = match self.links.get(&id) {
                Some(landmark) => (*landmark, false),
                None => (id, true),
            };
            let [x, y] = track.pixel();
            self.observations.push(Observation {
                landmark,
                camera: track.camera() as u8,
                pixel: [f64::from(x), f64::from(y)],
                own,
            });
        }
        self.observations
            .sort_unstable_by_key(|o| (o.camera, o.landmark));
        Ok(&self.observations)
    }

    /// The pixel in the other camera of `camera`'s `pixel`, tracked across
    /// and gated; counts a failure or a gate reject.
    fn link_across(&mut self, camera: usize, pixel: [f32; 2]) -> Option<[f32; 2]> {
        let other = 1 - camera;
        let starts = match self.gate.link {
            CrossLink::RowGate => [Some(pixel), None, None],
            CrossLink::Epipolar => self.gate.starts(camera, pixel),
        };
        // A link moves by the rig's geometry, not by motion: the gate judges
        // it, so the Epipolar link has no movement cap.
        let max_move = match self.gate.link {
            CrossLink::RowGate => self.max_disparity_px,
            CrossLink::Epipolar => f32::INFINITY,
        };
        let search = self.flow.across_search(max_move);
        let mut tracked = false;
        for start in starts.into_iter().flatten() {
            let found = match self.derotated.as_mut() {
                Some(view) => self.flow.across_frame(0).and_then(|primary| match camera {
                    0 => view.link_from_primary(primary, pixel, start, &search),
                    _ => view.link_to_primary(primary, pixel, start, &search),
                }),
                None => self
                    .flow
                    .track_across(camera, other, pixel, start, max_move),
            };
            let Some(found) = found else {
                continue;
            };
            tracked = true;
            if let RigRefine::Collecting(candidates) = &mut self.rig_refine {
                let (zero, one) = if camera == 0 {
                    ((camera, pixel), (other, found))
                } else {
                    ((other, found), (camera, pixel))
                };
                if let (Some(ray_0), Some(ray_1)) = (self.gate.ray(zero), self.gate.ray(one)) {
                    candidates.extend(Candidate::new(&self.gate.other_from(0), ray_0, ray_1));
                }
            }
            if let Some(residual) = self.gate.epipolar_residual((camera, pixel), (other, found)) {
                let bin = (residual * 1e4) as usize;
                self.epipolar_residuals[bin.min(EPIPOLAR_BINS)] += 1;
            }
            if self.gate.holds((camera, pixel), (other, found)) {
                return Some(found);
            }
        }
        if tracked {
            self.counts.row_gate_rejects += 1;
            self.counts.link_gate_rejects += 1;
        } else {
            self.counts.link_flow_failures += 1;
        }
        None
    }
}

impl LinkGate {
    /// Where `camera`'s `pixel` lands in the other camera for its bearing
    /// at each of [`LINK_START_INVERSE_DISTANCES`], in front of it.
    fn starts(&self, camera: usize, pixel: [f32; 2]) -> [Option<[f32; 2]>; 3] {
        let other = 1 - camera;
        let other_from_camera = self.other_from(camera);
        let bearing = self.views[camera]
            .camera
            .unproject(&Vec2F64::new(f64::from(pixel[0]), f64::from(pixel[1])));
        LINK_START_INVERSE_DISTANCES.map(|rho| {
            let s = other_from_camera.rotation * bearing? + other_from_camera.translation * rho;
            let p = self.views[other].camera.project(&s)?;
            Some([p.x as f32, p.y as f32])
        })
    }

    /// `T_other,camera` of the two cameras.
    fn other_from(&self, camera: usize) -> Pose3d {
        let other = 1 - camera;
        self.views[other]
            .camera_from_primary
            .compose(&self.views[camera].camera_from_primary.inverse())
    }

    /// |angle| of `b`'s bearing off the epipolar plane of `a`'s (each
    /// `(camera, pixel)`), rad; `None` for an Epipolar-free gate or a pixel
    /// with no bearing.
    fn epipolar_residual(&self, a: (usize, [f32; 2]), b: (usize, [f32; 2])) -> Option<f64> {
        if self.link != CrossLink::Epipolar {
            return None;
        }
        epipolar_residual(&self.other_from(a.0), self.ray(a)?, self.ray(b)?)
    }

    fn ray(&self, (camera, pixel): (usize, [f32; 2])) -> Option<Vec3F64> {
        self.views[camera]
            .camera
            .unproject(&Vec2F64::new(f64::from(pixel[0]), f64::from(pixel[1])))
    }

    /// Whether `a`'s pixel and its link `b` (each `(camera, pixel)`) pass
    /// the cross-link gate.
    fn holds(&self, a: (usize, [f32; 2]), b: (usize, [f32; 2])) -> bool {
        match self.link {
            CrossLink::RowGate => {
                f64::from((a.1[1] - b.1[1]).abs()).partial_cmp(&self.row_gate_px)
                    != Some(std::cmp::Ordering::Greater)
            }
            CrossLink::Epipolar => match (self.ray(a), self.ray(b)) {
                (Some(ray_a), Some(ray_b)) => {
                    epipolar_holds(&self.other_from(a.0), ray_a, ray_b, self.epipolar_gate)
                }
                _ => false,
            },
        }
    }
}

/// Whether bearing `ray_b` of camera B lies within `gate` rad of the
/// epipolar plane of bearing `ray_a` of camera A (`b_from_a` = `T_BA`), with
/// both rays meeting in front of their cameras; rays parallel within the
/// gate are a point at infinity and pass.
pub(crate) fn epipolar_holds(b_from_a: &Pose3d, ray_a: Vec3F64, ray_b: Vec3F64, gate: f64) -> bool {
    if epipolar_residual(b_from_a, ray_a, ray_b).is_none_or(|r| r > gate) {
        return false;
    }
    let d = b_from_a.rotation * ray_a;
    let t = b_from_a.translation;
    if d.cross(ray_b).length() <= gate {
        return d.dot(ray_b) > 0.0;
    }
    // Depths of `λ_b ray_b = λ_a d + t`, least squares.
    let (dd, bb, db) = (d.dot(d), ray_b.dot(ray_b), d.dot(ray_b));
    let (bt, dt) = (ray_b.dot(t), d.dot(t));
    let det = bb * dd - db * db;
    let depth_b = (dd * bt - db * dt) / det;
    let depth_a = (db * bt - bb * dt) / det;
    depth_a > 0.0 && depth_b > 0.0
}

/// |sine of unit `ray_b`'s angle off the epipolar plane of `ray_a`|
/// (`b_from_a` = `T_BA`); `None` when `ray_a` points along the baseline.
fn epipolar_residual(b_from_a: &Pose3d, ray_a: Vec3F64, ray_b: Vec3F64) -> Option<f64> {
    let normal = b_from_a.translation.cross(b_from_a.rotation * ray_a);
    let normal_length = normal.length();
    (normal_length > 0.0).then(|| (ray_b.dot(normal) / normal_length).abs())
}

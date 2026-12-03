//! The two-camera flow frontend on synthetic shifted pairs.

use kornia_3d::camera::{Camera, CameraModel};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SO3F64, Vec2F64, Vec3F64};
use kornia_image::{Image, ImageSize};

use crate::odometry::config::VioTuning;
use crate::odometry::frontend::epipolar_holds;
use crate::odometry::frontend::{CrossLink, FlowFrontend};
use crate::odometry::window::{Observation, StereoView, ViewCamera};
use kornia_factors::reprojection::RectifiedPinhole;

const W: usize = 752;
const H: usize = 480;

/// A smooth random texture: values on an 8 px grid, bilinear between.
fn value(x: f64, y: f64) -> f64 {
    let cell = |i: i64, j: i64| {
        let mut h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (j as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        h ^= h >> 29;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        (h >> 40) as f64 / (1u64 << 24) as f64
    };
    let (gx, gy) = (x / 8.0, y / 8.0);
    let (i, j) = (gx.floor() as i64, gy.floor() as i64);
    let (fx, fy) = (gx - i as f64, gy - j as f64);
    let top = cell(i, j) * (1.0 - fx) + cell(i + 1, j) * fx;
    let bottom = cell(i, j + 1) * (1.0 - fx) + cell(i + 1, j + 1) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// The texture seen shifted by `(dx, dy)`, with an optional square patch
/// `(x0, y0, side)` replaced by another texture.
fn image(dx: f64, dy: f64, occluded: Option<(usize, usize, usize)>) -> Image<u8, 1> {
    let data = (0..W * H)
        .map(|k| {
            let (x, y) = ((k % W) as f64, (k / W) as f64);
            let inside = occluded.is_some_and(|(x0, y0, s)| {
                (x0..x0 + s).contains(&(k % W)) && (y0..y0 + s).contains(&(k / W))
            });
            let v = if inside {
                value(y + 1000.0, x + 500.0)
            } else {
                value(x - dx, y - dy)
            };
            (30.0 + 200.0 * v).round() as u8
        })
        .collect();
    Image::new(
        ImageSize {
            width: W,
            height: H,
        },
        data,
    )
    .unwrap()
}

fn views() -> [StereoView; 2] {
    let camera = crate::odometry::synthetic::camera();
    [
        StereoView {
            camera: ViewCamera::Rectified(RectifiedPinhole(camera.clone())),
            camera_from_primary: Pose3d::IDENTITY,
        },
        StereoView {
            camera: ViewCamera::Rectified(RectifiedPinhole(camera)),
            camera_from_primary: Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(-0.11, 0.0, 0.0)),
        },
    ]
}

fn frontend() -> FlowFrontend {
    let tuning = VioTuning::default();
    let size = ImageSize {
        width: W,
        height: H,
    };
    let corners = crate::odometry::corners_per_frame(size, tuning.detection_grid_px);
    FlowFrontend::new(&tuning, &views(), corners, CrossLink::RowGate).unwrap()
}

fn pairs(obs: &[Observation]) -> Vec<(Observation, Observation)> {
    let left: Vec<&Observation> = obs.iter().filter(|o| o.camera == 0).collect();
    obs.iter()
        .filter(|o| o.camera == 1)
        .filter_map(|r| {
            left.iter()
                .find(|l| l.landmark == r.landmark)
                .map(|l| (**l, *r))
        })
        .collect()
}

/// Seeded on the empty set, every new left corner is linked into a
/// right image shifted by 12 px, at that disparity within 0.05 px; refill
/// creates tracks in camera 0 only.
#[test]
fn a_stereo_link_finds_the_disparity() {
    let mut f = frontend();
    let obs = f
        .process(&image(0.0, 0.0, None), &image(-12.0, 0.0, None), None)
        .unwrap()
        .to_vec();
    let left = obs.iter().filter(|o| o.camera == 0).count();
    let links = pairs(&obs);
    assert!(left >= 100, "{left} left corners");
    assert!(
        links.len() as f64 >= 0.9 * left as f64,
        "{} links of {left}",
        links.len()
    );
    for (l, r) in &links {
        assert!((l.pixel[0] - r.pixel[0] - 12.0).abs() < 0.05, "{l:?} {r:?}");
        assert!((l.pixel[1] - r.pixel[1]).abs() < 0.05);
    }
    assert_eq!(f.counts().stereo_links as usize, links.len());
    // The next frame: tracks move by 2 px; every right track has its left.
    let next = f
        .process(&image(2.0, 0.0, None), &image(-10.0, 0.0, None), None)
        .unwrap()
        .to_vec();
    let next_pairs = pairs(&next);
    assert!(
        next_pairs.len() >= links.len() * 9 / 10,
        "{} of {}",
        next_pairs.len(),
        links.len()
    );
    assert!(next.iter().filter(|o| o.camera == 1).all(|r| {
        next.iter()
            .any(|l| l.camera == 0 && l.landmark == r.landmark)
    }));
}

/// A patch occluded in the right image fails the round trip.
#[test]
fn an_occluded_patch_fails_the_round_trip() {
    let mut f = frontend();
    let clear = f
        .process(&image(0.0, 0.0, None), &image(-12.0, 0.0, None), None)
        .unwrap()
        .to_vec();
    let mut g = frontend();
    let occluded = g
        .process(
            &image(0.0, 0.0, None),
            &image(-12.0, 0.0, Some((200, 100, 200))),
            None,
        )
        .unwrap()
        .to_vec();
    let in_patch = |o: &Observation| {
        (212.0..388.0).contains(&o.pixel[0]) && (112.0..288.0).contains(&o.pixel[1])
    };
    let clear_links = pairs(&clear).iter().filter(|(l, _)| in_patch(l)).count();
    let occluded_links = pairs(&occluded).iter().filter(|(l, _)| in_patch(l)).count();
    assert!(clear_links >= 5, "{clear_links}");
    assert_eq!(
        occluded_links, 0,
        "{occluded_links} links into the occluded patch"
    );
    assert!(g.counts().stereo_link_failures as usize >= clear_links);
}

/// A right image 3 px lower than the left (above 0.005 fy = 2.2 px)
/// keeps no link.
#[test]
fn the_row_gate_drops_off_row_links() {
    let mut f = frontend();
    let obs = f
        .process(&image(0.0, 0.0, None), &image(-12.0, 3.0, None), None)
        .unwrap()
        .to_vec();
    assert_eq!(pairs(&obs).len(), 0);
    assert!(f.counts().row_gate_rejects >= 100, "{:?}", f.counts());
}

/// The same images give the same output.
#[test]
fn the_frontend_is_deterministic() {
    let run = || {
        let mut f = frontend();
        let mut all = Vec::new();
        for k in 0..4 {
            let dx = 1.5 * k as f64;
            all.extend(
                f.process(
                    &image(dx, 0.5 * k as f64, None),
                    &image(dx - 12.0, 0.5 * k as f64, None),
                    None,
                )
                .unwrap()
                .to_vec(),
            );
        }
        all
    };
    assert_eq!(run(), run());
}

/// Left tracks whose right link failed (occluded) are linked again once
/// the right image clears.
#[test]
fn a_failed_stereo_link_is_retried() {
    let mut f = frontend();
    let in_patch = |o: &Observation| {
        (212.0..388.0).contains(&o.pixel[0]) && (112.0..288.0).contains(&o.pixel[1])
    };
    let first = f
        .process(
            &image(0.0, 0.0, None),
            &image(-12.0, 0.0, Some((200, 100, 200))),
            None,
        )
        .unwrap()
        .to_vec();
    assert_eq!(pairs(&first).iter().filter(|(l, _)| in_patch(l)).count(), 0);
    let next = f
        .process(&image(1.0, 0.0, None), &image(-11.0, 0.0, None), None)
        .unwrap()
        .to_vec();
    let relinked = pairs(&next).iter().filter(|(l, _)| in_patch(l)).count();
    assert!(relinked >= 5, "{relinked} links into the cleared patch");
}

/// A pair that cannot be prepared drops every track, so the next pair
/// starts from fresh corners and no landmark id carries over.
#[test]
fn a_failed_preparation_starts_fresh_tracks() {
    let mut f = frontend();
    let before = f
        .process(&image(0.0, 0.0, None), &image(-12.0, 0.0, None), None)
        .unwrap()
        .to_vec();
    let tiny = Image::<u8, 1>::new(
        ImageSize {
            width: 4,
            height: 4,
        },
        vec![0; 16],
    )
    .unwrap();
    assert!(f.process(&tiny, &tiny, None).is_err());
    let after = f
        .process(&image(0.0, 0.0, None), &image(-12.0, 0.0, None), None)
        .unwrap()
        .to_vec();
    let newest = before.iter().map(|o| o.landmark).max().unwrap();
    assert!(!after.is_empty());
    assert!(after.iter().all(|o| o.landmark > newest));
}

/// The Aria lens on 640×480 raw images (about ±70° across): two of them
/// 75° apart share about 65° of view.
fn lens() -> Camera {
    Camera::from(crate::rig::tests::aria_lens())
}

const LENS_SIZE: ImageSize = ImageSize {
    width: 640,
    height: 480,
};

/// `T_PC` of a camera 0.11 m right of the primary, turned `yaw` about y
/// (towards +x) and `pitch` about x, degrees.
fn turned(yaw: f64, pitch: f64) -> Pose3d {
    let rotation = SO3F64::exp(Vec3F64::new(pitch.to_radians(), yaw.to_radians(), 0.0)).matrix();
    Pose3d::new(rotation, Vec3F64::new(0.11, 0.0, 0.0))
}

/// The point a primary-frame ray from `origin` hits on the textured plane
/// 3 m out along azimuth 37.5°, facing the cameras.
fn plane_hit(origin: Vec3F64, ray: Vec3F64) -> Option<Vec3F64> {
    let a = 37.5f64.to_radians();
    let normal = Vec3F64::new(a.sin(), 0.0, a.cos());
    let along = ray.dot(normal);
    let depth = (normal * 3.0 - origin).dot(normal) / along;
    (along > 1e-6 && depth > 0.0).then(|| origin + ray * depth)
}

/// The plane seen through `camera` at `primary_from_camera`: texture cells
/// of 0.1 m.
fn render(camera: &Camera, primary_from_camera: &Pose3d) -> Image<u8, 1> {
    let a = 37.5f64.to_radians();
    let (u_axis, v_axis) = (
        Vec3F64::new(a.cos(), 0.0, -a.sin()),
        Vec3F64::new(0.0, 1.0, 0.0),
    );
    let centre = Vec3F64::new(a.sin(), 0.0, a.cos()) * 3.0;
    let (w, h) = (LENS_SIZE.width, LENS_SIZE.height);
    let data = (0..w * h)
        .map(|k| {
            let pixel = Vec2F64::new((k % w) as f64, (k / w) as f64);
            let v = camera
                .unproject(&pixel)
                .and_then(|ray| {
                    plane_hit(
                        primary_from_camera.translation,
                        primary_from_camera.rotation * ray,
                    )
                })
                .map_or(0.0, |x| {
                    let d = x - centre;
                    value(d.dot(u_axis) * 80.0, d.dot(v_axis) * 80.0)
                });
            (30.0 + 200.0 * v).round() as u8
        })
        .collect();
    Image::new(LENS_SIZE, data).unwrap()
}

/// An Epipolar frontend on raw Aria-lens images that believes camera 1 is
/// at `turned(75°, 0°)`.
fn rig_frontend() -> FlowFrontend {
    let tuning = VioTuning::default();
    let views = [
        StereoView {
            camera: ViewCamera::Model(lens()),
            camera_from_primary: Pose3d::IDENTITY,
        },
        StereoView {
            camera: ViewCamera::Model(lens()),
            camera_from_primary: turned(75.0, 0.0).inverse(),
        },
    ];
    let corners = crate::odometry::corners_per_frame(LENS_SIZE, tuning.detection_grid_px);
    FlowFrontend::new(&tuning, &views, corners, CrossLink::Epipolar).unwrap()
}

/// Two raw fisheye cameras 75° apart: camera 0's corners on the shared part
/// of the plane are linked into camera 1 near where the plane puts them,
/// from bearing-projected starts. The translational KLT is biased by the
/// patch's rotation between the views, which grows away from the horizon
/// row: 0.02 px on it, up to 1.6 px at its top and bottom (S7 7b.2 log).
#[test]
fn a_link_across_a_turned_rig_lands_on_the_plane() {
    let mut f = rig_frontend();
    let primary_from_1 = turned(75.0, 0.0);
    let obs = f
        .process(
            &render(&lens(), &Pose3d::IDENTITY),
            &render(&lens(), &primary_from_1),
            None,
        )
        .unwrap()
        .to_vec();
    let links = pairs(&obs);
    assert!(links.len() >= 10, "{} links, {:?}", links.len(), f.counts());
    let camera = lens();
    let mut errors: Vec<f64> = links
        .iter()
        .map(|(l, r)| {
            let ray = camera
                .unproject(&Vec2F64::new(l.pixel[0], l.pixel[1]))
                .unwrap();
            let x = plane_hit(Vec3F64::ZERO, ray).unwrap();
            let want = camera
                .project(&primary_from_1.inverse().transform_point(&x))
                .unwrap();
            ((r.pixel[0] - want.x).powi(2) + (r.pixel[1] - want.y).powi(2)).sqrt()
        })
        .collect();
    errors.sort_by(f64::total_cmp);
    let median = errors[errors.len() / 2];
    eprintln!(
        "{} links, error median {median:.3} px, max {:.3} px",
        errors.len(),
        errors[errors.len() - 1]
    );
    assert!(median < 1.0, "{errors:?}");
    assert!(errors.iter().all(|e| *e < 2.0), "{errors:?}");
    assert!(obs.iter().filter(|o| o.camera == 1).all(|o| !o.own));
}

/// Camera 1 actually pitched 2° off what the frontend believes: KLT finds
/// every match about 8 px off its epipolar line, and the gate refuses all.
#[test]
fn an_off_epipolar_link_is_refused() {
    let mut f = rig_frontend();
    let obs = f
        .process(
            &render(&lens(), &Pose3d::IDENTITY),
            &render(&lens(), &turned(75.0, 2.0)),
            None,
        )
        .unwrap()
        .to_vec();
    assert_eq!(pairs(&obs).len(), 0);
    assert!(f.counts().row_gate_rejects >= 10, "{:?}", f.counts());
}
/// The gate's geometry on its own: a bearing on the epipolar plane passes,
/// one 0.01 rad off fails, and rays that meet behind a camera fail.
#[test]
fn the_epipolar_gate() {
    let b_from_a = turned(75.0, 0.0).inverse();
    let point_a = Vec3F64::new(1.5, 0.2, 2.0);
    let ray_a = point_a.normalize();
    let ray_b = b_from_a.transform_point(&point_a).normalize();
    assert!(epipolar_holds(&b_from_a, ray_a, ray_b, 0.005));
    let off = (ray_b + Vec3F64::new(0.0, 0.01, 0.0)).normalize();
    assert!(!epipolar_holds(&b_from_a, ray_a, off, 0.005));
    assert!(!epipolar_holds(
        &b_from_a,
        ray_a * -1.0,
        ray_b * -1.0,
        0.005
    ));
}

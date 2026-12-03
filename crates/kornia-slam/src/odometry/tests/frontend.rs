//! The two-camera flow frontend on synthetic shifted pairs.

use kornia_3d::camera::{Camera, CameraModel};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SO3F64, Vec2F64, Vec3F64};
use kornia_image::{Image, ImageSize};

use crate::odometry::config::VioTuning;
use crate::odometry::derotate::DerotatedView;
use crate::odometry::frontend::epipolar_holds;
use crate::odometry::frontend::{CrossLink, FlowFrontend};
use crate::odometry::window::{Observation, StereoView, ViewCamera};
use crate::tracking::flow_tracker::{RigFlow, RigFlowCamera};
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
    assert!(g.counts().link_flow_failures as usize >= clear_links);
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
/// from bearing-projected starts. Straight across, the patch's turn between
/// the views biased them up to 1.6 px (S7 7b.2); through the derotated
/// view 54 links land within 0.13 px (S7 L2).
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

/// The `sequence_1_19` pinhole crops (`pinhole_calibrations`, `T_b_s` qvec
/// xyzw): optical axes 75.4° apart, turned about camera 0's x axis, so
/// they share a band at camera 0's top.
fn aria_pinhole_views() -> ([StereoView; 2], [ImageSize; 2]) {
    let pinhole = |f, cx, cy| {
        ViewCamera::Rectified(RectifiedPinhole(kornia_3d::camera::PinholeCamera {
            fx: f,
            fy: f,
            cx,
            cy,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }))
    };
    let body_from = |q: [f64; 4], t: [f64; 3]| {
        Pose3d::new(SO3F64::from_array(q).matrix(), Vec3F64::from_array(t))
    };
    let body_from_0 = body_from(
        [
            0.785484332996896,
            0.06834115187357948,
            -0.06565881203951283,
            0.6115821857923707,
        ],
        [
            0.01173384764470355,
            -0.10854187086144126,
            0.07667146912572737,
        ],
    );
    let body_from_1 = body_from(
        [
            0.9973572005690616,
            -0.004313812926744275,
            -0.07237611811632952,
            0.004658649749533244,
        ],
        [
            -0.0022460667743122997,
            0.00018810257274892717,
            -0.006452807591555643,
        ],
    );
    let size = |width, height| ImageSize { width, height };
    (
        [
            StereoView {
                camera: pinhole(242.0631302984492, 388.54488965547887, 292.59625228101345),
                camera_from_primary: Pose3d::IDENTITY,
            },
            StereoView {
                camera: pinhole(241.6782697161874, 385.56552970474553, 296.33203320670515),
                camera_from_primary: body_from_1.inverse().compose(&body_from_0),
            },
        ],
        [size(780, 584), size(776, 590)],
    )
}

/// The direction halfway between the two optical axes, primary frame.
fn between_axes(views: &[StereoView; 2]) -> Vec3F64 {
    let axis = Vec3F64::new(0.0, 0.0, 1.0);
    (axis + views[1].camera_from_primary.inverse().rotation * axis).normalize()
}

/// A textured plane 3 m out along `normal` (primary frame), facing the
/// cameras: where a ray from `origin` hits it.
fn hit(normal: Vec3F64, origin: Vec3F64, ray: Vec3F64) -> Option<Vec3F64> {
    let along = ray.dot(normal);
    let depth = (normal * 3.0 - origin).dot(normal) / along;
    (along > 1e-6 && depth > 0.0).then(|| origin + ray * depth)
}

/// That plane seen by `view`, texture cells of 0.1 m.
fn render_plane(view: &StereoView, size: ImageSize, normal: Vec3F64) -> Image<u8, 1> {
    let u_axis = normal.cross(Vec3F64::new(1.0, 0.0, 0.0)).normalize();
    let v_axis = normal.cross(u_axis);
    let primary_from_camera = view.camera_from_primary.inverse();
    let data = (0..size.width * size.height)
        .map(|k| {
            let pixel = Vec2F64::new((k % size.width) as f64, (k / size.width) as f64);
            let v = view
                .camera
                .unproject(&pixel)
                .and_then(|ray| {
                    hit(
                        normal,
                        primary_from_camera.translation,
                        primary_from_camera.rotation * ray,
                    )
                })
                .map_or(0.0, |x| {
                    let d = x - normal * 3.0;
                    value(d.dot(u_axis) * 80.0, d.dot(v_axis) * 80.0)
                });
            (30.0 + 200.0 * v).round() as u8
        })
        .collect();
    Image::new(size, data).unwrap()
}

/// Camera 0's pixel and camera 1's start to a camera-1 pixel.
type LinkFn<'a> = dyn FnMut(&mut RigFlow, [f32; 2], [f32; 2]) -> Option<[f32; 2]> + 'a;

/// Links of camera 0's first 30 corners that the plane shows in camera 1,
/// tracked from the bearing-projected starts with `track`, kept by the
/// epipolar gate; each with its error against the plane, px.
fn aria_links(track: &mut LinkFn) -> (usize, Vec<([f32; 2], f64)>) {
    use crate::odometry::frontend::{LINK_START_INVERSE_DISTANCES, settings};
    let (views, sizes) = aria_pinhole_views();
    let normal = between_axes(&views);
    let images = [0, 1].map(|c| render_plane(&views[c], sizes[c], normal));
    let tuning = VioTuning::default();
    let corners = crate::odometry::corners_per_frame(sizes[0], tuning.detection_grid_px);
    let mut flow = RigFlow::new(
        settings(&tuning, corners, CrossLink::Epipolar),
        views
            .iter()
            .enumerate()
            .map(|(c, v)| RigFlowCamera {
                camera: v.camera.pinhole(),
                camera_from_primary: (c > 0).then_some(v.camera_from_primary),
            })
            .collect(),
    )
    .unwrap();
    flow.prepare(&[&images[0], &images[1]], 0, &mut Default::default())
        .unwrap();
    let seeds = flow.seed(0).unwrap().to_vec();
    let one_from_zero = views[1].camera_from_primary;
    let (w, h) = (sizes[1].width as f64, sizes[1].height as f64);
    let truth = |pixel: [f32; 2]| {
        let ray = views[0]
            .camera
            .unproject(&Vec2F64::new(f64::from(pixel[0]), f64::from(pixel[1])))?;
        let x = hit(normal, Vec3F64::ZERO, ray)?;
        let p = views[1]
            .camera
            .project(&one_from_zero.transform_point(&x))?;
        (p.x >= 10.0 && p.y >= 10.0 && p.x < w - 10.0 && p.y < h - 10.0).then_some(p)
    };
    let candidates: Vec<([f32; 2], Vec2F64)> = seeds
        .iter()
        .filter_map(|&(_, pixel)| truth(pixel).map(|t| (pixel, t)))
        .take(30)
        .collect();
    let mut links = Vec::new();
    for (pixel, want) in &candidates {
        let ray = |c: usize, p: [f32; 2]| {
            views[c]
                .camera
                .unproject(&Vec2F64::new(f64::from(p[0]), f64::from(p[1])))
                .unwrap()
        };
        let bearing = ray(0, *pixel);
        for rho in LINK_START_INVERSE_DISTANCES {
            let s = one_from_zero.rotation * bearing + one_from_zero.translation * rho;
            let Some(start) = views[1].camera.project(&s) else {
                continue;
            };
            let Some(found) = track(&mut flow, *pixel, [start.x as f32, start.y as f32]) else {
                continue;
            };
            if epipolar_holds(
                &one_from_zero,
                bearing,
                ray(1, found),
                tuning.row_gate_fy_fraction,
            ) {
                let e = (f64::from(found[0]) - want.x).hypot(f64::from(found[1]) - want.y);
                links.push((found, e));
                break;
            }
        }
    }
    (candidates.len(), links)
}

/// Translation-only KLT straight across the 75° Aria pair: the turn
/// scales and shears the patches, and it links 8 of the 30 shared corners,
/// up to 1.4 px off (S7 L1 log; the plan's ≤ 2 assumed a roll, not this
/// tilt). Fewer than the derotated view's 20.
#[test]
fn the_aria_pair_links_few_without_derotation() {
    let (tried, links) =
        aria_links(&mut |flow, pixel, start| flow.track_across(0, 1, pixel, start, f32::INFINITY));
    eprintln!("control: {} links of {tried}", links.len());
    assert_eq!(tried, 30);
    assert!(links.len() < 20, "{links:?}");
}

/// Camera 1 resampled with camera 0's orientation: the same corners link
/// through the virtual view, on the plane within 0.3 px median, 1 px max,
/// and no link's template touches the zero fill.
#[test]
fn the_derotated_aria_pair_links_on_the_plane() {
    let (views, sizes) = aria_pinhole_views();
    let window = VioTuning::default().klt_window;
    let mut view = DerotatedView::new(&views, sizes, window).unwrap();
    let mut prepared = false;
    let mut virtuals = Vec::new();
    let (tried, links) = aria_links(&mut |flow, pixel, start| {
        let search = flow.across_search(f32::INFINITY);
        if !prepared {
            let right = render_plane(&views[1], sizes[1], between_axes(&views));
            view.prepare(&right, 0, search.max_level).unwrap();
            prepared = true;
        }
        let found = view.link_from_primary(flow.across_frame(0)?, pixel, start, &search)?;
        virtuals.push(view.to_virtual(found)?);
        Some(found)
    });
    let mut errors: Vec<f64> = links.iter().map(|(_, e)| *e).collect();
    errors.sort_by(f64::total_cmp);
    let median = errors.get(errors.len() / 2).copied().unwrap_or(f64::NAN);
    eprintln!(
        "derotated: {} links of {tried}, error median {median:.3} px, max {:.3} px",
        errors.len(),
        errors.last().copied().unwrap_or(f64::NAN)
    );
    assert_eq!(tried, 30);
    assert!(links.len() >= 20, "{errors:?}");
    assert!(median <= 0.3, "{errors:?}");
    assert!(errors.iter().all(|e| *e <= 1.0), "{errors:?}");
    let image = view.image();
    for [x, y] in virtuals {
        let (x, y) = (x.round() as i64, y.round() as i64);
        for dy in -6..=6 {
            for dx in -6..=6 {
                let (u, v) = ((x + dx) as usize, (y + dy) as usize);
                assert!(
                    image.as_slice()[v * image.width() + u] > 0,
                    "fill at {x},{y}"
                );
            }
        }
    }
}

/// The frontend on the Aria pinhole pair links through the derotated view:
/// most of camera 0's shared corners, on the plane, with a small epipolar
/// residual.
#[test]
fn the_frontend_links_the_aria_pair_through_the_derotated_view() {
    let (views, sizes) = aria_pinhole_views();
    let tuning = VioTuning::default();
    let corners = crate::odometry::corners_per_frame(sizes[0], tuning.detection_grid_px);
    let mut f = FlowFrontend::new(&tuning, &views, corners, CrossLink::Epipolar).unwrap();
    assert!(f.derotates());
    let normal = between_axes(&views);
    let images = [0, 1].map(|c| render_plane(&views[c], sizes[c], normal));
    let obs = f.process(&images[0], &images[1], None).unwrap().to_vec();
    let links = pairs(&obs);
    let mut errors: Vec<f64> = links
        .iter()
        .map(|(l, r)| {
            let ray = views[0]
                .camera
                .unproject(&Vec2F64::new(l.pixel[0], l.pixel[1]))
                .unwrap();
            let x = hit(normal, Vec3F64::ZERO, ray).unwrap();
            let want = views[1]
                .camera
                .project(&views[1].camera_from_primary.transform_point(&x))
                .unwrap();
            (r.pixel[0] - want.x).hypot(r.pixel[1] - want.y)
        })
        .collect();
    errors.sort_by(f64::total_cmp);
    eprintln!(
        "{} links, error median {:.3} px, max {:.3} px, epipolar median {} mrad, {:?}",
        errors.len(),
        errors[errors.len() / 2],
        errors[errors.len() - 1],
        f.link_epipolar_median_mrad(),
        f.counts()
    );
    assert!(errors.len() >= 20);
    assert!(errors[errors.len() / 2] <= 0.3, "{errors:?}");
    assert!(errors.iter().all(|e| *e <= 1.0), "{errors:?}");
    assert!(f.link_epipolar_median_mrad() <= 1.0);
}

/// Camera 1 believed 0.55° off its true turn (1_19's size, S2b): the gate
/// refuses most links until the refine, from the first tracked candidates,
/// turns camera 1 back; then the pair links as with the true calibration.
#[test]
fn the_rig_refine_restores_links_of_a_mis_turned_camera_1() {
    let (views, sizes) = aria_pinhole_views();
    let normal = between_axes(&views);
    let images = [0, 1].map(|c| render_plane(&views[c], sizes[c], normal));
    let offset = SO3F64::exp(Vec3F64::new(0.3, -0.7, 0.5).normalize() * 0.55f64.to_radians());
    let mut believed = views.clone();
    believed[1].camera_from_primary =
        Pose3d::new(offset.matrix(), Vec3F64::ZERO).compose(&views[1].camera_from_primary);
    let tuning = VioTuning::default();
    let corners = crate::odometry::corners_per_frame(sizes[0], tuning.detection_grid_px);
    let mut f = FlowFrontend::new(&tuning, &believed, corners, CrossLink::Epipolar).unwrap();
    let first = pairs(f.process(&images[0], &images[1], None).unwrap()).len();
    let mut frames = 1;
    while f.rig_refine().is_none() && frames < 200 {
        f.process(&images[0], &images[1], None).unwrap();
        f.refine_rig();
        frames += 1;
    }
    let (refined, applied) = f.rig_refine().unwrap();
    let refined = refined.unwrap();
    let error = crate::odometry::rig_refine::rotation_angle(
        &(f.camera_1_from_primary().rotation.transpose() * views[1].camera_from_primary.rotation),
    );
    let after = pairs(f.process(&images[0], &images[1], None).unwrap()).len();
    eprintln!(
        "links {first} before, {after} after; refine at frame {frames}: {:.3}°, \
         median {:.2} -> {:.2} mrad, error {:.3}°",
        refined.angle().to_degrees(),
        refined.median_before * 1e3,
        refined.median_after * 1e3,
        error.to_degrees()
    );
    assert!(applied);
    assert!(first <= 5, "{first}");
    assert!(after >= 20, "{after}");
    assert!(error.to_degrees() < 0.25);
}

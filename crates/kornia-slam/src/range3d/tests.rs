use kornia_3d::camera::PinholeCamera;
use kornia_3d::depth::DepthImage;
use kornia_3d::pose::Pose3d;
use kornia_3d::registration::DepthNoise;
use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};
use kornia_image::{Image, ImageSize};

use super::*;

const SIZE: ImageSize = ImageSize {
    width: 320,
    height: 200,
};
const CAMERA_HEIGHT: f64 = 0.5;

fn camera() -> PinholeCamera {
    PinholeCamera {
        fx: 144.0,
        fy: 144.0,
        cx: 159.5,
        cy: 99.5,
        k1: 0.0,
        k2: 0.0,
        p1: 0.0,
        p2: 0.0,
    }
}

/// 5 mm at 1 m.
fn noise() -> DepthNoise {
    DepthNoise::Stereo {
        focal_px: 100.0,
        baseline_m: 0.1,
        sigma_disparity_px: 0.05,
    }
}

/// Optical frame (`z` forward, `y` down) on a body with `x` forward, `z` up.
fn mount() -> Pose3d {
    let v = Vec3F64::new;
    Pose3d::new(
        Mat3F64::from_cols(v(0.0, -1.0, 0.0), v(0.0, 0.0, -1.0), v(1.0, 0.0, 0.0)),
        v(0.3, 0.0, CAMERA_HEIGHT),
    )
}

/// Axis-aligned boxes, seen from the inside or the outside.
struct World(Vec<[Vec3F64; 2]>);

impl World {
    /// A room of 7 x 5 x 2.5 m with furniture.
    fn room() -> Self {
        let v = Vec3F64::new;
        Self(vec![
            [v(-2.0, -2.5, 0.0), v(5.0, 2.5, 2.5)],
            [v(3.0, 0.8, 0.0), v(3.7, 1.9, 0.9)],
            [v(1.8, -2.5, 0.0), v(2.7, -1.7, 1.4)],
            [v(-1.0, 2.0, 0.0), v(0.2, 2.5, 0.6)],
            [v(-2.0, -1.2, 0.0), v(-1.4, 0.0, 1.0)],
        ])
    }

    fn range(&self, origin: Vec3F64, ray: Vec3F64) -> f64 {
        let (o, d) = (origin.to_array(), ray.to_array());
        let mut nearest = f64::INFINITY;
        for [low, high] in &self.0 {
            let (low, high) = (low.to_array(), high.to_array());
            let (mut enter, mut leave) = (f64::NEG_INFINITY, f64::INFINITY);
            for k in 0..3 {
                let (a, b) = ((low[k] - o[k]) / d[k], (high[k] - o[k]) / d[k]);
                enter = enter.max(a.min(b));
                leave = leave.min(a.max(b));
            }
            if enter <= leave && leave > 0.0 {
                nearest = nearest.min(if enter > 0.0 { enter } else { leave });
            }
        }
        nearest
    }

    /// A depth image in metres from the body at the origin. Pixels are off by one
    /// standard deviation, up and down in turn.
    fn depth(&self) -> DepthImage<f32> {
        let sensor = mount().to_se3().unwrap();
        let (r, c) = (sensor.r.matrix(), camera());
        let mut data = Vec::new();
        for y in 0..SIZE.height {
            for x in 0..SIZE.width {
                let ray = Vec3F64::new((x as f64 - c.cx) / c.fx, (y as f64 - c.cy) / c.fy, 1.0);
                let scale = ray.length();
                let range = self.range(sensor.t, r * ray * (1.0 / scale));
                let sign = if (x + y) % 2 == 0 { 1.0 } else { -1.0 };
                let range = range + sign * noise().depth_sigma(range);
                data.push((range / scale) as f32);
            }
        }
        DepthImage::new(Image::new(SIZE, data).unwrap(), 1.0).unwrap()
    }
}

#[test]
fn the_depth_cloud_drops_flying_and_far_pixels() {
    let mut depth = vec![1000u16; SIZE.width * SIZE.height];
    for (i, d) in depth.iter_mut().enumerate() {
        // A second surface on the right, too far.
        if i % SIZE.width >= 100 {
            *d = 4500;
        }
    }
    depth[50 * SIZE.width + 30] = 1200;
    depth[50 * SIZE.width + 40] = 0;
    let image = DepthImage::new(Image::new(SIZE, depth).unwrap(), 1000.0).unwrap();
    let mut to_cloud = DepthToCloud::new(DepthCloudConfig::default(), noise()).unwrap();
    let mut points = vec![[7.0; 3]];
    to_cloud.convert(&image, &camera(), &mut points).unwrap();
    assert!(points.iter().all(|p| (p[2] - 1.0).abs() < 1e-6));
    assert_eq!(points.len(), 100 * SIZE.height - 2);

    let empty = DepthImage::<u16>::from_size_val(SIZE, 0, 1000.0).unwrap();
    to_cloud.convert(&empty, &camera(), &mut points).unwrap();
    assert!(points.is_empty());
    let mut blind = camera();
    blind.fx = 0.0;
    let r = to_cloud.convert(&image, &blind, &mut points);
    assert!(matches!(r, Err(Range3dError::Depth(_))));
    let bad = DepthCloudConfig {
        max_depth: 0.1,
        ..DepthCloudConfig::default()
    };
    assert!(DepthToCloud::new(bad, noise()).is_err());
    let blind = DepthNoise::Constant { sigma_m: 0.0 };
    assert!(DepthToCloud::new(DepthCloudConfig::default(), blind).is_err());
}

/// Points left of a surface at `depth` millimetres with one pixel at `spike`.
fn kept(to_cloud: &mut DepthToCloud, depth: u16, spike: u16) -> usize {
    let size = ImageSize {
        width: 9,
        height: 9,
    };
    let mut data = vec![depth; 81];
    data[40] = spike;
    let image = DepthImage::new(Image::new(size, data).unwrap(), 1000.0).unwrap();
    let mut points = Vec::new();
    to_cloud.convert(&image, &camera(), &mut points).unwrap();
    points.len()
}

#[test]
fn a_pixel_flies_by_the_noise_of_the_sensor() {
    let config = DepthCloudConfig::default();
    let mut constant = DepthToCloud::new(config, DepthNoise::Constant { sigma_m: 0.01 }).unwrap();
    // The default is 3 sigmas.
    assert_eq!(kept(&mut constant, 1000, 1025), 81);
    assert_eq!(kept(&mut constant, 1000, 1035), 80);
    assert_eq!(kept(&mut constant, 100, 100), 0, "too near");
    assert_eq!(kept(&mut constant, 0, 1000), 0, "no neighbours");

    // 80 mm at 4 m, where the limit holds.
    let mut stereo = DepthToCloud::new(config, noise()).unwrap();
    assert_eq!(kept(&mut stereo, 3900, 3690), 81);
    assert_eq!(kept(&mut stereo, 3900, 3640), 80);

    // The next image may have another size.
    let small = ImageSize {
        width: 5,
        height: 4,
    };
    let image = DepthImage::<f32>::from_size_val(small, 1.0, 1.0).unwrap();
    let mut points = Vec::new();
    stereo.convert(&image, &camera(), &mut points).unwrap();
    assert_eq!(points.len(), 20);
}

fn cloud(world: &World) -> Vec<[f64; 3]> {
    let mut points = Vec::new();
    DepthToCloud::new(DepthCloudConfig::default(), noise())
        .unwrap()
        .convert(&world.depth(), &camera(), &mut points)
        .unwrap();
    points
}

/// The true mount with the sensor turned and lifted.
fn moved(turn: [f64; 3], lift: f64) -> Pose3d {
    let (truth, turn) = (mount(), SO3F64::exp(Vec3F64::from_array(turn)).matrix());
    let up = Vec3F64::new(0.0, 0.0, lift);
    Pose3d::new(turn * truth.rotation, truth.translation + up)
}

/// Degrees between the up directions of `mount` and the true one.
fn tilt_of(tilted: &Pose3d) -> f64 {
    let up = |m: &Pose3d| m.rotation.transpose() * Vec3F64::new(0.0, 0.0, 1.0);
    up(tilted).dot(up(&mount())).min(1.0).acos().to_degrees()
}

#[test]
fn levels_a_tilted_mount_by_the_floor() {
    let points = cloud(&World::room());
    let wrong = moved([0.02, 0.05, 0.0], 0.03);
    let level = level_mount(&wrong, &points, 3.0).unwrap().unwrap();
    assert!(tilt_of(&wrong) > 3.0);
    assert!(tilt_of(&level) < 0.3, "{}", tilt_of(&level));
    let [x, y, height] = level.translation.to_array();
    assert_eq!([x, y], [0.3, 0.0]);
    assert!((height - CAMERA_HEIGHT).abs() < 0.01);

    // Further off than the floor is looked for.
    for far in [moved([0.0, 0.2, 0.0], 0.0), moved([0.0; 3], 0.15)] {
        assert!(level_mount(&far, &points, 3.0).unwrap().is_none());
    }
    let mut skewed = mount();
    skewed.rotation.x_axis *= 1.1;
    let refused = level_mount(&skewed, &points, 3.0);
    assert!(matches!(refused, Err(Range3dError::InvalidPose)));
    let hostile = level_mount(&mount(), &[[f64::NAN; 3]], 3.0);
    assert!(matches!(hostile, Err(Range3dError::NonFiniteCloud)));
    let nowhere = level_mount(&mount(), &points, f64::NAN);
    assert!(matches!(nowhere, Err(Range3dError::InvalidConfig(_))));
}

/// Close to a wall the camera sees no floor, or a strip of it. The fit must not
/// climb the wall; its foot alone tilts it less than 3 degrees.
#[test]
fn a_wall_is_no_floor() {
    let v = Vec3F64::new;
    let level = |distance: f64| {
        let world = World(vec![[v(-2.0, -2.5, 0.0), v(distance, 2.5, 2.5)]]);
        level_mount(&mount(), &cloud(&world), 3.0).unwrap()
    };
    for step in 0..30 {
        let distance = 0.8 + 0.02 * f64::from(step);
        if let Some(level) = level(distance) {
            assert!(tilt_of(&level) < 3.0, "{distance} m: {}", tilt_of(&level));
        }
    }
    assert!(level(1.0).is_none());
    assert!(level(2.0).is_some());
}

#[test]
fn a_line_of_points_is_no_floor() {
    // On the floor along the view, 2 cm wide.
    let strip = |width: f64| -> Vec<[f64; 3]> {
        let across = |i: u32| width * (f64::from(i % 7) / 6.0 - 0.5);
        let ahead = |i: u32| 0.8 + 0.002 * f64::from(i);
        (0..700)
            .map(|i| [across(i), CAMERA_HEIGHT, ahead(i)])
            .collect()
    };
    let level = |points: &[[f64; 3]]| level_mount(&mount(), points, 3.0).unwrap();
    assert!(level(&strip(0.02)).is_none());
    assert!(level(&strip(0.5)).is_some());
    assert!(level(&strip(0.5)[..400]).is_none(), "too few");
    let near = level_mount(&mount(), &strip(0.5), 1.0).unwrap();
    assert!(near.is_none(), "few within the range");
    assert!(level(&[]).is_none());
}

/// Stereo depth has long tails, and a shiny floor shows its mirror image: on a
/// real floor half as many points lie under the plane as on it.
#[test]
fn points_under_the_floor_do_not_hide_it() {
    let floor = (0..1500).map(|i| {
        let across = 0.05 * f64::from(i % 20) - 0.5;
        let under = 0.01 + 0.003 * f64::from(i * 7 % 50);
        let below = if i % 3 == 0 { under } else { 0.0 };
        [across, CAMERA_HEIGHT + below, 0.8 + 0.001 * f64::from(i)]
    });
    let points: Vec<_> = floor.collect();
    let level = level_mount(&moved([0.0, 0.03, 0.0], 0.0), &points, 3.0);
    let level = level.unwrap().unwrap();
    assert!(tilt_of(&level) < 0.5, "{}", tilt_of(&level));
    assert!((level.translation.z - CAMERA_HEIGHT).abs() < 0.01);
}

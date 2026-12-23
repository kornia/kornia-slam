use kornia_3d::camera::PinholeCamera;
use kornia_3d::depth::DepthImage;
use kornia_3d::pose::Pose3d;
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

fn noise() -> RangeNoise {
    RangeNoise {
        floor: 0.002,
        quadratic: 0.005,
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
                let range = range + sign * noise().along(range);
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
        ..Default::default()
    };
    assert!(DepthToCloud::new(bad, noise()).is_err());
}

#[test]
fn levels_a_tilted_mount_by_the_floor() {
    let v = Vec3F64::new;
    let mut to_cloud = DepthToCloud::new(DepthCloudConfig::default(), noise()).unwrap();
    let mut points = Vec::new();
    to_cloud
        .convert(&World::room().depth(), &camera(), &mut points)
        .unwrap();
    let truth = mount();
    let tilt = SO3F64::exp(v(0.02, 0.05, 0.0)).matrix();
    let wrong = Pose3d::new(tilt * truth.rotation, truth.translation + v(0.0, 0.0, 0.03));
    let level = level_mount(&wrong, &points, 3.0).unwrap().unwrap();
    let up = |m: &Pose3d| m.rotation.transpose() * v(0.0, 0.0, 1.0);
    let off = |m: &Pose3d| up(m).dot(up(&truth)).min(1.0).acos().to_degrees();
    assert!(off(&wrong) > 3.0);
    assert!(off(&level) < 0.3, "{}", off(&level));
    assert!((level.translation.z - CAMERA_HEIGHT).abs() < 0.01);
    // No floor in view, and hostile points.
    let wall: Vec<[f64; 3]> = points.iter().filter(|p| p[1] < 0.2).copied().collect();
    assert!(level_mount(&truth, &wall, 3.0).unwrap().is_none());
    assert!(level_mount(&truth, &[], 3.0).unwrap().is_none());
    assert!(level_mount(&truth, &[[f64::NAN; 3]], 3.0).is_err());
}

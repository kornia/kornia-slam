//! Reader for LaMAria sequences in the pinhole ASL export
//! (`<seq>/aria/{cam0,cam1,imu0}`) with their `pinhole_calibrations/<seq>.json`,
//! or with raw Aria fisheye images from an ASL extraction of the `.vrs` and
//! their `aria_calibrations/<seq>.json`.
//!
//! The export ships raw Aria IMU samples. When the factory calibration record
//! from the recording's `.vrs` header is supplied, samples are rectified as
//! `real = R⁻¹ (raw − b)` per sensor (Aria's linear IMU model; idea from
//! visloc-rs `docs/lamaria_imu_rectification.md`).

use std::path::{Path, PathBuf};

use kornia_3d::camera::{Camera, Fisheye624Camera, PinholeCamera};
use kornia_3d::pose::Pose3d;
use kornia_algebra::{Mat3F64, SO3F64, Vec3F64};
use kornia_sensors::imu::ImuNoise;
use serde::Deserialize;

use super::euroc::{DatasetError, DatasetSample, ImuSample, read_camera_csv, read_imu_csv};

/// Factory IMU whose frame LaMAria's `imu0` stream and `T_b_s` extrinsics use.
const FACTORY_IMU_LABEL: &str = "imu-right";

/// Aria fisheye model name in `aria_calibrations/<seq>.json`.
const ARIA_FISHEYE_MODEL: &str = "RAD_TAN_THIN_PRISM_FISHEYE";

/// One camera of the rig: an undistorted pinhole for the pinhole export, or
/// the Fisheye624 model of raw fisheye images, with its image size.
#[derive(Debug, Clone)]
pub struct LamariaCamera {
    pub model: Camera,
    pub width: usize,
    pub height: usize,
    /// `T_BC`: `X_imu = T_BC * X_cam`.
    pub camera_to_body: Pose3d,
}

/// Raw Aria fisheye images: their calibration JSON and the extraction root
/// holding `aria/{cam0,cam1}`.
#[derive(Debug, Clone, Copy)]
pub struct RawImages<'a> {
    pub calib: &'a Path,
    pub root: &'a Path,
}

/// Calibration of a sequence: both SLAM cameras and the `imu0` noise model.
#[derive(Debug, Clone)]
pub struct LamariaCalibration {
    pub cameras: [LamariaCamera; 2],
    pub imu_noise: ImuNoise,
}

/// `real = rectification_inv * (raw - bias)` for one IMU sensor.
#[derive(Debug, Clone, Copy)]
pub struct SensorRectification {
    pub rectification_inv: Mat3F64,
    pub bias: Vec3F64,
    /// The factory clock offset: device time = sample time − `time_offset_sec`.
    // Sign as projectaria_tools applies its `TimeOffsetSec_Device_*` family:
    // core/mps/MpsDataProvider.cpp (6a7bc62) corrects a capture stamp to
    // `captureTimestampNs - 1e9 * getTimeOffsetSecDeviceCamera()`.
    pub time_offset_sec: f64,
}

impl SensorRectification {
    pub fn apply(&self, raw: [f64; 3]) -> [f64; 3] {
        let v = self.rectification_inv * (Vec3F64::from_array(raw) - self.bias);
        [v.x, v.y, v.z]
    }
}

/// Aria factory rectification of the accelerometer and the gyroscope.
#[derive(Debug, Clone, Copy)]
pub struct ImuRectification {
    pub accel: SensorRectification,
    pub gyro: SensorRectification,
}

impl ImuRectification {
    /// Rectifies every sample and moves it to device time: the stamp shifts by
    /// the gyro's factory clock offset, and the accelerometer, whose offset
    /// differs, is linearly resampled at the shifted stamps. Past either end
    /// of the record the accelerometer holds the boundary sample.
    pub fn apply_all(&self, samples: &mut [ImuSample]) {
        // The accel value at device time t was sampled at raw time t + a_off.
        let lead = self.accel.time_offset_sec - self.gyro.time_offset_sec;
        let mut j = 0;
        let resampled: Vec<[f64; 3]> = samples
            .iter()
            .map(|sample| {
                let want = sample.timestamp_sec + lead;
                while j + 1 < samples.len() && samples[j + 1].timestamp_sec < want {
                    j += 1;
                }
                let (t0, a0) = (samples[j].timestamp_sec, samples[j].accel);
                match samples.get(j + 1) {
                    // After the loop t0 <= want <= t1, so the weight is in [0, 1].
                    Some(next) if t0 <= want && next.timestamp_sec > t0 => {
                        let w = (want - t0) / (next.timestamp_sec - t0);
                        [0, 1, 2].map(|k| a0[k] + w * (next.accel[k] - a0[k]))
                    }
                    // Before the first sample, past the last, or on a repeated stamp.
                    _ => a0,
                }
            })
            .collect();
        for (sample, accel) in samples.iter_mut().zip(resampled) {
            sample.timestamp_sec -= self.gyro.time_offset_sec;
            sample.gyro = self.gyro.apply(sample.gyro);
            sample.accel = self.accel.apply(accel);
        }
    }
}

/// A LaMAria sequence: time-ordered `cam0`/`cam1` images and `imu0` samples.
#[derive(Debug, Clone)]
pub struct LamariaDataset {
    pub calibration: LamariaCalibration,
    /// `cam0` and `cam1` samples; the export writes them with equal timestamps.
    pub cameras: [Vec<DatasetSample>; 2],
    pub imu_samples: Vec<ImuSample>,
    pub imu_rectified: bool,
}

impl LamariaDataset {
    /// Opens `root/aria` with the calibration JSON at `calibration`. With
    /// `raw`, the images come from `raw.root/aria` and the cameras from
    /// `raw.calib`; the IMU stays `root`'s. With `factory_calibration`, the IMU
    /// samples are rectified; `imu_time_offset_ns` is added to every IMU timestamp.
    pub fn open(
        root: &Path,
        calibration: &Path,
        raw: Option<RawImages<'_>>,
        factory_calibration: Option<&Path>,
        imu_time_offset_ns: i64,
    ) -> Result<Self, DatasetError> {
        let calibration = read_calibration(calibration, raw.map(|raw| raw.calib))?;
        let aria = root.join("aria");
        let image_aria = raw.map_or_else(|| aria.clone(), |raw| raw.root.join("aria"));
        let read_cam = |name: &str| {
            let dir = image_aria.join(name);
            read_camera_csv(&dir.join("data.csv"), &dir.join("data"))
        };
        let cameras = [read_cam("cam0")?, read_cam("cam1")?];
        if cameras[0].len() != cameras[1].len()
            || cameras[0]
                .iter()
                .zip(&cameras[1])
                .any(|(a, b)| (a.timestamp_sec - b.timestamp_sec).abs() > 1e-6)
        {
            return Err(DatasetError::Parse(
                "cam0 and cam1 timestamps differ".into(),
            ));
        }
        let mut imu_samples = read_imu_csv(&aria.join("imu0").join("data.csv"))?;
        let offset_sec = imu_time_offset_ns as f64 * 1e-9;
        for sample in &mut imu_samples {
            sample.timestamp_sec += offset_sec;
        }
        let imu_rectified = match factory_calibration {
            Some(path) => {
                read_factory_rectification(path)?.apply_all(&mut imu_samples);
                true
            }
            None => false,
        };
        Ok(Self {
            calibration,
            cameras,
            imu_samples,
            imu_rectified,
        })
    }

    pub fn len(&self) -> usize {
        self.cameras[0].len()
    }

    /// Whether the sequence has no frame.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Deserialize)]
struct CalibrationJson {
    cam0: CameraJson,
    cam1: CameraJson,
    imu0: ImuJson,
}

#[derive(Debug, Deserialize)]
struct CameraJson {
    model: String,
    params: Vec<f64>,
    resolution: ResolutionJson,
    #[serde(rename = "T_b_s")]
    t_b_s: RigidJson,
}

#[derive(Debug, Deserialize)]
struct ResolutionJson {
    width: usize,
    height: usize,
}

/// A rigid transform with `qvec` in **xyzw** order (pycolmap `Rotation3d`).
#[derive(Debug, Deserialize)]
struct RigidJson {
    qvec: [f64; 4],
    tvec: [f64; 3],
}

#[derive(Debug, Deserialize)]
struct ImuJson {
    acc_noise_density: f64,
    gyro_noise_density: f64,
    acc_bias_random_walk_sigma: f64,
    gyro_bias_random_walk_sigma: f64,
}

#[derive(Debug, Deserialize)]
struct RawCalibrationJson {
    cam0: CameraJson,
    cam1: CameraJson,
}

fn read_calibration(path: &Path, raw: Option<&Path>) -> Result<LamariaCalibration, DatasetError> {
    let json: CalibrationJson = read_json(path)?;
    let cameras = match raw {
        None => [camera(json.cam0, path)?, camera(json.cam1, path)?],
        Some(raw_path) => {
            let raw: RawCalibrationJson = read_json(raw_path)?;
            [
                raw_camera(raw.cam0, &json.cam0.t_b_s, raw_path)?,
                raw_camera(raw.cam1, &json.cam1.t_b_s, raw_path)?,
            ]
        }
    };
    Ok(LamariaCalibration {
        cameras,
        imu_noise: ImuNoise {
            gyro_noise: json.imu0.gyro_noise_density,
            accel_noise: json.imu0.acc_noise_density,
            gyro_bias_noise: json.imu0.gyro_bias_random_walk_sigma,
            accel_bias_noise: json.imu0.acc_bias_random_walk_sigma,
        },
    })
}

fn camera(json: CameraJson, path: &Path) -> Result<LamariaCamera, DatasetError> {
    let [fx, fy, cx, cy] = json.params.as_slice() else {
        return Err(DatasetError::Parse(format!(
            "expected 4 pinhole params in {}",
            path.display()
        )));
    };
    if json.model != "PINHOLE" {
        return Err(DatasetError::Parse(format!(
            "unsupported camera model '{}' in {}",
            json.model,
            path.display()
        )));
    }
    Ok(LamariaCamera {
        model: Camera::from(PinholeCamera {
            fx: *fx,
            fy: *fy,
            cx: *cx,
            cy: *cy,
            k1: 0.0,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
        }),
        width: json.resolution.width,
        height: json.resolution.height,
        camera_to_body: rigid(&json.t_b_s),
    })
}

/// A raw Aria camera: params `[fx, fy, cx, cy, k0..k5, p0, p1, s0..s3]`
/// (`lamaria/utils/aria.py`) over the raw resolution. `T_b_s` must be bit-equal to the pinhole export's, so
/// the IMU extrinsics stay the ones the pinhole runs used.
fn raw_camera(
    json: CameraJson,
    pinhole_t_b_s: &RigidJson,
    path: &Path,
) -> Result<LamariaCamera, DatasetError> {
    let parse = |what: String| DatasetError::Parse(format!("{what} in {}", path.display()));
    if json.model != ARIA_FISHEYE_MODEL {
        return Err(parse(format!(
            "unsupported camera model '{}', expected {ARIA_FISHEYE_MODEL}",
            json.model
        )));
    }
    let &[
        fx,
        fy,
        cx,
        cy,
        k0,
        k1,
        k2,
        k3,
        k4,
        k5,
        p0,
        p1,
        s0,
        s1,
        s2,
        s3,
    ] = json.params.as_slice()
    else {
        return Err(parse(format!(
            "expected 16 fisheye params, got {}",
            json.params.len()
        )));
    };
    // Fisheye624Camera has one focal length.
    if (fx - fy).abs() > 1e-9 * fx.abs() {
        return Err(parse(format!("fx {fx} and fy {fy} differ")));
    }
    let bits = |rigid: &RigidJson| (rigid.qvec.map(f64::to_bits), rigid.tvec.map(f64::to_bits));
    if bits(&json.t_b_s) != bits(pinhole_t_b_s) {
        return Err(parse(
            "T_b_s differs from the pinhole calibration's".to_string(),
        ));
    }
    Ok(LamariaCamera {
        model: Camera::from(Fisheye624Camera {
            f: fx,
            cx,
            cy,
            k: [k0, k1, k2, k3, k4, k5],
            p: [p0, p1],
            s: [s0, s1, s2, s3],
        }),
        width: json.resolution.width,
        height: json.resolution.height,
        camera_to_body: rigid(&json.t_b_s),
    })
}

fn rigid(json: &RigidJson) -> Pose3d {
    let [x, y, z, w] = json.qvec;
    let norm = (x * x + y * y + z * z + w * w).sqrt();
    let rotation = SO3F64::from_array([x / norm, y / norm, z / norm, w / norm]).matrix();
    Pose3d::new(rotation, Vec3F64::from_array(json.tvec))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct FactoryJson {
    imu_calibrations: Vec<FactoryImuJson>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct FactoryImuJson {
    label: String,
    accelerometer: FactorySensorJson,
    gyroscope: FactorySensorJson,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct FactorySensorJson {
    bias: FactoryBiasJson,
    model: FactoryModelJson,
    /// The sensor's clock leads device time by this much (s). Each sensor
    /// reads only its own key: the gyro block's accel key is ignored.
    #[serde(rename = "TimeOffsetSec_Device_Gyro")]
    gyro_time_offset_sec: Option<f64>,
    #[serde(rename = "TimeOffsetSec_Device_Accel")]
    accel_time_offset_sec: Option<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct FactoryBiasJson {
    offset: [f64; 3],
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct FactoryModelJson {
    rectification_matrix: [[f64; 3]; 3],
}

/// Reads the `imu-right` rectification from an Aria factory calibration record.
pub fn read_factory_rectification(path: &Path) -> Result<ImuRectification, DatasetError> {
    let json: FactoryJson = read_json(path)?;
    let imu = json
        .imu_calibrations
        .iter()
        .find(|imu| imu.label == FACTORY_IMU_LABEL)
        .ok_or_else(|| {
            DatasetError::Parse(format!(
                "no {FACTORY_IMU_LABEL} calibration in {}",
                path.display()
            ))
        })?;
    let accel = &imu.accelerometer;
    let gyro = &imu.gyroscope;
    Ok(ImuRectification {
        accel: sensor_rectification(accel, accel.accel_time_offset_sec, "Accel", path)?,
        gyro: sensor_rectification(gyro, gyro.gyro_time_offset_sec, "Gyro", path)?,
    })
}

fn sensor_rectification(
    json: &FactorySensorJson,
    time_offset_sec: Option<f64>,
    sensor: &str,
    path: &Path,
) -> Result<SensorRectification, DatasetError> {
    let time_offset_sec = time_offset_sec.unwrap_or_else(|| {
        eprintln!(
            "[lamaria] no TimeOffsetSec_Device_{sensor} in {}: the {sensor} stamps stay unshifted",
            path.display()
        );
        0.0
    });
    let rows = json.model.rectification_matrix;
    let matrix = Mat3F64::from_cols(
        Vec3F64::new(rows[0][0], rows[1][0], rows[2][0]),
        Vec3F64::new(rows[0][1], rows[1][1], rows[2][1]),
        Vec3F64::new(rows[0][2], rows[1][2], rows[2][2]),
    );
    if matrix.determinant().abs() < 1e-6 {
        return Err(DatasetError::Parse(format!(
            "singular IMU rectification matrix in {}",
            path.display()
        )));
    }
    Ok(SensorRectification {
        rectification_inv: matrix.inverse(),
        bias: Vec3F64::from_array(json.bias.offset),
        time_offset_sec,
    })
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, DatasetError> {
    if !path.exists() {
        return Err(DatasetError::FileNotFound(PathBuf::from(path)));
    }
    let file = std::fs::File::open(path)?;
    serde_json::from_reader(std::io::BufReader::new(file))
        .map_err(|e| DatasetError::Parse(format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn angle_deg(rotation: Mat3F64) -> f64 {
        ((rotation.x_axis.x + rotation.y_axis.y + rotation.z_axis.z - 1.0) / 2.0)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    }

    const T_B_S: &str = r#"{"qvec": [0.7871966367212387, 0.08407781810505843, -0.05361927390966591, 0.6085863530369895], "tvec": [0.01678296927310889, -0.10892921838506506, 0.07605583988186104]}"#;

    fn camera_json(model: &str, params: &[f64], t_b_s: &str) -> CameraJson {
        serde_json::from_str(&format!(
            r#"{{"model": "{model}", "params": {params:?}, "resolution": {{"width": 640, "height": 480}}, "T_b_s": {t_b_s}}}"#
        ))
        .unwrap()
    }

    fn pinhole_t_b_s() -> RigidJson {
        serde_json::from_str(T_B_S).unwrap()
    }

    fn raw_params() -> Vec<f64> {
        let mut params = vec![241.6, 241.6, 322.9, 240.4];
        params.extend((1..=12).map(|i| i as f64 * 1e-3));
        params
    }

    fn raw(params: &[f64], t_b_s: &str) -> Result<LamariaCamera, DatasetError> {
        raw_camera(
            camera_json(ARIA_FISHEYE_MODEL, params, t_b_s),
            &pinhole_t_b_s(),
            Path::new("aria.json"),
        )
    }

    #[test]
    fn raw_fisheye_params_follow_the_aria_order() {
        let params = raw_params();
        let camera = raw(&params, T_B_S).unwrap();
        let Camera::Fisheye624(model) = camera.model else {
            panic!("not a Fisheye624 camera: {:?}", camera.model);
        };
        assert_eq!((model.f, model.cx, model.cy), (241.6, 322.9, 240.4));
        assert_eq!(model.k.as_slice(), &params[4..10]);
        assert_eq!(model.p.as_slice(), &params[10..12]);
        assert_eq!(model.s.as_slice(), &params[12..16]);
        assert_eq!((camera.width, camera.height), (640, 480));
    }

    #[test]
    fn raw_fisheye_rejects_unequal_focal_lengths() {
        let mut params = raw_params();
        params[1] = 241.6 * (1.0 + 1e-8);
        assert!(matches!(raw(&params, T_B_S), Err(DatasetError::Parse(_))));
        params[1] = 241.6 * (1.0 + 1e-10);
        assert!(raw(&params, T_B_S).is_ok());
    }

    #[test]
    fn raw_fisheye_rejects_other_models_and_param_counts() {
        let json = camera_json("PINHOLE", &raw_params(), T_B_S);
        let path = Path::new("aria.json");
        assert!(matches!(
            raw_camera(json, &pinhole_t_b_s(), path),
            Err(DatasetError::Parse(_))
        ));
        assert!(matches!(
            raw(&raw_params()[..15], T_B_S),
            Err(DatasetError::Parse(_))
        ));
    }

    #[test]
    fn raw_fisheye_rejects_a_one_ulp_extrinsics_mismatch() {
        let tvec = 0.07605583988186104f64;
        let nudged = f64::from_bits(tvec.to_bits() + 1);
        let t_b_s = T_B_S.replace(&format!("{tvec:?}"), &format!("{nudged:?}"));
        assert_ne!(t_b_s, T_B_S);
        assert!(matches!(
            raw(&raw_params(), &t_b_s),
            Err(DatasetError::Parse(_))
        ));
    }

    #[test]
    fn the_identity_qvec_is_the_identity_rotation() {
        let pose = rigid(&RigidJson {
            qvec: [0.0, 0.0, 0.0, 1.0],
            tvec: [1.0, 2.0, 3.0],
        });
        assert!(angle_deg(pose.rotation) < 1e-9);
        assert_eq!(pose.translation, Vec3F64::new(1.0, 2.0, 3.0));
    }

    #[test]
    fn qvec_is_read_as_xyzw() {
        // 90 deg about z: x = y = 0, z = w = sqrt(1/2).
        let h = 0.5f64.sqrt();
        let pose = rigid(&RigidJson {
            qvec: [0.0, 0.0, h, h],
            tvec: [0.0; 3],
        });
        let x = pose.rotation * Vec3F64::new(1.0, 0.0, 0.0);
        assert!((x - Vec3F64::new(0.0, 1.0, 0.0)).length() < 1e-12);
    }

    #[test]
    fn the_aria_slam_cameras_are_about_75_degrees_apart() {
        // R_11_5cp pinhole calibration.
        let cam0 = rigid(&RigidJson {
            qvec: [
                0.7871966367212387,
                0.08407781810505843,
                -0.05361927390966591,
                0.6085863530369895,
            ],
            tvec: [0.0168, -0.1089, 0.0761],
        });
        let cam1 = rigid(&RigidJson {
            qvec: [
                0.9969920181758002,
                0.012669053334945501,
                -0.07641622358987671,
                0.0026403699746858265,
            ],
            tvec: [-0.0021, -0.0002, -0.0064],
        });
        let relative = cam0.rotation.transpose() * cam1.rotation;
        let angle = angle_deg(relative);
        assert!((65.0..85.0).contains(&angle), "cam0-cam1 angle {angle}");
    }

    #[test]
    fn factory_clock_offsets_move_samples_to_device_time() {
        // gyro leads by 4 ms, accel by 2 ms.
        let rect = shift_only(0.004, 0.002);
        let mut samples = ramp();
        rect.apply_all(&mut samples);
        let s = &samples[5];
        assert!((s.timestamp_sec - 0.001).abs() < 1e-12);
        assert_eq!(s.gyro[0], 5.0);
        // device time 1 ms is accel raw time 3 ms.
        assert!((s.accel[0] - 3.0).abs() < 1e-9, "{}", s.accel[0]);
    }

    /// Ten samples 1 ms apart whose accel ramps 1 per ms.
    fn ramp() -> Vec<ImuSample> {
        (0..10)
            .map(|i| ImuSample {
                timestamp_sec: i as f64 * 1e-3,
                gyro: [i as f64, 0.0, 0.0],
                accel: [i as f64, 0.0, 0.0],
            })
            .collect()
    }

    fn shift_only(gyro: f64, accel: f64) -> ImuRectification {
        let identity = |offset| SensorRectification {
            rectification_inv: Mat3F64::IDENTITY,
            bias: Vec3F64::ZERO,
            time_offset_sec: offset,
        };
        ImuRectification {
            gyro: identity(gyro),
            accel: identity(accel),
        }
    }

    #[test]
    fn accel_resample_holds_the_boundary_samples() {
        // Accel 2 ms behind the gyro: samples 0 and 1 want raw 0-ms stamps
        // before the record, so both hold the first sample.
        let mut samples = ramp();
        shift_only(0.004, 0.002).apply_all(&mut samples);
        assert_eq!(samples[1].accel[0], 0.0);
        // Accel 2 ms ahead: the last two want stamps past the record and hold
        // the last sample, not their own unshifted value.
        let mut samples = ramp();
        shift_only(0.002, 0.004).apply_all(&mut samples);
        assert_eq!(samples[8].accel[0], 9.0);
        assert_eq!(samples[9].accel[0], 9.0);
    }

    #[test]
    fn each_sensor_reads_only_its_own_clock_offset() {
        let block = |key: &str| {
            let json = format!(
                r#"{{"Bias": {{"Offset": [0, 0, 0]}},
                    "Model": {{"RectificationMatrix": [[1, 0, 0], [0, 1, 0], [0, 0, 1]]}},
                    "{key}": 0.004}}"#
            );
            serde_json::from_str::<FactorySensorJson>(&json).unwrap()
        };
        let path = Path::new("factory.json");
        // The other sensor's key is not read, so the offset defaults to 0.
        let gyro = block("TimeOffsetSec_Device_Accel");
        let rect = sensor_rectification(&gyro, gyro.gyro_time_offset_sec, "Gyro", path).unwrap();
        assert_eq!(rect.time_offset_sec, 0.0);
        let accel = block("TimeOffsetSec_Device_Accel");
        let rect =
            sensor_rectification(&accel, accel.accel_time_offset_sec, "Accel", path).unwrap();
        assert_eq!(rect.time_offset_sec, 0.004);
    }

    #[test]
    fn rectification_inverts_the_factory_model() {
        // raw = R * real + b, so R⁻¹ (raw − b) recovers real.
        let r = Mat3F64::from_cols(
            Vec3F64::new(1.0025, -0.0024, -0.0041),
            Vec3F64::new(0.0022, 0.9991, 0.0034),
            Vec3F64::new(0.0001, -0.0031, 0.9997),
        );
        let b = Vec3F64::new(0.0038, 0.0021, -0.0014);
        let real = Vec3F64::new(0.3, -1.2, 9.7);
        let raw = r * real + b;
        let rect = SensorRectification {
            rectification_inv: r.inverse(),
            bias: b,
            time_offset_sec: 0.0,
        };
        let got = Vec3F64::from_array(rect.apply([raw.x, raw.y, raw.z]));
        assert!((got - real).length() < 1e-12);
    }
}

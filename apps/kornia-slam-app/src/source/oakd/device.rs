//! Live OAK-D as a [`FrameSource`], through `sensor-oak` (kornia/sensor-rt).
//!
//! CamB + CamC arrive as a time-synced raw pair and are rectified on the host,
//! from the device's factory calibration or a YAML override; mono drops the
//! right view. The IMU arrives on the frames' clock, rotated into the CamB
//! optical frame.

use std::collections::VecDeque;
use std::path::Path;
use std::time::{Duration, Instant};

use kornia_3d::pose::Pose3d;
use kornia_algebra::Vec3F64;
use kornia_image::{Image, ImageSize};
use kornia_sensors::SensorRig;
use kornia_sensors::imu::ImuMeasurement;
use sensor_oak::{ImuSample, OakCameraCalib, OakSource, OakStereoCalib};

use crate::datasets::{StereoCalib, StereoEye};
use crate::source::{FrameItem, FrameSource, PairRectifier, Rectification, SourceError};

/// How long a frame waits for the IMU to catch up to its timestamp; the IMU is
/// batched, so its newest sample normally trails the frame by a few ms.
const IMU_CATCH_UP: Duration = Duration::from_millis(50);

/// What [`OakdSource::open`] streams.
pub struct OakdRequest<'a> {
    pub width: u32,
    pub height: u32,
    pub fps: f32,
    /// 0 skips the IMU.
    pub imu_hz: u32,
    /// Yield the right view too.
    pub stereo: bool,
    /// Overrides the factory calibration; its resolution wins over `width`/`height`.
    pub calib: Option<&'a Path>,
    pub max_frames: usize,
}

/// Live OAK-D frame source.
pub struct OakdSource {
    oak: OakSource,
    rectifier: PairRectifier,
    image_size: ImageSize,
    stereo: bool,
    imu: Option<ImuBuffer>,
    max_frames: usize,
    cursor: usize,
    /// Device timestamp of the first frame; timestamps are reported relative to it.
    t0_ns: Option<u64>,
}

impl OakdSource {
    pub fn open(req: &OakdRequest, rectification: Rectification) -> Result<Self, SourceError> {
        let yaml = req
            .calib
            .map(StereoCalib::load)
            .transpose()
            .map_err(SourceError::other)?;
        let (width, height) = yaml.as_ref().map_or((req.width, req.height), |c| {
            (c.width as u32, c.height as u32)
        });

        eprintln!("[oakd] opening device…");
        let fps = req.fps.round() as u32;
        let oak = OakSource::open_stereo(None, width, height, fps, req.imu_hz, false)
            .map_err(SourceError::other)?;

        let calib = match yaml {
            Some(calib) => calib,
            None => factory_calib(&oak.stereo_calib().map_err(SourceError::other)?)?,
        };
        let rectifier = PairRectifier::new(
            calib.rectifier().map_err(SourceError::other)?,
            rectification,
        )?;

        let imu = match (req.imu_hz, oak.has_imu(), oak.imu_aligned()) {
            (0, ..) => None,
            (_, false, _) => return Err(SourceError::other("this OAK has no IMU")),
            // Raw chip axes would silently corrupt the IMU-camera extrinsic.
            (_, true, false) => {
                return Err(SourceError::other(
                    "OAK IMU extrinsics missing from the EEPROM; IMU axes are not in the camera frame",
                ));
            }
            (_, true, true) => Some(ImuBuffer::default()),
        };

        let cam = rectifier.rectified_camera();
        eprintln!(
            "[oakd] {} {width}x{height} @ {fps}fps, {} calibration: fx={:.2} baseline={:.4}m{}",
            if req.stereo { "stereo" } else { "mono" },
            if req.calib.is_some() {
                "YAML"
            } else {
                "factory"
            },
            cam.fx,
            rectifier.baseline(),
            if imu.is_some() {
                format!(", IMU @ {}Hz", req.imu_hz)
            } else {
                String::new()
            },
        );

        Ok(Self {
            oak,
            rectifier,
            image_size: ImageSize {
                width: width as usize,
                height: height as usize,
            },
            stereo: req.stereo,
            imu,
            max_frames: req.max_frames,
            cursor: 0,
            t0_ns: None,
        })
    }

    /// Rectified left camera → body (the raw CamB optical frame the IMU is rotated
    /// into): `T_B,rect = R_rectᵀ`. The IMU lever arm is not on the EEPROM and is
    /// taken as zero (a few cm on an OAK-D).
    fn camera_to_body(&self) -> Pose3d {
        let r_rect_t = self.rectifier.left_rectifying_rotation().transpose();
        Pose3d::from_rt(r_rect_t, Vec3F64::ZERO)
    }

    /// A live camera never ends by itself, so the driver ending the stream is a
    /// failure, not the end of the run.
    fn next_raw_pair(&mut self) -> Result<RawPair, SourceError> {
        let frame = self.oak.next_stereo().ok_or_else(|| {
            SourceError::other("OAK stream ended: device error or no frame for 5 s")
        })?;
        let size = ImageSize {
            width: frame.width() as usize,
            height: frame.height() as usize,
        };
        if size != self.image_size {
            return Err(SourceError::other(format!(
                "OAK delivered {}x{}, calibration is for {}x{}",
                size.width, size.height, self.image_size.width, self.image_size.height
            )));
        }
        let ts_ns = frame
            .meta()
            .pts_ns
            .ok_or_else(|| SourceError::other("OAK frame has no device timestamp"))?;
        let left = Image::new(size, frame.left().to_vec()).map_err(SourceError::other)?;
        let right = Image::new(size, frame.right().to_vec()).map_err(SourceError::other)?;
        Ok(RawPair { ts_ns, left, right })
    }
}

impl FrameSource for OakdSource {
    fn rig(&self) -> SensorRig {
        let camera = self.rectifier.rectified_camera();
        let rig = if self.stereo {
            SensorRig::rectified_stereo(camera, self.image_size, self.rectifier.baseline())
        } else {
            SensorRig::mono(camera, self.image_size)
        };
        match self.imu {
            Some(_) => rig.with_imu(self.camera_to_body()),
            None => rig,
        }
    }

    fn n_frames_hint(&self) -> Option<usize> {
        (self.max_frames > 0).then_some(self.max_frames)
    }

    fn next_frame(&mut self) -> Result<Option<FrameItem>, SourceError> {
        if self.max_frames > 0 && self.cursor >= self.max_frames {
            return Ok(None);
        }
        let RawPair {
            ts_ns,
            left: left_raw,
            right: right_raw,
        } = self.next_raw_pair()?;
        let t0_ns = *self.t0_ns.get_or_insert(ts_ns);
        let (image, right) = self.rectifier.rectify(&left_raw, &right_raw)?;

        let imu_samples = match self.imu.as_mut() {
            Some(buffer) => {
                buffer.fill_until(&mut self.oak, ts_ns);
                buffer.take_until(ts_ns, t0_ns)
            }
            None => Vec::new(),
        };

        let idx = self.cursor;
        self.cursor += 1;
        Ok(Some(FrameItem {
            idx,
            timestamp_sec: seconds_since(ts_ns, t0_ns),
            timestamp_ns: i64::try_from(ts_ns).ok(),
            image,
            right_image: self.stereo.then_some(right),
            rig_images: Vec::new(),
            imu_samples,
        }))
    }
}

/// An unrectified stereo pair and its device timestamp (ns).
struct RawPair {
    ts_ns: u64,
    left: Image<u8, 1>,
    right: Image<u8, 1>,
}

/// IMU samples drained from the device but not yet handed to a frame.
#[derive(Default)]
struct ImuBuffer {
    pending: VecDeque<ImuSample>,
    scratch: Vec<ImuSample>,
}

impl ImuBuffer {
    /// Drains the device until a sample at or past `frame_ns` has arrived, so a
    /// frame's interval is complete before it is handed out.
    fn fill_until(&mut self, oak: &mut OakSource, frame_ns: u64) {
        let deadline = Instant::now() + IMU_CATCH_UP;
        loop {
            self.scratch.clear();
            oak.next_imu(&mut self.scratch, usize::MAX);
            self.pending.extend(self.scratch.drain(..));
            let caught_up = self.pending.back().is_some_and(|s| s.ts_ns >= frame_ns);
            if caught_up || Instant::now() >= deadline {
                return;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Pops the samples up to `frame_ns`, timestamped in seconds since `t0_ns`.
    fn take_until(&mut self, frame_ns: u64, t0_ns: u64) -> Vec<ImuMeasurement> {
        let n = self.pending.partition_point(|s| s.ts_ns <= frame_ns);
        self.pending
            .drain(..n)
            .map(|s| imu_measurement(&s, t0_ns))
            .collect()
    }
}

fn imu_measurement(s: &ImuSample, t0_ns: u64) -> ImuMeasurement {
    let v = |a: [f32; 3]| Vec3F64::new(a[0] as f64, a[1] as f64, a[2] as f64);
    ImuMeasurement {
        timestamp: seconds_since(s.ts_ns, t0_ns),
        gyro: v(s.gyro),
        accel: v(s.accel),
    }
}

/// Signed seconds from `t0_ns` to `ts_ns` (IMU samples may precede the first frame).
fn seconds_since(ts_ns: u64, t0_ns: u64) -> f64 {
    (ts_ns as i128 - t0_ns as i128) as f64 * 1e-9
}

/// The EEPROM calibration as a [`StereoCalib`]; refuses lens models the
/// 8-coefficient Brown-Conrady rectifier would silently misrepresent.
fn factory_calib(c: &OakStereoCalib) -> Result<StereoCalib, SourceError> {
    let eye = |name: &str, e: &OakCameraCalib| -> Result<StereoEye, SourceError> {
        if !e.is_brown_conrady() {
            return Err(SourceError::other(format!(
                "OAK {name} calibration is not plain Brown-Conrady ({:?}); pass a YAML `calib`",
                e.model
            )));
        }
        let mut distortion = [0.0; 8];
        distortion.copy_from_slice(&e.dist[..8]);
        Ok(StereoEye {
            fx: e.fx,
            fy: e.fy,
            cx: e.cx,
            cy: e.cy,
            distortion,
        })
    };
    Ok(StereoCalib {
        width: c.width as usize,
        height: c.height as usize,
        left: eye("left", &c.left)?,
        right: eye("right", &c.right)?,
        r_left_to_right: std::array::from_fn(|i| c.r_left_right[i / 3][i % 3]),
        t_left_to_right_m: c.t_left_right,
    })
}

#[cfg(test)]
mod tests {
    use sensor_oak::OakCameraModel;

    use super::*;

    fn sample(ts_ns: u64) -> ImuSample {
        ImuSample {
            ts_ns,
            accel: [0.0, 0.0, 9.81],
            gyro: [0.1, 0.0, 0.0],
        }
    }

    fn eye(model: OakCameraModel) -> OakCameraCalib {
        let mut dist = [0.0; 14];
        dist[..4].copy_from_slice(&[-0.1, 0.01, 1e-3, 2e-3]);
        OakCameraCalib {
            fx: 400.0,
            fy: 401.0,
            cx: 320.0,
            cy: 200.0,
            dist,
            n_dist: 14,
            model,
        }
    }

    fn stereo(model: OakCameraModel) -> OakStereoCalib {
        OakStereoCalib {
            width: 640,
            height: 400,
            left: eye(OakCameraModel::Perspective),
            right: eye(model),
            r_left_right: [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            t_left_right: [-0.075, 0.0, 0.0],
            baseline_m: 0.075,
        }
    }

    #[test]
    fn imu_split_at_frame_is_inclusive_and_keeps_later_samples() {
        let mut buffer = ImuBuffer::default();
        buffer.pending.extend([90, 100, 105, 110].map(sample));

        let taken = buffer.take_until(100, 100);
        let times: Vec<f64> = taken.iter().map(|m| m.timestamp).collect();
        assert_eq!(times, [-10e-9, 0.0]);
        assert_eq!(taken[0].accel, Vec3F64::new(0.0, 0.0, 9.81_f32 as f64));
        assert_eq!(buffer.pending.len(), 2);
        assert_eq!(buffer.pending[0].ts_ns, 105);
    }

    #[test]
    fn factory_calib_keeps_row_major_rotation_and_opencv_order() {
        let calib = factory_calib(&stereo(OakCameraModel::Perspective)).unwrap();
        assert_eq!(
            calib.r_left_to_right,
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
        );
        assert_eq!(calib.t_left_to_right_m, [-0.075, 0.0, 0.0]);
        assert_eq!((calib.width, calib.height), (640, 400));
        assert_eq!(calib.left.distortion[..4], [-0.1, 0.01, 1e-3, 2e-3]);
        assert_eq!(calib.right.fy, 401.0);
    }

    #[test]
    fn factory_calib_rejects_non_brown_conrady() {
        assert!(factory_calib(&stereo(OakCameraModel::Fisheye)).is_err());
    }
}

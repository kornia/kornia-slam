//! Per-frame trajectory file in the LaMAria/TUM layout:
//! `timestamp_ns tx ty tz qx qy qz qw`, one line per scored frame. An
//! estimator that restarts from the origin (`pipeline: Vio`) marks each new
//! segment with a `# segment N` comment line.

use std::io::Write;
use std::path::Path;

use kornia_3d::pose::Pose3d;
use kornia_algebra::SO3F64;

pub struct TrajectoryWriter {
    out: std::io::BufWriter<std::fs::File>,
    /// `T_CB`; `None` writes the camera pose.
    body_to_camera: Option<Pose3d>,
    written: usize,
    /// Rows refused for a non-finite pose.
    non_finite: usize,
    /// The segment of the rows written last.
    segment: u32,
}

impl TrajectoryWriter {
    /// Writes `world_from_body` when `camera_to_body` (`T_BC`) is given, else
    /// `world_from_camera`.
    pub fn create(path: &Path, camera_to_body: Option<Pose3d>) -> std::io::Result<Self> {
        if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        Ok(Self {
            out: std::io::BufWriter::new(std::fs::File::create(path)?),
            body_to_camera: camera_to_body.map(|t_bc| t_bc.inverse()),
            written: 0,
            non_finite: 0,
            segment: 0,
        })
    }

    /// [`Self::create`] without a buffer, so a write error shows at once.
    #[cfg(test)]
    pub fn unbuffered(path: &Path, camera_to_body: Option<Pose3d>) -> std::io::Result<Self> {
        Ok(Self {
            out: std::io::BufWriter::with_capacity(0, std::fs::File::create(path)?),
            body_to_camera: camera_to_body.map(|t_bc| t_bc.inverse()),
            written: 0,
            non_finite: 0,
            segment: 0,
        })
    }

    /// Writes one line at the source's own stamp unless the pose is
    /// non-finite, which is counted; returns whether it wrote.
    pub fn write(
        &mut self,
        timestamp_ns: i64,
        pose_world_to_cam: &Pose3d,
    ) -> std::io::Result<bool> {
        self.write_with(timestamp_ns, pose_world_to_cam, "")
    }

    /// [`Self::write`] with `columns` appended to the line as given.
    pub fn write_with(
        &mut self,
        timestamp_ns: i64,
        pose_world_to_cam: &Pose3d,
        columns: &str,
    ) -> std::io::Result<bool> {
        if !is_finite_pose(pose_world_to_cam) {
            self.non_finite += 1;
            return Ok(false);
        }
        let pose = world_from_frame(pose_world_to_cam, self.body_to_camera.as_ref());
        writeln!(self.out, "{}{columns}", format_line(timestamp_ns, &pose))?;
        self.written += 1;
        Ok(true)
    }

    /// Writes `# segment N` when `segment` differs from the last rows'. The
    /// segments share no frame; generic TUM readers skip the line, so
    /// `scripts/eval` refuses a file with more than one segment.
    pub fn segment(&mut self, segment: u32) -> std::io::Result<()> {
        if segment != self.segment {
            writeln!(self.out, "# segment {segment}")?;
            self.segment = segment;
        }
        Ok(())
    }

    pub fn written(&self) -> usize {
        self.written
    }

    /// Rows refused for a non-finite pose.
    pub fn non_finite(&self) -> usize {
        self.non_finite
    }

    pub fn finish(mut self) -> std::io::Result<()> {
        self.out.flush()
    }
}

/// `T_wb` from `T_cw` and `T_CB`; the camera pose `T_wc` without a body.
pub fn world_from_frame(pose_world_to_cam: &Pose3d, body_to_camera: Option<&Pose3d>) -> Pose3d {
    let world_from_cam = pose_world_to_cam.inverse();
    match body_to_camera {
        Some(t_cb) => world_from_cam.compose(t_cb),
        None => world_from_cam,
    }
}

/// Whether every entry of `pose` is finite; a diverged estimate is never written.
pub fn is_finite_pose(pose: &Pose3d) -> bool {
    let t = pose.translation;
    pose.rotation.is_finite() && t.x.is_finite() && t.y.is_finite() && t.z.is_finite()
}

/// One row: the stamp as given, then `world_from_frame`.
pub fn format_line(timestamp_ns: i64, world_from_frame: &Pose3d) -> String {
    let t = world_from_frame.translation;
    let q = SO3F64::from_matrix(&world_from_frame.rotation).to_array();
    // A rotation composed along a chain can drift off SO(3).
    let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
    let [qx, qy, qz, qw] = q.map(|v| v / norm);
    format!(
        "{timestamp_ns} {:.9} {:.9} {:.9} {qx:.9} {qy:.9} {qz:.9} {qw:.9}",
        t.x, t.y, t.z
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use kornia_algebra::{Mat3F64, Vec3F64};

    fn translation(x: f64) -> Pose3d {
        Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(x, 0.0, 0.0))
    }

    fn temp_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir()
            .join(format!("{name}-{}", std::process::id()))
            .join("t.tum")
    }

    fn lines(path: &Path) -> Vec<String> {
        std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    /// A diverged pose is skipped and counted.
    #[test]
    fn a_non_finite_pose_is_never_written() {
        let path = temp_path("nonfinite");
        let mut writer = TrajectoryWriter::create(&path, None).unwrap();
        assert!(writer.write(0, &translation(1.0)).unwrap());
        assert!(!writer.write(1, &translation(f64::NAN)).unwrap());
        assert!(!writer.write(2, &translation(f64::INFINITY)).unwrap());
        let rotation =
            Mat3F64::from_cols_array(&[f64::NAN, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let bad_rotation = Pose3d::new(rotation, Vec3F64::ZERO);
        assert!(!writer.write(3, &bad_rotation).unwrap());
        assert_eq!(writer.non_finite(), 3);
        writer.finish().unwrap();
        let rows = lines(&path);
        assert_eq!(rows.len(), 1);
        assert!(rows.iter().all(|row| !row.contains("NaN")));
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
    }

    /// A EuRoC stamp is written with the source's own digits.
    #[test]
    fn a_euroc_stamp_round_trips_to_the_same_digits() {
        let path = temp_path("stamp");
        let mut writer = TrajectoryWriter::create(&path, None).unwrap();
        let ns: i64 = 1_403_636_579_763_555_584;
        writer.write(ns, &translation(1.0)).unwrap();
        writer.finish().unwrap();
        let row = lines(&path).remove(0);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        assert!(row.starts_with("1403636579763555584 "), "{row}");
    }

    /// A restart is marked once, before its first row; a run that never
    /// restarts stays plain TUM.
    #[test]
    fn a_new_segment_is_marked_once_before_its_rows() {
        let path = temp_path("segment");
        let mut writer = TrajectoryWriter::create(&path, None).unwrap();
        for (ns, segment) in [(0, 0), (1, 0), (2, 1), (3, 1), (4, 3)] {
            writer.segment(segment).unwrap();
            writer.write(ns, &translation(1.0)).unwrap();
        }
        assert_eq!(writer.written(), 5);
        writer.finish().unwrap();
        let rows = lines(&path);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        let firsts: Vec<&str> = rows
            .iter()
            .map(|row| row.split(' ').next().unwrap())
            .collect();
        assert_eq!(firsts, ["0", "1", "#", "2", "3", "#", "4"]);
        assert_eq!(rows[2], "# segment 1");
        assert_eq!(rows[5], "# segment 3");
    }

    /// Extra columns follow the pose on the same line.
    #[test]
    fn columns_follow_the_pose() {
        let path = temp_path("columns");
        let mut writer = TrajectoryWriter::create(&path, None).unwrap();
        writer.write_with(5, &translation(1.0), " 7 8").unwrap();
        writer.finish().unwrap();
        let row = lines(&path).remove(0);
        std::fs::remove_dir_all(path.parent().unwrap()).unwrap();
        let pose = world_from_frame(&translation(1.0), None);
        assert_eq!(row, format!("{} 7 8", format_line(5, &pose)));
    }

    /// The body pose: `T_wb = T_wc * T_cb`.
    #[test]
    fn the_body_pose_composes_the_camera_to_body_extrinsic() {
        let t_bc = translation(0.5);
        let t_cb = t_bc.inverse();
        let pose = world_from_frame(&translation(-2.0), Some(&t_cb));
        assert!((pose.translation.x - 1.5).abs() < 1e-12, "{pose:?}");
    }

    /// A rotation that drifted off SO(3) (here scaled by 1.02, as a long
    /// composed chain can) is still written with a unit quaternion.
    #[test]
    fn the_quaternion_is_written_normalized() {
        let drifted = Pose3d::new(Mat3F64::IDENTITY * 1.02, Vec3F64::ZERO);
        let line = format_line(0, &drifted);
        let q: Vec<f64> = line
            .split(' ')
            .skip(4)
            .map(|v| v.parse().unwrap())
            .collect();
        let norm = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!((norm - 1.0).abs() < 1e-8, "{line}");
    }

    #[test]
    fn the_line_holds_the_world_from_frame_pose() {
        let pose = Pose3d::new(Mat3F64::IDENTITY, Vec3F64::new(1.0, -2.0, 3.0));
        assert_eq!(
            format_line(1_500_000_000, &pose),
            "1500000000 1.000000000 -2.000000000 3.000000000 \
             0.000000000 0.000000000 0.000000000 1.000000000"
        );
    }
}

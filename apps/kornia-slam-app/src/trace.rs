//! `--trace-out`: one `key=value` line per processed frame of a frame range,
//! for debugging single frames. The counter fields are those of the
//! `[summary]` lines, cumulative, so a row shows the frame a counter stepped on.

use std::io::Write;
use std::path::Path;
use std::str::FromStr;

use kornia_3d::pose::Pose3d;
use kornia_slam::TrackingStatus;
use kornia_slam::system::SkipKind;

use crate::summary::SummaryGroups;
use crate::trajectory::world_from_frame;

/// Source frame indices `from..to`, `to` excluded; an open end is unbounded.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FrameRange {
    pub from: Option<usize>,
    pub to: Option<usize>,
}

impl FrameRange {
    pub fn contains(&self, idx: usize) -> bool {
        self.from.is_none_or(|from| idx >= from) && self.to.is_none_or(|to| idx < to)
    }
}

impl FromStr for FrameRange {
    type Err = String;

    /// `FROM..TO`, `FROM..`, `..TO`, or a bare `N` for frame `N` alone.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let index = |text: &str| {
            text.parse::<usize>().map_err(|_| {
                format!("invalid frame range '{value}': expected FROM..TO, FROM.., ..TO or N")
            })
        };
        let bound = |text: &str| (!text.is_empty()).then(|| index(text)).transpose();
        let range = match value.split_once("..") {
            Some((from, to)) => Self {
                from: bound(from)?,
                to: bound(to)?,
            },
            None => {
                let n = index(value)?;
                Self {
                    from: Some(n),
                    to: Some(n + 1),
                }
            }
        };
        if let (Some(from), Some(to)) = (range.from, range.to)
            && from >= to
        {
            return Err(format!(
                "empty frame range '{value}': FROM must be below TO"
            ));
        }
        Ok(range)
    }
}

/// What a trace row says of one frame besides the counters.
pub struct TraceFrame<'a> {
    pub idx: usize,
    pub timestamp_ns: i64,
    pub status: TrackingStatus,
    pub skip: Option<SkipKind>,
    pub keyframe_idx: usize,
    pub map_points: usize,
    pub frame_ms: f64,
    pub frontend_ms: f64,
    pub pose_world_to_cam: &'a Pose3d,
}

pub struct TraceWriter {
    out: std::io::BufWriter<std::fs::File>,
    frames: FrameRange,
    /// `T_CB`, so `x y z` match `--trajectory-out`; `None` for the camera.
    body_to_camera: Option<Pose3d>,
    /// The counter lines whose fields each row carries, as `[summary]` prints them.
    groups: SummaryGroups,
    rows: usize,
}

impl TraceWriter {
    pub fn create(
        path: &Path,
        frames: FrameRange,
        camera_to_body: Option<Pose3d>,
        groups: SummaryGroups,
    ) -> std::io::Result<Self> {
        if let Some(dir) = path.parent().filter(|dir| !dir.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        Ok(Self {
            out: std::io::BufWriter::new(std::fs::File::create(path)?),
            frames,
            body_to_camera: camera_to_body.map(|t_bc| t_bc.inverse()),
            groups,
            rows: 0,
        })
    }

    pub fn wants(&self, idx: usize) -> bool {
        self.frames.contains(idx)
    }

    pub fn groups(&self) -> SummaryGroups {
        self.groups
    }

    /// Writes the row of `frame`, followed by the fields of `counter_lines`.
    pub fn write(&mut self, frame: &TraceFrame, counter_lines: &[String]) -> std::io::Result<()> {
        let row = format_row(frame, self.body_to_camera.as_ref(), counter_lines);
        writeln!(self.out, "{row}")?;
        self.rows += 1;
        Ok(())
    }

    /// Flushes the file; returns the rows written.
    pub fn finish(mut self) -> std::io::Result<usize> {
        self.out.flush()?;
        Ok(self.rows)
    }
}

fn skip_name(skip: Option<SkipKind>) -> &'static str {
    match skip {
        None => "none",
        Some(SkipKind::Bootstrap) => "bootstrap",
        Some(SkipKind::Coasting {
            inertial: true,
            trusted: true,
        }) => "coast_imu_trusted",
        Some(SkipKind::Coasting {
            inertial: true,
            trusted: false,
        }) => "coast_imu",
        Some(SkipKind::Coasting {
            inertial: false, ..
        }) => "coast_visual",
        Some(SkipKind::Reseeding) => "reseeding",
        Some(_) => "other",
    }
}

/// One row: the frame's fields, then each counter line without its
/// `[summary] <group>` prefix.
pub fn format_row(
    frame: &TraceFrame,
    body_to_camera: Option<&Pose3d>,
    counter_lines: &[String],
) -> String {
    let position = world_from_frame(frame.pose_world_to_cam, body_to_camera).translation;
    let mut row = format!(
        "frame={} timestamp_ns={} status={:?} skip={} kf={} pts={} frame_ms={:.3} fe_ms={:.3} \
         x={:.6} y={:.6} z={:.6}",
        frame.idx,
        frame.timestamp_ns,
        frame.status,
        skip_name(frame.skip),
        frame.keyframe_idx,
        frame.map_points,
        frame.frame_ms,
        frame.frontend_ms,
        position.x,
        position.y,
        position.z,
    );
    for line in counter_lines {
        if let Some(fields) = line.splitn(3, ' ').nth(2) {
            row.push(' ');
            row.push_str(fields);
        }
    }
    row
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trace_frame_ranges_parse_every_form() {
        let range = |from, to| FrameRange { from, to };
        assert_eq!("10..20".parse(), Ok(range(Some(10), Some(20))));
        assert_eq!("10..".parse(), Ok(range(Some(10), None)));
        assert_eq!("..20".parse(), Ok(range(None, Some(20))));
        assert_eq!("7".parse(), Ok(range(Some(7), Some(8))));
        for refused in ["20..10", "5..5", "a..b", "-1", "", "1..2..3"] {
            assert!(refused.parse::<FrameRange>().is_err(), "{refused}");
        }
    }

    #[test]
    fn trace_frame_range_excludes_its_end() {
        let range: FrameRange = "10..12".parse().unwrap();
        assert!(!range.contains(9));
        assert!(range.contains(10) && range.contains(11));
        assert!(!range.contains(12));
        assert!(FrameRange::default().contains(0) && FrameRange::default().contains(usize::MAX));
    }

    #[test]
    fn trace_row_text_is_fixed() {
        let pose = Pose3d::new(
            kornia_algebra::Mat3F64::IDENTITY,
            kornia_algebra::Vec3F64::new(-1.0, -2.0, -3.5),
        );
        let frame = TraceFrame {
            idx: 42,
            timestamp_ns: 1_000_000_123,
            status: TrackingStatus::Skipped,
            skip: Some(SkipKind::Coasting {
                inertial: true,
                trusted: false,
            }),
            keyframe_idx: 40,
            map_points: 311,
            frame_ms: 4.25,
            frontend_ms: 1.5,
            pose_world_to_cam: &pose,
        };
        let lines = ["[summary] coast lost_runs=1 give_ups=0".to_owned()];
        assert_eq!(
            format_row(&frame, None, &lines),
            "frame=42 timestamp_ns=1000000123 status=Skipped skip=coast_imu kf=40 pts=311 \
             frame_ms=4.250 fe_ms=1.500 x=1.000000 y=2.000000 z=3.500000 lost_runs=1 give_ups=0"
        );
    }
}

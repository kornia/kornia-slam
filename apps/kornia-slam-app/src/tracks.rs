//! Track files of a `Vio` run (`--tracks-out`, `--tracks-in`), layout in
//! `HEADER`: rectified pixels, one id per track for the whole run, lines
//! sorted by (camera, track); a missing `frame` line means the frontend
//! failed. Shortest round-trip float text keeps every bit of a pixel.

use std::collections::BTreeMap;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use kornia_slam::odometry::{Observation, OdometryError};

const HEADER: &str =
    "# tracks: `frame <timestamp_ns>`, then `<camera> <track> <x_px> <y_px>` per track";

/// Each frame's tracks by its stamp, ns.
pub type FrameTracks = BTreeMap<i64, Vec<Observation>>;

/// A track file that cannot be read.
#[derive(Debug, thiserror::Error)]
pub enum TrackFileError {
    #[error("{}: {source}", path.display())]
    Read {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{}:{line}: {message}", path.display())]
    Parse {
        path: PathBuf,
        line: usize,
        message: String,
    },
}

pub struct TrackWriter {
    out: std::io::BufWriter<std::fs::File>,
    frames: usize,
}

impl TrackWriter {
    pub fn create(path: &Path) -> std::io::Result<Self> {
        let mut out = crate::session::create_file(path)?;
        writeln!(out, "{HEADER}")?;
        Ok(Self { out, frames: 0 })
    }

    pub fn write(&mut self, timestamp_ns: i64, tracks: &[Observation]) -> std::io::Result<()> {
        writeln!(self.out, "frame {timestamp_ns}")?;
        for o in tracks {
            let [x, y] = o.pixel;
            writeln!(self.out, "{} {} {x:?} {y:?}", o.camera, o.landmark)?;
        }
        self.frames += 1;
        Ok(())
    }

    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn finish(mut self) -> std::io::Result<()> {
        self.out.flush()
    }
}

/// Reads a track file. A track line the window would refuse
/// ([`OdometryError::InvalidTracks`]) is an error at its line, so a foreign
/// tracker's file fails at load, not frame by frame.
pub fn read_tracks(path: &Path) -> Result<FrameTracks, TrackFileError> {
    let read_error = |source| TrackFileError::Read {
        path: path.to_path_buf(),
        source,
    };
    let file = std::fs::File::open(path).map_err(read_error)?;
    let mut frames = FrameTracks::new();
    let mut current: Option<i64> = None;
    for (index, line) in std::io::BufReader::new(file).lines().enumerate() {
        let line = line.map_err(read_error)?;
        let parse_error = |message: String| TrackFileError::Parse {
            path: path.to_path_buf(),
            line: index + 1,
            message,
        };
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(stamp) = line.strip_prefix("frame ") {
            let stamp: i64 = stamp
                .trim()
                .parse()
                .map_err(|e| parse_error(format!("frame stamp: {e}")))?;
            if frames.insert(stamp, Vec::new()).is_some() {
                return Err(parse_error(format!("frame {stamp} is repeated")));
            }
            current = Some(stamp);
            continue;
        }
        let Some(tracks) = current.and_then(|stamp| frames.get_mut(&stamp)) else {
            return Err(parse_error("a track before the first frame line".into()));
        };
        let track = parse_track(line).map_err(parse_error)?;
        if !track.is_valid() || tracks.last().is_some_and(|last| !last.sorts_before(&track)) {
            let rule = OdometryError::InvalidTracks;
            return Err(parse_error(format!("{rule}, got `{line}`")));
        }
        tracks.push(track);
    }
    Ok(frames)
}

fn parse_track(line: &str) -> Result<Observation, String> {
    let fields: Vec<&str> = line.split_whitespace().collect();
    let [camera, track, x, y] = fields[..] else {
        return Err(format!(
            "expected `<camera> <track> <x_px> <y_px>`, got `{line}`"
        ));
    };
    let number = |what: &str, text: &str| text.parse::<f64>().map_err(|e| format!("{what}: {e}"));
    Ok(Observation {
        camera: camera.parse().map_err(|e| format!("camera: {e}"))?,
        landmark: track.parse().map_err(|e| format!("track: {e}"))?,
        pixel: [number("x", x)?, number("y", y)?],
    })
}

#[cfg(test)]
mod tests;

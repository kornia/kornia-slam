use kornia_slam::odometry::Observation;

use super::*;

/// Every pixel bit survives the text, and a frame with no tracks stays a
/// frame.
#[test]
fn tracks_round_trip_bit_exactly() {
    let track = |camera, landmark, x, y| Observation {
        landmark,
        camera,
        pixel: [x, y],
    };
    let dir = std::env::temp_dir().join(format!("tracks-round-trip-{}", std::process::id()));
    let path = dir.join("out").join("tracks.txt");
    let first = vec![
        track(0, 3, 0.1 + 0.2, 1.0 / 3.0),
        track(0, 9, 751.999_999_999_999_9, 1e-12),
        track(1, 3, -0.0, f64::MIN_POSITIVE),
    ];
    let mut writer = TrackWriter::create(&path).unwrap();
    writer.write(1_403_636_579_763_555_584, &first).unwrap();
    writer.write(1_403_636_579_813_555_456, &[]).unwrap();
    assert_eq!(writer.frames(), 2);
    writer.finish().unwrap();
    let frames = read_tracks(&path).unwrap();
    assert_eq!(frames.len(), 2);
    let back = &frames[&1_403_636_579_763_555_584];
    assert_eq!(back.len(), first.len());
    for (a, b) in back.iter().zip(&first) {
        assert_eq!((a.camera, a.landmark), (b.camera, b.landmark));
        assert_eq!(a.pixel.map(f64::to_bits), b.pixel.map(f64::to_bits));
    }
    assert!(frames[&1_403_636_579_813_555_456].is_empty());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn malformed_lines_name_their_line() {
    let path = std::env::temp_dir().join(format!("tracks-malformed-{}.txt", std::process::id()));
    for (text, line, needle) in [
        ("0 1 2.0 3.0\n", 1, "before the first frame"),
        ("# c\nframe 5\n0 1 2.0\n", 3, "expected"),
        ("frame 5\n0 x 2.0 3.0\n", 2, "track"),
        ("frame 5\nframe 6\nframe 5\n", 3, "repeated"),
        ("frame five\n", 1, "frame stamp"),
        ("frame 5\n0 2 1.0 1.0\n0 1 1.0 1.0\n", 3, "sorted"),
        ("frame 5\n0 1 1.0 1.0\n0 1 2.0 2.0\n", 3, "sorted"),
        ("frame 5\n1 1 1.0 1.0\n0 2 1.0 1.0\n", 3, "sorted"),
        ("frame 5\n2 1 1.0 1.0\n", 2, "camera 0 or 1"),
        ("frame 5\n0 1 NaN 1.0\n", 2, "finite"),
        ("frame 5\n0 1 1.0 inf\n", 2, "finite"),
    ] {
        std::fs::write(&path, text).unwrap();
        match read_tracks(&path) {
            Err(TrackFileError::Parse {
                line: at, message, ..
            }) => {
                assert_eq!(at, line, "{text:?}");
                assert!(message.contains(needle), "{text:?}: {message}");
            }
            other => panic!("{text:?}: {other:?}"),
        }
    }
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        read_tracks(Path::new("/nonexistent/tracks.txt")),
        Err(TrackFileError::Read { .. })
    ));
}

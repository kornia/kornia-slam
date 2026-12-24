//! A focal change of a fisheye lens, seen on its rectified (pinhole) image.
//! Heat scales the raw image `f·θ` of an equidistant lens, so a ray at the
//! angle `θ` from the axis is seen at `(1 + s) θ`. On the rectified image that
//! is no zoom: the point at radius `r = tan θ` moves by about
//! `s (r + 2/3 r³)`, where a pinhole focal moves it by `s r`.

/// Beyond this angle (rad) from the axis the scale of the radius stays
/// constant, so the map has no pole; a rectified image ends well before it.
const MAX_ANGLE: f64 = 1.4;

/// Whether the focal change `s` keeps every ray in front of the camera: from
/// about 12 % on, the ray at [`MAX_ANGLE`] passes 90 degrees and mirrors.
pub(super) fn is_admissible(s: f64) -> bool {
    (1.0 + s) * MAX_ANGLE < std::f64::consts::FRAC_PI_2
}

/// A normalised image point under a focal change.
pub(super) struct SeenPoint {
    pub(super) point: [f64; 2],
    /// `∂point / ∂(x, y)`, row-major.
    pub(super) jacobian: [[f64; 2]; 2],
    /// `∂point / ∂s`.
    pub(super) by_focal: [f64; 2],
}

/// Where the point `(x, y)` of the factory lens is seen under the focal
/// change `s`.
pub(super) fn seen(s: f64, x: f64, y: f64) -> SeenPoint {
    let r = x.hypot(y);
    let theta = r.atan().min(MAX_ANGLE);
    // On the axis the map is the zoom `1 + s`.
    let (scale, along, by_focal) = if theta < 1e-6 {
        (1.0 + s, 0.0, 1.0)
    } else {
        let (radius, moved) = (theta.tan(), ((1.0 + s) * theta).tan());
        let sec2 = 1.0 + moved * moved;
        let scale = moved / radius;
        let slope = sec2 * (1.0 + s) / (1.0 + radius * radius);
        let along = if theta < MAX_ANGLE {
            (slope - scale) / (radius * radius)
        } else {
            0.0
        };
        (scale, along, sec2 * theta / radius)
    };
    SeenPoint {
        point: [scale * x, scale * y],
        jacobian: [
            [scale + along * x * x, along * x * y],
            [along * x * y, scale + along * y * y],
        ],
        by_focal: [by_focal * x, by_focal * y],
    }
}

/// The point of the factory lens that [`seen`] maps to `(x, y)`.
pub(super) fn unseen(s: f64, x: f64, y: f64) -> [f64; 2] {
    let moved = x.hypot(y).atan();
    let theta = (moved / (1.0 + s)).min(MAX_ANGLE);
    let scale = if theta < 1e-6 {
        1.0 + s
    } else {
        ((1.0 + s) * theta).tan() / theta.tan()
    };
    [x / scale, y / scale]
}

#[cfg(test)]
mod tests {
    use super::*;

    const POINTS: [(f64, f64); 5] = [(0.0, 0.0), (0.3, -0.2), (-1.1, 0.7), (1.6, 1.2), (9.0, 2.0)];

    #[test]
    fn the_jacobians_match_central_differences() {
        let (s, e) = (6e-3, 1e-6);
        for (x, y) in POINTS {
            let p = seen(s, x, y);
            let difference =
                |a: SeenPoint, b: SeenPoint, d: usize| (a.point[d] - b.point[d]) / (2.0 * e);
            for d in 0..2 {
                for (got, want) in [
                    (
                        p.jacobian[d][0],
                        difference(seen(s, x + e, y), seen(s, x - e, y), d),
                    ),
                    (
                        p.jacobian[d][1],
                        difference(seen(s, x, y + e), seen(s, x, y - e), d),
                    ),
                    (
                        p.by_focal[d],
                        difference(seen(s + e, x, y), seen(s - e, x, y), d),
                    ),
                ] {
                    assert!(
                        (got - want).abs() < 1e-6 * want.abs().max(1.0),
                        "{got} {want} at {x} {y}"
                    );
                }
            }
        }
    }

    #[test]
    fn unseen_inverts_seen() {
        for s in [-8e-3, 0.0, 9e-3] {
            for (x, y) in POINTS {
                let p = seen(s, x, y).point;
                let back = unseen(s, p[0], p[1]);
                assert!((back[0] - x).hypot(back[1] - y) < 1e-10, "{x} {y} at {s}");
            }
        }
    }

    /// Up to the largest admissible change the far points keep their side;
    /// past it they mirror.
    #[test]
    fn a_change_that_mirrors_is_inadmissible() {
        assert!(is_admissible(0.12) && seen(0.12, 9.0, 2.0).point[0] > 0.0);
        assert!(!is_admissible(0.13) && seen(0.13, 9.0, 2.0).point[0] < 0.0);
    }

    /// The angle scales, and near the axis that is the pinhole zoom.
    #[test]
    fn the_angle_scales() {
        let p = seen(0.01, 1.0_f64.tan(), 0.0).point;
        assert!((p[0] - 1.01_f64.tan()).abs() < 1e-12);
        let p = seen(0.01, 1e-3, 0.0).point;
        assert!((p[0] - 1.01e-3).abs() < 1e-10);
    }
}

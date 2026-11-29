//! Pixel noise of an ORB keypoint, the weight of its reprojection residual.

use crate::features::ScalePyramid;

/// How a reprojection residual is weighted by the octave its keypoint came from.
///
/// A feature without an octave weighs 1 px under either variant: optical-flow
/// frames carry octave 0 for their survivors, so `OctaveScaled` does not
/// change keyframes taken from them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum VisualInformation {
    /// 1 px at every octave.
    #[default]
    Unit,
    /// `factor^octave` px, ORB-SLAM3's `invSigma2 = 1 / scale^(2·octave)`: a
    /// keypoint found at a coarse level is localized only to that level's
    /// pixel size.
    OctaveScaled,
}

impl VisualInformation {
    /// Standard deviation (px) of a keypoint detected at `octave` of `pyramid`.
    pub fn sigma_px(self, octave: u8, pyramid: ScalePyramid) -> f32 {
        match self {
            Self::Unit => 1.0,
            Self::OctaveScaled => pyramid.factor.powi(i32::from(octave)) as f32,
        }
    }

    /// Whether every residual keeps unit weight, so callers can skip the scaling.
    pub fn is_unit(self) -> bool {
        self == Self::Unit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn octave_sigma_follows_the_pyramid_factor() {
        let pyramid = ScalePyramid::ORB;
        assert_eq!(VisualInformation::Unit.sigma_px(7, pyramid), 1.0);
        assert_eq!(VisualInformation::OctaveScaled.sigma_px(0, pyramid), 1.0);
        let coarse = VisualInformation::OctaveScaled.sigma_px(7, pyramid);
        assert!((coarse - 1.2f32.powi(7)).abs() < 1e-5, "{coarse}");
        let finer = ScalePyramid {
            factor: 1.1,
            n_levels: 8,
        };
        assert!(VisualInformation::OctaveScaled.sigma_px(7, finer) < coarse);
        assert!(VisualInformation::Unit.is_unit());
        assert!(!VisualInformation::OctaveScaled.is_unit());
    }
}

//! Noise of a stereo depth measurement, the weight of its BA depth residual.

use super::{STEREO_DEPTH_MIN_SIGMA, STEREO_DEPTH_REL_SIGMA};

/// How a stereo depth residual is weighted.
///
/// Depth from a rectified stereo pair is `z = f·b / d` (focal `f` px, baseline
/// `b` m, disparity `d` px). First-order error propagation gives
/// `σ_z = z² σ_d / (f·b)`: the noise grows with `z²`, where `Fixed` grows with
/// `z`. The two cross at `z = 0.05·f·b / σ_d`: 2.5 m for `f·b` = 50 px·m at 1 px.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StereoDepthSigma {
    /// `max(0.05·z, 0.02 m)`, the long-standing weight.
    #[default]
    Fixed,
    /// `z²·sigma_px / (f·b)`, floored at 0.02 m like `Fixed`.
    Disparity { sigma_px: f32 },
}

impl StereoDepthSigma {
    /// Standard deviation (m) of a stereo depth `z` (m) from a pair whose
    /// focal × baseline is `bf` (px·m). `Disparity` without a positive `bf`
    /// falls back to `Fixed`.
    pub fn sigma_m(self, z: f32, bf: Option<f32>) -> f32 {
        match (self, bf) {
            (Self::Disparity { sigma_px }, Some(bf)) if bf > 0.0 => {
                (z * z * sigma_px / bf).max(STEREO_DEPTH_MIN_SIGMA)
            }
            _ => (STEREO_DEPTH_REL_SIGMA * z).max(STEREO_DEPTH_MIN_SIGMA),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 752×480 stereo rig: focal 458.654 px × baseline 0.11008 m.
    const RIG_BF: f32 = 458.654 * 0.110_08;

    #[test]
    fn fixed_is_bit_identical_to_the_old_weight() {
        for z in [0.1f32, 0.4, 2.0, 5.0, 10.0] {
            let old = (STEREO_DEPTH_REL_SIGMA * z).max(STEREO_DEPTH_MIN_SIGMA);
            for bf in [Some(RIG_BF), None] {
                assert_eq!(
                    StereoDepthSigma::Fixed.sigma_m(z, bf).to_bits(),
                    old.to_bits()
                );
            }
        }
    }

    /// σ_z at 2, 5 and 10 m for σ_d = 1 px on that rig.
    #[test]
    fn disparity_sigma_on_a_752x480_rig() {
        let model = StereoDepthSigma::Disparity { sigma_px: 1.0 };
        for (z, expected) in [(2.0f32, 0.0792f32), (5.0, 0.495), (10.0, 1.98)] {
            let sigma = model.sigma_m(z, Some(RIG_BF));
            assert!(
                (sigma - expected).abs() / expected < 0.01,
                "z {z} m: {sigma}"
            );
        }
    }

    #[test]
    fn the_models_cross_at_the_predicted_depth() {
        let z = STEREO_DEPTH_REL_SIGMA * RIG_BF; // 0.05·f·b / σ_d, σ_d = 1 px
        let fixed = StereoDepthSigma::Fixed.sigma_m(z, Some(RIG_BF));
        let disparity = StereoDepthSigma::Disparity { sigma_px: 1.0 }.sigma_m(z, Some(RIG_BF));
        assert!((fixed - disparity).abs() < 1e-5, "{fixed} vs {disparity}");
    }

    #[test]
    fn disparity_without_a_baseline_falls_back_to_fixed() {
        let model = StereoDepthSigma::Disparity { sigma_px: 1.0 };
        for bf in [None, Some(0.0)] {
            assert_eq!(
                model.sigma_m(5.0, bf),
                StereoDepthSigma::Fixed.sigma_m(5.0, bf)
            );
        }
    }
}

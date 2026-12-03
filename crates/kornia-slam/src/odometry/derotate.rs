//! Camera 1 resampled at its own centre with camera 0's model and
//! orientation, `q = project_1(R_10 · unproject_0(p))`. A rotation about the
//! optical centre moves every depth alike, so the pair (camera 0, virtual
//! camera 1) differs by the baseline's parallax only and translation-only
//! KLT links it; on the Aria rig the views are 75° apart (S7 L1).

use kornia_3d::camera::CameraModel;
use kornia_algebra::{Mat3F64, Vec2F64};
use kornia_image::{Image, ImageError, ImageSize};
use kornia_imgproc::interpolation::{RemapQuantisation, RemapTable, remap_u8_table};
use kornia_imgproc::optical_flow_pyr_lk::{LkFrame, LkWindowError};

use super::window::{StereoView, ViewCamera};
use crate::tracking::flow_pool::FlowPoolError;
use crate::tracking::flow_tracker::{AcrossSearch, AcrossTemplates, track_between};

/// The virtual camera 1 of a two-camera rig and its latest frame.
pub(crate) struct DerotatedView {
    cameras: [ViewCamera; 2],
    /// `R_10`: camera-0 directions in camera 1.
    one_from_zero: Mat3F64,
    /// The two cameras' image sizes.
    sizes: [ImageSize; 2],
    table: RemapTable,
    image: Image<u8, 1>,
    frame: Option<LkFrame>,
    /// The LK window, px.
    window: usize,
    templates: AcrossTemplates,
}

/// Whether the rig turns a template's corner, `(window - 1) / 2 · √2` px
/// from its centre, by more than 1 px between the views: 8.1° at window 11.
pub(crate) fn needs_derotation(views: &[StereoView; 2], window: usize) -> bool {
    let rotation = views[1]
        .camera_from_primary
        .compose(&views[0].camera_from_primary.inverse())
        .rotation;
    let trace = rotation.x_axis.x + rotation.y_axis.y + rotation.z_axis.z;
    let angle = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0).acos();
    angle * (window.saturating_sub(1) as f64 / 2.0) * std::f64::consts::SQRT_2 > 1.0
}

fn image_error(error: ImageError) -> FlowPoolError {
    FlowPoolError::Frame(LkWindowError::from(error))
}

impl DerotatedView {
    /// The virtual camera of `views[1]`, with `views[0]`'s model and size;
    /// `sizes` are the two cameras' image sizes, `window` the LK window.
    pub(crate) fn new(
        views: &[StereoView; 2],
        sizes: [ImageSize; 2],
        window: usize,
    ) -> Result<Self, FlowPoolError> {
        let one_from_zero = views[1]
            .camera_from_primary
            .compose(&views[0].camera_from_primary.inverse())
            .rotation;
        let cameras = [views[0].camera.clone(), views[1].camera.clone()];
        let n = sizes[0].width * sizes[0].height;
        let (mut map_x, mut map_y) = (Vec::with_capacity(n), Vec::with_capacity(n));
        for k in 0..n {
            let p = [(k % sizes[0].width) as f32, (k / sizes[0].width) as f32];
            let [x, y] =
                rotated(&cameras[0], &cameras[1], one_from_zero, p).unwrap_or([f32::NAN; 2]);
            map_x.push(x);
            map_y.push(y);
        }
        let map = |data| Image::new(sizes[0], data).map_err(image_error);
        let table = RemapTable::from_maps(
            &map(map_x)?,
            &map(map_y)?,
            sizes[1],
            RemapQuantisation::Q10Trunc,
        )
        .map_err(image_error)?;
        Ok(Self {
            cameras,
            one_from_zero,
            sizes,
            table,
            image: Image::from_size_val(sizes[0], 0).map_err(image_error)?,
            frame: None,
            window,
            templates: AcrossTemplates::default(),
        })
    }

    pub(crate) fn sizes(&self) -> [ImageSize; 2] {
        self.sizes
    }

    /// Camera 1's pixel `real` in the virtual camera.
    pub(crate) fn to_virtual(&self, real: [f32; 2]) -> Option<[f32; 2]> {
        rotated(
            &self.cameras[1],
            &self.cameras[0],
            self.one_from_zero.transpose(),
            real,
        )
    }

    /// The virtual camera's pixel `virt` in camera 1.
    pub(crate) fn to_real(&self, virt: [f32; 2]) -> Option<[f32; 2]> {
        rotated(&self.cameras[0], &self.cameras[1], self.one_from_zero, virt)
    }

    /// Whether the level-0 template at virtual pixel `virt` samples camera 1
    /// only, none of the zero fill around it.
    pub(crate) fn covers(&self, virt: [f32; 2]) -> bool {
        // Half the window plus the bilinear tap.
        let r = (self.window / 2 + 1) as f32;
        let (w, h) = (
            self.sizes[1].width as f32 - 1.0,
            self.sizes[1].height as f32 - 1.0,
        );
        [[-r, -r], [r, -r], [-r, r], [r, r]].iter().all(|[dx, dy]| {
            self.to_real([virt[0] + dx, virt[1] + dy])
                .is_some_and(|[x, y]| (0.0..=w).contains(&x) && (0.0..=h).contains(&y))
        })
    }

    /// Resamples camera 1's `image` and builds its levels to `max_level`.
    pub(crate) fn prepare(
        &mut self,
        image: &Image<u8, 1>,
        frame_id: u64,
        max_level: usize,
    ) -> Result<(), FlowPoolError> {
        remap_u8_table(image, &mut self.image, &self.table).map_err(image_error)?;
        match self.frame.as_mut() {
            Some(frame) => frame.rebuild(&self.image, frame_id)?,
            None => self.frame = Some(LkFrame::new(&self.image, self.window, frame_id)?),
        }
        if let Some(frame) = self.frame.as_mut() {
            frame.build_coarse(max_level)?;
        }
        Ok(())
    }

    /// Camera 0's `pixel` in camera 1, tracked from camera 1's pixel
    /// `start` in the virtual view.
    pub(crate) fn link_from_primary(
        &mut self,
        primary: &LkFrame,
        pixel: [f32; 2],
        start: [f32; 2],
        search: &AcrossSearch,
    ) -> Option<[f32; 2]> {
        let start = self.to_virtual(start)?;
        let frame = self.frame.as_ref()?;
        let found = track_between(primary, frame, pixel, start, search, &mut self.templates)?;
        self.covers(found).then(|| self.to_real(found)).flatten()
    }

    /// Camera 1's `pixel` in camera 0, tracked from its virtual pixel to
    /// camera 0's `start`.
    pub(crate) fn link_to_primary(
        &mut self,
        primary: &LkFrame,
        pixel: [f32; 2],
        start: [f32; 2],
        search: &AcrossSearch,
    ) -> Option<[f32; 2]> {
        let virt = self.to_virtual(pixel).filter(|v| self.covers(*v))?;
        let frame = self.frame.as_ref()?;
        track_between(frame, primary, virt, start, search, &mut self.templates)
    }

    #[cfg(test)]
    pub(crate) fn image(&self) -> &Image<u8, 1> {
        &self.image
    }
}

/// Pixel `p` of camera `from` turned by `rotation` into camera `to`.
fn rotated(from: &ViewCamera, to: &ViewCamera, rotation: Mat3F64, p: [f32; 2]) -> Option<[f32; 2]> {
    let ray = from.unproject(&Vec2F64::new(f64::from(p[0]), f64::from(p[1])))?;
    let q = to.project(&(rotation * ray))?;
    Some([q.x as f32, q.y as f32])
}

//! Shared geometry, RLE and preprocessing primitives (inference-protocol / profile semantics).

mod color;
mod image;
mod opencv;
mod pil;
mod preprocess;
mod quad;
mod rle;
mod validate;

#[cfg(windows)]
pub(crate) use color::{color_fallback_allowed, map_src_channel};
pub use color::convert_color;
pub use image::{Image, ImageRef, LetterboxGeom, letterbox_geom, round_half_even};
pub use opencv::{resize_opencv_into, try_letterbox, try_resize_opencv};
#[cfg(test)]
pub use opencv::{letterbox, resize_opencv};
#[cfg(test)]
pub use pil::{resize_center_crop, resize_center_crop_with_offset, resize_pil};
pub use pil::{CenterCrop, try_resize_center_crop_with_offset, try_resize_pil};
#[cfg(windows)]
pub(crate) use pil::{PilPlan, cached_pil_plan, center_crop_plan};
pub use preprocess::{
    Canvas, Prepared, PreparedTensor, PreprocessError, TensorElem, preprocess_canvas,
    preprocess_for_profile, preprocess_for_profile_into,
};
#[cfg(windows)]
pub(crate) use preprocess::norm_lut;
pub use quad::{Quad, QuadMetrics, quad_iou, quad_iou_metrics, quad_metrics};
pub use rle::{MAX_RLE_PIXELS, RleError, rle_decode, rle_encode, rle_encode_checked};
pub(crate) use rle::WindowRle;
pub use validate::{
    GeomError, bbox_contains_polygon, obb_corners, validate_bbox, validate_keypoints, validate_obb,
    validate_polygon,
};

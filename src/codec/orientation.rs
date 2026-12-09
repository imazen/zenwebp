//! Orientation baking and probe-dimension adjustment for WebP EXIF orientation.

use whereat::{At, ResultAtExt};
use zencodec::decode::DecodeOutput;
use zencodec::{ImageInfo, Orientation, OrientationHint};

use crate::DecodeError;

#[track_caller]
pub(super) fn decode_orientation_error(
    error: At<zenpixels_convert::ConvertError>,
) -> At<DecodeError> {
    error
        .at()
        .at_crate(crate::at_crate_info())
        .map_error(|error| match error {
            zenpixels_convert::ConvertError::AllocationFailed => DecodeError::MemoryLimitExceeded,
            _ => DecodeError::InvalidParameter(alloc::format!("{error}")),
        })
}

// ── Orientation baking ──────────────────────────────────────────────────────
//
// WebP carries orientation only as the EXIF `Orientation` tag (TIFF tag 274);
// the bitstream dimensions are always the stored (coded) dimensions. So unlike
// HEIC's container `irot`/`imir` (which the probe folds into display dims),
// `to_image_info` always reports the coded dims + the intrinsic EXIF tag — which
// is exactly the `Preserve` contract. The bake path below transforms the decoded
// pixels and rewrites the reported dims/tag for the non-`Preserve` hints.

/// Whether `hint` puts the decoder on the bake path (transform the pixels) vs.
/// the preserve path (leave them stored-orientation).
///
/// Resolve the net [`Orientation`] to bake into the *stored* pixels for a given
/// hint, given the image's intrinsic EXIF `orientation`.
///
/// - [`Preserve`](OrientationHint::Preserve): nothing to bake — returns
///   [`Identity`](Orientation::Identity) (callers gate on [`OrientationHint::bakes`] first,
///   so this arm is only a defensive default).
/// - [`Correct`](OrientationHint::Correct): the intrinsic orientation (applying
///   it to stored pixels yields the upright image).
/// - [`ExactTransform`](OrientationHint::ExactTransform): the literal transform,
///   ignoring EXIF.
/// - [`CorrectAndTransform`](OrientationHint::CorrectAndTransform): the intrinsic
///   correction first, then the requested transform.
pub(super) fn resolve_orientation(hint: OrientationHint, intrinsic: Orientation) -> Orientation {
    match hint {
        OrientationHint::Preserve => Orientation::Identity,
        OrientationHint::Correct => intrinsic,
        OrientationHint::ExactTransform(t) => t,
        OrientationHint::CorrectAndTransform(t) => intrinsic.then(t),
        // `OrientationHint` is `#[non_exhaustive]`; treat any future variant as a
        // no-op bake rather than guessing — the reported tag stays consistent.
        _ => Orientation::Identity,
    }
}

/// Bake `hint` into a decoded [`DecodeOutput`].
///
/// On the [`Preserve`](OrientationHint::Preserve) path ([`OrientationHint::bakes`] is
/// `false`) the output is returned unchanged: pixels stay in stored orientation
/// and `ImageInfo` keeps the stored dims + intrinsic EXIF tag that
/// [`to_image_info`] already set.
///
/// Otherwise the resolved orientation (see [`resolve_orientation`]) is physically
/// applied to the pixels via [`zenpixels_convert::orient::apply_orientation_owned`],
/// and the reported `ImageInfo` is rewritten to the baked buffer's dimensions
/// with [`Orientation::Identity`] (the pixels are final — no orientation remains
/// to apply). The intrinsic EXIF orientation is read from the `ImageInfo` the
/// decode path already computed, so it matches what `probe()` reports.
pub(super) fn apply_orientation_to_output(
    output: DecodeOutput,
    hint: OrientationHint,
) -> Result<(DecodeOutput, Orientation), At<DecodeError>> {
    if !hint.bakes() {
        return Ok((output, Orientation::Identity));
    }
    let (buf, mut details) = output.into_parts();
    let resolved = resolve_orientation(hint, details.info.orientation);
    let baked = zenpixels_convert::orient::apply_orientation_owned(buf, resolved)
        .map_err(decode_orientation_error)
        .at_named("bake WebP orientation")
        .at_data(|| resolved.to_exif())?;

    details.info.width = baked.width();
    details.info.height = baked.height();
    details.info = details.info.with_orientation(Orientation::Identity);
    Ok((DecodeOutput::from_parts(baked, details), resolved))
}

/// Rewrite a probe [`ImageInfo`] (stored dims + intrinsic EXIF tag, as produced
/// by [`to_image_info`]) to match what [`apply_orientation_to_output`] will
/// report for `hint`.
///
/// On the [`Preserve`](OrientationHint::Preserve) path the info is returned
/// unchanged. On a bake hint the dims are set to the resolved orientation's
/// output geometry and the tag becomes [`Orientation::Identity`].
pub(super) fn report_probe_for_hint(mut info: ImageInfo, hint: OrientationHint) -> ImageInfo {
    if !hint.bakes() {
        return info;
    }
    let resolved = resolve_orientation(hint, info.orientation);
    let (ow, oh) = resolved.output_dimensions(info.width, info.height);
    info.width = ow;
    info.height = oh;
    info.with_orientation(Orientation::Identity)
}

//! zencodec trait implementations for zenwebp.
//!
//! Provides [`WebpEncoderConfig`] and [`WebpDecoderConfig`] types that implement
//! the 4-layer trait hierarchy from zencodec, wrapping the native zenwebp API.
//!
//! The native API remains untouched — this is a thin adapter layer.
//!
//! # Trait mapping
//!
//! | zencodec | zenwebp adapter |
//! |----------------|-----------------|
//! | `EncoderConfig` | [`WebpEncoderConfig`] |
//! | `EncodeJob` | [`WebpEncodeJob`] |
//! | `Encoder` | [`WebpEncoder`] |
//! | `RowEncoder` | [`WebpRowEncoder`] |
//! | `AnimationFrameEncoder` | [`WebpAnimationFrameEncoder`] |
//! | `DecoderConfig` | [`WebpDecoderConfig`] |
//! | `DecodeJob<'a>` | [`WebpDecodeJob`] |
//! | `Decode` | [`WebpDecoder`] |
//! | `AnimationFrameDecoder` | [`WebpAnimationFrameDecoder`] |

mod animation_decode;
mod animation_encode;
pub(crate) mod color;
mod decode;
pub(crate) mod encode;
mod operating_point;
mod orientation;
mod row_encode;
mod streaming;
#[cfg(test)]
mod tests;

pub use animation_decode::WebpAnimationFrameDecoder;
pub use animation_encode::WebpAnimationFrameEncoder;
pub use decode::{WebpDecodeJob, WebpDecoder, WebpDecoderConfig};
pub use encode::{WebpEncodeJob, WebpEncoder, WebpEncoderConfig};
pub use operating_point::WebpCustomParams;
pub use row_encode::WebpRowEncoder;
pub use streaming::WebpStreamingDecoder;

use whereat::{At, at};
use zencodec::decode::SinkError;
use zencodec::{ImageFormat, ImageInfo, ImageSequence, Orientation};

use crate::{DecodeError, EncodeError};

/// [`crate::decoder::alloc_util::AllocPreference`] mirror.
///
/// This is the single boundary where the optional `zencodec` policy crosses
/// into the codec-agnostic decoder. The native decode API never reaches here,
/// so it always sees [`CodecDefault`](crate::decoder::alloc_util::AllocPreference::CodecDefault).
#[inline]
fn alloc_pref_from_zencodec(
    pref: zencodec::resources::AllocPreference,
) -> crate::decoder::alloc_util::AllocPreference {
    use crate::decoder::alloc_util::AllocPreference as Internal;
    match pref {
        zencodec::resources::AllocPreference::Fallible => Internal::Fallible,
        zencodec::resources::AllocPreference::Infallible => Internal::Infallible,
        // CodecDefault and any future #[non_exhaustive] variant → defer to the
        // per-site default.
        _ => Internal::CodecDefault,
    }
}

// ── Error envelope bridges (Pattern B) ───────────────────────────────────────
//
// The zencodec trait impls below surface `At<zencodec::CodecError>` — the
// codec-agnostic envelope — so a generic consumer recovers the
// [`ErrorCategory`](zencodec::ErrorCategory) **and** the codec name *through
// `Dyn*` dispatch*. Once a result is erased to a `BoxedError`
// (`Box<dyn Error + Send + Sync>`), the concrete native error is no longer
// downcastable, so a native `type Error` would lose its category; the envelope
// is a single concrete type a consumer can recover after any erasure.
//
// The native [`EncodeError`] / [`DecodeError`] stay as the *detail* and the
// *category source*: [`CodecError::of`](zencodec::CodecError::of) reads both the
// category and `codec_name()` (`Some("zenwebp")`) from the value and keeps the
// `At` location trace on the outside.
//
// Only `EncodeError` and `DecodeError` flow out of a zencodec trait method, so
// only they need a bridge: `MuxError` is mapped to `EncodeError` before it exits,
// `ValidationError` is config-only (not on any trait path), and `ProbeError` is
// discarded on the `source_encoding_details` probe.
//
// Two conversion shapes appear below:
// - A **bare** native value (`EncodeError::from(op)`) → these `From` impls give a
//   plain `.into()` / `?` (used by the `reject` / policy-decline stubs).
// - An **already-located** `At<native>` (the common case: every `at!(...)` site
//   and every helper that returns `At<native>`) → converted explicitly with
//   [`CodecError::of`](zencodec::CodecError::of), which keeps the existing `at!`
//   location trace on the *outside* as `At<CodecError>`. `At` is a foreign,
//   non-`#[fundamental]` type, so `From<At<native>> for At<CodecError>` is
//   forbidden by the orphan rule — hence the explicit `.map_err(CodecError::of)`
//   rather than a blanket `?`.

impl From<EncodeError> for At<zencodec::CodecError> {
    #[track_caller]
    fn from(e: EncodeError) -> Self {
        zencodec::CodecError::of(at!(e))
    }
}

impl From<DecodeError> for At<zencodec::CodecError> {
    #[track_caller]
    fn from(e: DecodeError) -> Self {
        zencodec::CodecError::of(at!(e))
    }
}

fn categorized_error(
    error: impl zencodec::errors::CategorizedError + core::error::Error + Send + Sync + 'static,
) -> zencodec::CodecError {
    zencodec::CodecError::from_parts(
        Some("zenwebp"),
        error.category(),
        alloc::boxed::Box::new(error),
    )
}

/// Wrap a typed [`zencodec::LimitExceeded`] cause in the codec error envelope
/// so callers can downcast the exact limit kind across every trait boundary.
#[track_caller]
fn wrap_limit_error(error: zencodec::LimitExceeded) -> At<zencodec::CodecError> {
    at!(categorized_error(error))
}

/// Bridge a decode-sink error into the same envelope used by native decode.
#[track_caller]
fn wrap_sink_to_codec(e: SinkError) -> At<zencodec::CodecError> {
    zencodec::CodecError::of(at!(DecodeError::InvalidParameter(alloc::format!("{e}"))))
}

/// Enforce an optional input-byte limit on the decode path, preserving the
/// typed [`zencodec::LimitExceeded::InputSize`] cause.
#[track_caller]
fn check_input_size_limit(
    data_len: usize,
    limit: Option<u64>,
) -> Result<(), At<zencodec::CodecError>> {
    if let Some(max) = limit
        && data_len as u64 > max
    {
        return Err(wrap_limit_error(zencodec::LimitExceeded::InputSize {
            actual: data_len as u64,
            max,
        }));
    }
    Ok(())
}

/// A stored job pulse as the native layer takes it: the native requests check
/// a pulse and a stop separately, so one value passed as both would be checked
/// twice per poll. A pulse that can report is the native pulse and checks
/// itself. One that never reports is only a stop: zencodec's deprecated
/// `with_stop` wraps its token in `how_far::StopOnly`, so it polls exactly where
/// the token did, and skipping its reports skips only counting work.
fn native_controls(
    pulse: Option<&how_far::SharedPulse>,
) -> (Option<&dyn enough::Stop>, Option<&dyn how_far::Pulse>) {
    match pulse {
        Some(pulse) if how_far::Report::may_report(pulse) => (None, Some(pulse)),
        Some(pulse) => (Some(pulse), None),
        None => (None, None),
    }
}

/// The job's and a call's cancellation, checked in that order.
struct AnimationStops<'a> {
    job: Option<&'a dyn enough::Stop>,
    call: Option<&'a dyn enough::Stop>,
}
impl enough::Stop for AnimationStops<'_> {
    fn check(&self) -> Result<(), enough::StopReason> {
        if let Some(s) = self.job {
            s.check()?;
        }
        if let Some(s) = self.call {
            s.check()?;
        }
        Ok(())
    }
}

/// Convert a native `crate::ImageInfo` to a `zencodec::ImageInfo`.
///
/// `loop_count` is optional because lightweight probing paths may not have
/// parsed the ANIM chunk. When available (e.g. from the animation decoder),
/// pass `Some(count)` where `0` means infinite looping.
fn to_image_info(native: &crate::ImageInfo, loop_count: Option<Option<u32>>) -> ImageInfo {
    let channel_count: u8 = if native.has_alpha { 4 } else { 3 };
    let mut info = ImageInfo::new(native.width, native.height, ImageFormat::WebP)
        .with_alpha(native.has_alpha)
        .with_bit_depth(8)
        .with_channel_count(channel_count)
        .with_sequence(if native.has_animation {
            ImageSequence::Animation {
                frame_count: Some(native.frame_count),
                loop_count: loop_count.unwrap_or(None),
                random_access: false,
            }
        } else {
            ImageSequence::Single
        });
    if let Some(ref icc) = native.icc_profile {
        // WebP signals color only via the ICCP chunk (no CICP carrier), so an
        // embedded profile is authoritative. Set it explicitly rather than
        // relying on `ColorAuthority`'s default.
        info = info
            .with_icc_profile(icc.clone())
            .with_color_authority(zencodec::color::ColorAuthority::Icc);
    }
    if let Some(ref exif) = native.exif {
        // Extract orientation from EXIF before storing the raw blob.
        // WebP EXIF is raw TIFF bytes (no Exif\0\0 prefix).
        if let Some(orient_val) = crate::exif_orientation::parse_orientation(exif) {
            info = info.with_orientation(Orientation::from_exif(orient_val).unwrap_or_default());
        }
        info = info.with_exif(exif.clone());
    }
    if let Some(ref xmp) = native.xmp {
        info = info.with_xmp(xmp.clone());
    }
    info
}

/// Apply decode policy to strip disallowed metadata from an `ImageInfo`.
fn apply_decode_policy(
    policy: Option<&zencodec::decode::DecodePolicy>,
    mut info: ImageInfo,
) -> ImageInfo {
    if let Some(policy) = policy {
        if !policy.resolve_icc(true) {
            info.source_color.icc_profile = None;
        }
        if !policy.resolve_exif(true) {
            info.embedded_metadata.exif = None;
        }
        if !policy.resolve_xmp(true) {
            info.embedded_metadata.xmp = None;
        }
    }
    info
}

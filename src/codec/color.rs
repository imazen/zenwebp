//! Color-space lowering, ICC resolution, and pixel-buffer error mapping.

use alloc::borrow::Cow;
use alloc::sync::Arc;

use whereat::{At, at};
use zenpixels::{AlphaMode, ColorSpace, PixelFormat, SampleType, Transfer};

use super::encode::ENCODE_CAPABILITIES;
use crate::{DecodeError, EncodeError, PixelLayout};

#[track_caller]
pub(super) fn decode_color_error(error: At<zenpixels::ColorError>) -> At<DecodeError> {
    error
        .at()
        .at_crate(crate::at_crate_info())
        .map_error(|error| DecodeError::InvalidParameter(alloc::format!("{error}")))
}

#[track_caller]
pub(super) fn decode_buffer_error(error: At<zenpixels::BufferError>) -> At<DecodeError> {
    error
        .at()
        .at_crate(crate::at_crate_info())
        .map_error(|error| match error {
            zenpixels::BufferError::AllocationFailed => DecodeError::MemoryLimitExceeded,
            _ => DecodeError::InvalidParameter(alloc::format!("{error}")),
        })
}

pub(super) fn active_icc(color: &ColorSpace) -> Option<&Arc<[u8]>> {
    match color {
        ColorSpace::Icc { profile, .. } => Some(profile),
        _ => None,
    }
}

#[track_caller]
pub(super) fn encode_buffer_error(error: At<zenpixels::BufferError>) -> At<EncodeError> {
    error
        .at()
        .at_crate(crate::at_crate_info())
        .map_error(|error| match error {
            zenpixels::BufferError::AllocationFailed => EncodeError::LimitExceeded(
                zencodec::errors::LimitKind::Memory,
                "pixel row packing allocation failed".into(),
            ),
            _ => EncodeError::InvalidBufferSize(alloc::format!("{error}")),
        })
}

/// Shared still/animation lowering: WebP has ICC as its sole color carrier.
pub(super) fn resolve_webp_icc<'a>(
    spec: &'a PixelFormat,
    authored_icc: Option<&'a Arc<[u8]>>,
    mut cicp: Option<zencodec::Cicp>,
    policy: zencodec::ColorEmitPolicy,
    layout: PixelLayout,
) -> Result<Option<Cow<'a, [u8]>>, At<EncodeError>> {
    // Gray expands to RGB, RGBX loses its padding and the native float
    // adapter writes sRGB-transfer codes. Plan against the stored samples.
    let alpha = match layout {
        PixelLayout::La8 | PixelLayout::Rgba8 | PixelLayout::Bgra8 | PixelLayout::Argb8 => {
            AlphaMode::Straight
        }
        _ => AlphaMode::None,
    };
    let active = active_icc(spec.color());
    if let (Some(active), Some(authored)) = (active, authored_icc)
        && active != authored
    {
        return Err(at!(EncodeError::IccSynthesisUnavailable(
            "authored ICC differs from the current RGB ICC".into()
        )));
    }
    let mut source = zencodec::SourceColor::default().with_channel_count(3);
    let mut current = match spec.color() {
        ColorSpace::Gray {
            transfer,
            range,
            diffuse_white,
            ..
        } => ColorSpace::rgb(
            zenpixels::Primaries::Bt709,
            *transfer,
            *range,
            alpha,
            *diffuse_white,
        ),
        color => color.clone().with_alpha(alpha),
    };
    if spec.layout().sample() == SampleType::F32 {
        current = current.with_transfer(Transfer::Srgb);
        if let Some(c) = cicp.as_mut()
            && c.transfer_characteristics == 8
        {
            c.transfer_characteristics = 13;
        }
    }

    let icc = authored_icc.or(active);
    if let Some(icc) = icc {
        if zenpixels::IccColorSpace::from_icc(icc) != Some(zenpixels::IccColorSpace::Rgb) {
            return Err(at!(EncodeError::IccSynthesisUnavailable(
                "WebP output requires an RGB ICC profile".into()
            )));
        }
        // The legacy metadata entry point also permits an explicit ICC
        // declaration for RGB byte views made with the default spec.
        current = ColorSpace::icc(
            icc.clone(),
            3,
            alpha,
            zenpixels::RenderingIntent::RelativeColorimetric,
        );
        source = source
            .with_icc_profile(icc.clone())
            .with_color_authority(zencodec::color::ColorAuthority::Icc);
    } else if let Some(c) = cicp {
        source = source
            .with_cicp(c)
            .with_color_authority(zencodec::color::ColorAuthority::Cicp);
        if current == ColorSpace::SRGB.with_alpha(alpha) {
            if c.matrix_coefficients != 0 || !c.full_range {
                return Err(at!(EncodeError::IccSynthesisUnavailable(
                    "CICP must describe full-range RGB codes for WebP ICC export".into()
                )));
            }
            current = c.to_color_space(alpha).unwrap_or_else(|_| {
                ColorSpace::SRGB
                    .with_alpha(alpha)
                    .with_primaries(zenpixels::Primaries::Unknown)
                    .with_transfer(Transfer::Unknown)
            });
        }
    }

    let plan = zencodec::color::resolve_color_emit(&source, &current, &ENCODE_CAPABILITIES, policy)
        .map_err(|error| {
            let message = if matches!(
                current,
                ColorSpace::Rgb {
                    transfer: Transfer::Hlg(_),
                    ..
                }
            ) {
                "HLG needs an explicit rendering-qualified RGB ICC profile".into()
            } else {
                alloc::format!("{error}")
            };
            at!(EncodeError::IccSynthesisUnavailable(message))
        })?;
    match plan.icc {
        zencodec::color::IccDisposition::KeepSource => {
            Ok(icc.map(|profile| Cow::Borrowed(profile.as_ref())))
        }
        zencodec::color::IccDisposition::Drop => Ok(None),
        zencodec::color::IccDisposition::SynthesizeFrom(cicp) => {
            use zenpixels_convert::icc_profiles::SynthesizedIcc;
            match SynthesizedIcc::for_cicp(cicp) {
                SynthesizedIcc::Profile(bytes) => Ok(Some(bytes)),
                outcome => Err(at!(EncodeError::IccSynthesisUnavailable(alloc::format!(
                    "CICP primaries {} / transfer {} ({outcome:?}); {}",
                    cicp.color_primaries,
                    cicp.transfer_characteristics,
                    if cicp.transfer_characteristics == 18 {
                        "supply an ICC profile with explicit HLG rendering or convert to a supported output"
                    } else if matches!(outcome, SynthesizedIcc::IccDbDisabled) {
                        "enable cms (ICC database) or supply an RGB ICC profile"
                    } else {
                        "supply an RGB ICC profile or convert to a supported output"
                    }
                )))),
            }
        }
        zencodec::color::IccDisposition::SynthesizeGrayFrom(_) => {
            Err(at!(EncodeError::IccSynthesisUnavailable(
                "gray inputs expand to RGB before WebP ICC export".into()
            )))
        }
        _ => Err(at!(EncodeError::IccSynthesisUnavailable(
            "unsupported ICC emission disposition".into()
        ))),
    }
}

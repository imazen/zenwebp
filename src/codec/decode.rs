//! WebP decoder configuration, decode job, single-image decoder, and push-decode adapters.

use alloc::borrow::Cow;
use alloc::sync::Arc;
use alloc::vec::Vec;

use whereat::{At, ResultAtExt, at};
use zencodec::decode::{DecodeOutput, OutputInfo, SinkError};
use zencodec::{
    ImageFormat, ImageInfo, ImageSequence, Orientation, OrientationHint, ResourceLimits,
    UnsupportedOperation,
};
use zenpixels::{AlphaMode, ColorSpace, PixelBuf, PixelFormat, SampleLayout, Transfer};

use super::animation_decode::{
    AnimDecoderOwner, NativeAnimationFrameDecoder, OwnedAnimDecoder, StillAnimation,
    WebpAnimationFrameDecoder, WebpAnimationInner,
};
use super::color::{decode_buffer_error, decode_color_error};
use super::orientation::{apply_orientation_to_output, report_probe_for_hint, resolve_orientation};
use super::streaming::WebpStreamingDecoder;
use super::{
    alloc_pref_from_zencodec, apply_decode_policy, check_input_size, native_controls,
    to_image_info, wrap_sink_to_codec,
};
use crate::mux::AnimationDecoder;
use crate::{DecodeConfig, DecodeError, DecodeRequest, PixelLayout};

// ── Decoding ────────────────────────────────────────────────────────────────

/// WebP decoder configuration implementing [`zencodec::decode::DecoderConfig`].
///
/// Wraps [`DecodeConfig`] for the trait interface.
#[derive(Clone, Debug)]
pub struct WebpDecoderConfig {
    inner: DecodeConfig,
}

impl WebpDecoderConfig {
    /// Create a new decoder config with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: DecodeConfig::default(),
        }
    }

    /// Set the chroma upsampling method.
    #[must_use]
    pub fn with_upsampling(mut self, method: crate::decoder::UpsamplingMethod) -> Self {
        self.inner = self.inner.upsampling(method);
        self
    }

    /// Set chroma dithering strength (0=off, 100=max). Default: 50.
    #[must_use]
    pub fn with_dithering_strength(mut self, strength: u8) -> Self {
        self.inner = self.inner.with_dithering_strength(strength);
        self
    }

    /// Set resource limits on the inner decode config.
    #[must_use]
    pub fn with_limits(mut self, limits: ResourceLimits) -> Self {
        if let Some(px) = limits.max_pixels {
            self.inner.limits = self.inner.limits.max_total_pixels(px);
        }
        if let Some(mem) = limits.max_memory_bytes {
            self.inner.limits = self.inner.limits.max_memory(mem);
        }
        if limits.max_width.is_some() || limits.max_height.is_some() {
            self.inner.limits = self.inner.limits.max_dimensions(
                limits.max_width.unwrap_or(u32::MAX),
                limits.max_height.unwrap_or(u32::MAX),
            );
        }
        self
    }

    /// Access the underlying [`DecodeConfig`].
    #[must_use]
    pub fn inner(&self) -> &DecodeConfig {
        &self.inner
    }

    /// Mutably access the underlying [`DecodeConfig`].
    pub fn inner_mut(&mut self) -> &mut DecodeConfig {
        &mut self.inner
    }

    /// Convenience: probe image header.
    pub fn probe_header(&self, data: &[u8]) -> Result<ImageInfo, At<zencodec::CodecError>> {
        use zencodec::decode::{DecodeJob, DecoderConfig};
        <Self as DecoderConfig>::job(self.clone()).probe(data)
    }

    /// Convenience: decode image with this config.
    pub fn decode(&self, data: &[u8]) -> Result<DecodeOutput, At<zencodec::CodecError>> {
        use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
        <Self as DecoderConfig>::job(self.clone())
            .decoder(Cow::Borrowed(data), &[])
            .at()?
            .decode()
    }
}

impl Default for WebpDecoderConfig {
    fn default() -> Self {
        Self::new()
    }
}

static DECODE_DESCRIPTORS: &[PixelFormat] = &[
    PixelFormat::RGB8_SRGB,
    PixelFormat::RGBA8_SRGB,
    PixelFormat::BGRA8_SRGB,
];

pub(super) static DECODE_CAPABILITIES: zencodec::decode::DecodeCapabilities =
    zencodec::decode::DecodeCapabilities::new()
        .with_incremental(true)
        .with_icc(true)
        .with_exif(true)
        .with_xmp(true)
        .with_stop(true)
        .with_animation(true)
        .with_cheap_probe(true)
        .with_native_alpha(true)
        .with_streaming(true)
        .with_inventory(cfg!(feature = "inventory"))
        .with_enforces_max_pixels(true)
        .with_enforces_max_memory(true)
        .with_enforces_max_input_bytes(true);

impl zencodec::decode::DecoderConfig for WebpDecoderConfig {
    type Error = At<zencodec::CodecError>;
    type Job<'a> = WebpDecodeJob;

    fn formats() -> &'static [ImageFormat] {
        &[ImageFormat::WebP]
    }

    fn supported_pixel_formats() -> &'static [PixelFormat] {
        DECODE_DESCRIPTORS
    }

    fn capabilities() -> &'static zencodec::decode::DecodeCapabilities {
        &DECODE_CAPABILITIES
    }

    fn estimate_decode_resources(
        &self,
        image: &zencodec::estimate::ImageCharacteristics,
        compute: &zencodec::estimate::ComputeEnvironment,
    ) -> zencodec::estimate::ResourceEstimate {
        use zencodec::estimate::{ResourceEstimate, ThreadingInformation};
        let bpp = image.pixel_format().layout().bytes_per_pixel() as u8;
        // `estimate_decode` returns the VP8 working set (fixed decoder state +
        // ~12 B/px for the row cache, reconstruction buffer and loop-filter
        // accumulator) separately from the output buffer; peak holds both at
        // once. zenwebp decode is single-threaded (the 2-thread pipeline was
        // measured net-negative — see CLAUDE.md), so model it as SERIAL.
        let d = crate::heuristics::estimate_decode(image.width(), image.height(), bpp);
        let peak = d.peak_memory_bytes.saturating_add(d.output_bytes);
        ResourceEstimate::new(peak, d.time_ms as u64)
            .with_threading(ThreadingInformation::SERIAL)
            .at_cores(compute.cores())
    }

    fn job<'a>(self) -> Self::Job<'a> {
        WebpDecodeJob {
            config: self,
            pulse: None,
            limits: ResourceLimits::none(),
            start_frame_index: 0,
            policy: None,
            preferred: Vec::new(),
            orientation: OrientationHint::Preserve,
        }
    }
}

// ── Decode Job ──────────────────────────────────────────────────────────────

/// Per-operation WebP decode job.
#[derive(Clone)]
pub struct WebpDecodeJob {
    config: WebpDecoderConfig,
    /// The operation pulse (a legacy `with_stop` token arrives wrapped in one).
    pulse: Option<how_far::SharedPulse>,
    limits: ResourceLimits,
    start_frame_index: u32,
    policy: Option<zencodec::decode::DecodePolicy>,
    preferred: Vec<PixelFormat>,
    /// How to handle the image's stored EXIF orientation.
    ///
    /// Default: [`OrientationHint::Preserve`] — the zencodec ecosystem default.
    /// Under `Preserve` the decoder does **not** bake the orientation into the
    /// pixels: [`decode`](zencodec::decode::Decode::decode) returns pixels in
    /// stored orientation and [`ImageInfo`] reports the stored (coded)
    /// dimensions plus the intrinsic EXIF [`Orientation`]. Under
    /// [`Correct`](OrientationHint::Correct) the decoder applies the orientation
    /// and reports display dimensions with [`Orientation::Identity`]. Either way
    /// [`ImageInfo::display_width`]/[`display_height`](ImageInfo::display_height)
    /// yield the upright dimensions.
    ///
    /// Set per-job via
    /// [`DecodeJob::with_orientation`](zencodec::decode::DecodeJob::with_orientation).
    orientation: OrientationHint,
}

impl WebpDecodeJob {
    /// Set preferred pixel formats for `output_info()` prediction.
    ///
    /// This is an inherent method (not part of the trait) because
    /// `output_info()` does not receive a `preferred` list.
    /// Call this before `output_info()` to predict the actual decode format.
    #[must_use]
    pub fn with_preferred(mut self, preferred: &[PixelFormat]) -> Self {
        self.preferred = preferred.to_vec();
        self
    }

    /// Apply decode policy to strip metadata from an `ImageInfo`.
    fn apply_policy_to_info(&self, info: ImageInfo) -> ImageInfo {
        apply_decode_policy(self.policy.as_ref(), info)
    }

    fn build_config(&self) -> DecodeConfig {
        let mut cfg = self.config.inner.clone();
        if let Some(px) = self.limits.max_pixels {
            cfg.limits = cfg.limits.max_total_pixels(px);
        }
        if let Some(mem) = self.limits.max_memory_bytes {
            cfg.limits = cfg.limits.max_memory(mem);
        }
        if self.limits.max_width.is_some() || self.limits.max_height.is_some() {
            cfg.limits = cfg.limits.max_dimensions(
                self.limits.max_width.unwrap_or(u32::MAX),
                self.limits.max_height.unwrap_or(u32::MAX),
            );
        }
        if let Some(max_frames) = self.limits.max_frames {
            cfg.limits = cfg.limits.max_frame_count(max_frames as u64);
        }
        // Honor the allocation-fallibility preference for the big
        // untrusted-sized decode buffers (output, VP8 row cache, lossless
        // plane). The native decode API leaves this at CodecDefault.
        cfg.limits = cfg.limits.with_alloc_pref(alloc_pref_from_zencodec(
            self.limits.prefer_fallible_allocations,
        ));
        cfg
    }

    fn effective_input_size_limit(&self) -> Option<u64> {
        self.limits
            .max_input_bytes
            .or(self.config.inner.limits.max_file_size)
    }
    fn native_streaming_decoder<'a>(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<WebpStreamingDecoder, At<zencodec::CodecError>> {
        if let Some(max) = self.effective_input_size_limit()
            && data.len() as u64 > max
        {
            return Err(zencodec::CodecError::of(at!(
                DecodeError::InvalidParameter(alloc::format!(
                    "input size {} exceeds limit {}",
                    data.len(),
                    max
                ))
            )));
        }

        let cfg = self.build_config();
        let dither_strength = cfg.dithering_strength;
        // The strip pipeline only implements fancy upsampling. Reject
        // point-sampled requests so callers fall back to the full decode,
        // which honors `UpsamplingMethod::Simple`.
        if cfg.upsampling == crate::decoder::UpsamplingMethod::Simple {
            return Err(zencodec::CodecError::of(at!(
                DecodeError::UnsupportedFeature(
                    "streaming decode supports fancy upsampling only".into(),
                )
            )));
        }

        // Determine bpp from preferred list
        let has_alpha_preferred = preferred.contains(&PixelFormat::RGBA8_SRGB)
            || preferred.contains(&PixelFormat::BGRA8_SRGB);
        let default_bpp: usize = if has_alpha_preferred { 4 } else { 3 };

        // Parse RIFF/WebP container
        let data_ref: &[u8] = &data;
        if data_ref.len() < 20 {
            return Err(zencodec::CodecError::of(at!(
                DecodeError::NotEnoughInitData
            )));
        }
        if &data_ref[..4] != b"RIFF" {
            let mut sig = [0u8; 4];
            sig.copy_from_slice(&data_ref[..4]);
            return Err(zencodec::CodecError::of(at!(
                DecodeError::RiffSignatureInvalid(sig)
            )));
        }
        if &data_ref[8..12] != b"WEBP" {
            let mut sig = [0u8; 4];
            sig.copy_from_slice(&data_ref[8..12]);
            return Err(zencodec::CodecError::of(at!(
                DecodeError::WebpSignatureInvalid(sig)
            )));
        }

        let first_chunk = &data_ref[12..16];

        match first_chunk {
            b"VP8 " => {
                let chunk_size =
                    u32::from_le_bytes([data_ref[16], data_ref[17], data_ref[18], data_ref[19]])
                        as usize;
                let vp8_start = 20;
                let vp8_end = (vp8_start + chunk_size).min(data_ref.len());
                let vp8_data = &data_ref[vp8_start..vp8_end];

                // Probe info for the trait
                let native_info = crate::ImageInfo::from_webp(data_ref).ok();
                let info = if let Some(ref ni) = native_info {
                    to_image_info(ni, None)
                } else {
                    // Fallback: will be populated after header parse
                    ImageInfo::new(0, 0, ImageFormat::WebP)
                };

                WebpStreamingDecoder::new(
                    vp8_data,
                    None,
                    default_bpp,
                    preferred,
                    info,
                    dither_strength,
                    cfg.limits.alloc_pref,
                )
                .map_err(zencodec::CodecError::of)
            }
            b"VP8X" => {
                use crate::mux::WebPDemuxer;
                let demuxer = WebPDemuxer::new(data_ref)
                    .map_err_at(|inner| {
                        DecodeError::InvalidParameter(alloc::format!("demux error: {inner}"))
                    })
                    .map_err(zencodec::CodecError::of)?;

                if demuxer.is_animated() {
                    return Err(zencodec::CodecError::of(at!(
                        DecodeError::UnsupportedFeature(
                            "streaming decode does not support animation".into()
                        )
                    )));
                }

                let frame = demuxer
                    .frame(1)
                    .ok_or_else(|| zencodec::CodecError::of(at!(DecodeError::ChunkMissing)))?;

                if !frame.is_lossy {
                    return Err(zencodec::CodecError::of(at!(
                        DecodeError::UnsupportedFeature(
                            "streaming decode only supports lossy VP8, got VP8L".into()
                        )
                    )));
                }

                // Decode alpha plane up front (it's small: width*height bytes)
                let alpha_plane = if let Some(alpha_data) = frame.alpha_data {
                    let native_info =
                        crate::ImageInfo::from_webp(data_ref).map_err(zencodec::CodecError::of)?;
                    let w = native_info.width as u16;
                    let h = native_info.height as u16;
                    let alpha_chunk =
                        crate::decoder::extended::read_alpha_chunk(alpha_data, w, h, &cfg.limits)
                            .map_err(zencodec::CodecError::of)?;

                    // Apply alpha filtering to produce final alpha plane
                    let fw = usize::from(w);
                    let fh = usize::from(h);
                    // Full-frame alpha plane from header dims → fallible by
                    // default (#63/#78-B).
                    let mut alpha_out = crate::decoder::alloc_util::alloc_zeroed(
                        cfg.limits.alloc_pref,
                        true,
                        fw * fh,
                    )
                    .map_err(|_| zencodec::CodecError::of(at!(DecodeError::MemoryLimitExceeded)))?;
                    for y in 0..fh {
                        for x in 0..fw {
                            let predictor =
                                crate::decoder::extended::get_alpha_predictor_from_alpha(
                                    x,
                                    y,
                                    fw,
                                    alpha_chunk.filtering_method,
                                    &alpha_out,
                                );
                            let idx = y * fw + x;
                            alpha_out[idx] = predictor.wrapping_add(alpha_chunk.data[idx]);
                        }
                    }
                    Some(alpha_out)
                } else {
                    None
                };

                let native_info = crate::ImageInfo::from_webp(data_ref).ok();
                let info = if let Some(ref ni) = native_info {
                    to_image_info(ni, None)
                } else {
                    ImageInfo::new(0, 0, ImageFormat::WebP)
                };

                let bpp = if alpha_plane.is_some() {
                    4
                } else {
                    default_bpp
                };

                WebpStreamingDecoder::new(
                    frame.bitstream,
                    alpha_plane,
                    bpp,
                    preferred,
                    info,
                    dither_strength,
                    cfg.limits.alloc_pref,
                )
                .map_err(zencodec::CodecError::of)
            }
            b"VP8L" => Err(zencodec::CodecError::of(at!(
                DecodeError::UnsupportedFeature(
                    "streaming decode does not support lossless VP8L".into()
                )
            ))),
            _ => Err(zencodec::CodecError::of(at!(
                DecodeError::UnsupportedFeature(alloc::format!(
                    "streaming decode: unsupported chunk type {first_chunk:?}"
                ))
            ))),
        }
    }
}

impl<'a> zencodec::decode::DecodeJob<'a> for WebpDecodeJob {
    type Error = At<zencodec::CodecError>;
    type Dec = WebpDecoder<'a>;
    type StreamDec = WebpStreamingDecoder;
    type AnimationFrameDec = WebpAnimationFrameDecoder;

    /// Cancellation and progress. Still decodes (one-shot, scanline-batch and
    /// push) declare the image height and report decoded rows; with a pulse
    /// the scanline-batch decoder takes its full-image path, like any stop
    /// token. Animation decoders declare the frame count and report one unit
    /// per decoded frame.
    fn with_pulse(mut self, pulse: how_far::SharedPulse) -> Self {
        self.pulse = Some(pulse);
        self
    }

    fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
        self
    }

    fn try_set_policy(
        &mut self,
        policy: zencodec::decode::DecodePolicy,
    ) -> Result<(), UnsupportedOperation> {
        use zencodec::decode::DecodePolicy;
        if policy == DecodePolicy::none() {
            self.policy = None;
            return Ok(());
        }
        let mut admitted = DecodePolicy::none();
        admitted.allow_icc = policy.allow_icc;
        admitted.allow_exif = policy.allow_exif;
        admitted.allow_xmp = policy.allow_xmp;
        admitted.allow_animation = policy.allow_animation;
        if admitted != policy {
            return Err(UnsupportedOperation::DecodePolicy);
        }
        self.policy = Some(policy);
        Ok(())
    }

    fn with_orientation(mut self, hint: OrientationHint) -> Self {
        self.orientation = hint;
        self
    }

    fn with_start_frame_index(mut self, index: u32) -> Self {
        self.start_frame_index = index;
        self
    }

    fn probe(&self, data: &[u8]) -> Result<ImageInfo, At<zencodec::CodecError>> {
        let mut info = match crate::ImageInfo::from_webp(data) {
            Ok(native) => to_image_info(&native, None),
            Err(error)
                if matches!(error.error(), DecodeError::ChunkMissing)
                    && data.len() >= 30
                    && (data.len() as u64)
                        < u64::from(u32::from_le_bytes(data[4..8].try_into().unwrap())) + 8
                    && &data[12..16] == b"VP8X"
                    && data[16..20] == 10u32.to_le_bytes() =>
            {
                // The VP8X canvas header is complete even when no image chunk
                // has arrived. Reuse the native parser; frame count is unknown
                // until the container walk sees the frames.
                let mut reader = crate::slice_reader::SliceReader::new(&data[20..30]);
                let header = crate::decoder::extended::read_extended_header(&mut reader)
                    .at()
                    .map_err(zencodec::CodecError::of)?;
                let mut info =
                    ImageInfo::new(header.canvas_width, header.canvas_height, ImageFormat::WebP)
                        .with_alpha(header.alpha)
                        .with_bit_depth(8)
                        .with_channel_count(if header.alpha { 4 } else { 3 });
                if header.animation {
                    info = info.with_sequence(ImageSequence::Animation {
                        frame_count: None,
                        loop_count: None,
                        random_access: false,
                    });
                }
                info
            }
            Err(error) => return Err(zencodec::CodecError::of(error)),
        };
        // Report consistently with what `decode()` will produce. `Preserve`
        // (default) keeps `to_image_info`'s stored dims + intrinsic EXIF tag.
        // The bake hints report the display (post-orientation) dims + Identity.
        info = report_probe_for_hint(info, self.orientation);
        if let Ok(probe) = crate::detect::probe(data) {
            info = info.with_source_encoding_details(probe);
        }
        Ok(self.apply_policy_to_info(info))
    }

    #[cfg(feature = "inventory")]
    fn inventory(
        &self,
        data: &[u8],
    ) -> Result<zencodec::inventory::Inventory, At<zencodec::CodecError>> {
        if let Some(ref stop) = self.pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::Cancelled(e))))?;
        }
        if let Some(max) = self.effective_input_size_limit()
            && data.len() as u64 > max
        {
            use zencodec::errors::CategorizedError;
            let error = zencodec::LimitExceeded::InputSize {
                actual: data.len() as u64,
                max,
            };
            return Err(at!(zencodec::CodecError::from_parts(
                Some("zenwebp"),
                error.category(),
                alloc::boxed::Box::new(error)
            )));
        }
        let mut job = crate::inventory::JobView::default();
        if let Some(ref policy) = self.policy {
            job.strip_icc = !policy.resolve_icc(true);
            job.strip_exif = !policy.resolve_exif(true);
            job.strip_xmp = !policy.resolve_xmp(true);
            job.deny_animation = !policy.resolve_animation(true);
        }
        // `do_decode` checks the job's limits against `from_webp`'s dimensions,
        // and `build_config` hands the frame limit to `read_data` on the general
        // (animated) path. `probe()` applies neither.
        if let Ok(info) = crate::ImageInfo::from_webp(data) {
            if let Err(e) = self.limits.check_dimensions(info.width, info.height) {
                job.decode_fails = Some(alloc::format!("{e}"));
            } else if info.has_animation
                && let Some(max) = self.limits.max_frames
                && u64::from(info.frame_count) > max as u64
            {
                job.decode_fails = Some(alloc::format!(
                    "frame count {} exceeds limit {max}",
                    info.frame_count
                ));
            }
        }
        let stop = self.pulse.clone();
        let mut check = || -> Result<(), At<crate::inventory::WalkError>> {
            if let Some(ref s) = stop {
                use enough::Stop;
                s.check()
                    .map_err(|e| at!(crate::inventory::WalkError::Decode(DecodeError::from(e))))?;
            }
            Ok(())
        };
        crate::inventory::walk(data, &mut check, &job)
            .at()
            .map_err_at(|error| match error {
                crate::inventory::WalkError::Decode(e) => zencodec::CodecError::from_native(e),
                crate::inventory::WalkError::Parts(e) => super::categorized_error(e),
            })
    }

    fn output_info(&self, data: &[u8]) -> Result<OutputInfo, At<zencodec::CodecError>> {
        let native = crate::ImageInfo::from_webp(data)
            .at()
            .map_err(zencodec::CodecError::of)?;
        let mut desc = if native.has_alpha {
            PixelFormat::RGBA8_SRGB
        } else {
            PixelFormat::RGB8_SRGB
        };
        // Apply RGBA→BGRA negotiation if the stored preferred list requests it.
        if !self.preferred.is_empty()
            && self.preferred.contains(&PixelFormat::BGRA8_SRGB)
            && desc == PixelFormat::RGBA8_SRGB
        {
            desc = PixelFormat::BGRA8_SRGB;
        }
        let info = to_image_info(&native, None);
        desc = zencodec::helpers::pixel_format_for_decoded_pixels(
            desc.layout(),
            &info.source_color,
            None,
        )
        .map_err(decode_color_error)
        .at()
        .map_err(zencodec::CodecError::of)?;
        desc = retained_decode_spec(desc, &self.apply_policy_to_info(info))
            .at()
            .map_err(zencodec::CodecError::of)?;
        // Report the post-orientation output geometry + the transform the
        // decoder will apply. `Preserve` applies nothing (output = stored dims);
        // a bake hint outputs the resolved orientation's dims and records it.
        let intrinsic = native
            .exif
            .as_ref()
            .and_then(|e| crate::exif_orientation::parse_orientation(e))
            .and_then(Orientation::from_exif)
            .unwrap_or(Orientation::Identity);
        let resolved = if self.orientation.bakes() {
            resolve_orientation(self.orientation, intrinsic)
        } else {
            Orientation::Identity
        };
        let (ow, oh) = resolved.output_dimensions(native.width, native.height);
        Ok(OutputInfo::full_decode(ow, oh, desc).with_orientation_applied(resolved))
    }

    fn decoder(
        mut self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<WebpDecoder<'a>, At<zencodec::CodecError>> {
        let cfg = self.build_config();
        Ok(WebpDecoder {
            config: cfg,
            pulse: self.pulse.take(),
            input_size_limit: self.effective_input_size_limit(),
            limits: self.limits,
            data,
            preferred: preferred.to_vec(),
            policy: self.policy,
            orientation: self.orientation,
        })
    }

    fn streaming_decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<WebpStreamingDecoder, At<zencodec::CodecError>> {
        use zencodec::decode::Decode;
        let info = self.probe(&data).at()?;
        self.limits.check_image_info(&info).map_err(|error| {
            use zencodec::errors::CategorizedError;
            at!(zencodec::CodecError::from_parts(
                Some("zenwebp"),
                error.category(),
                alloc::boxed::Box::new(error)
            ))
        })?;
        // The strip core handles native lossy pixels. Other modes use the
        // one-shot decoder as a full-image batch, which StreamingDecode permits.
        // This also preserves orientation, policy, format and limit semantics.
        if !self.orientation.bakes()
            && self.policy.is_none()
            && self.pulse.is_none()
            && self.limits.max_memory_bytes.is_none()
            && preferred.is_empty()
            && let Ok(stream) = self
                .clone()
                .native_streaming_decoder(Cow::Borrowed(&data), preferred)
        {
            return Ok(stream);
        }
        let output = self.decoder(data, preferred)?.decode()?;
        Ok(WebpStreamingDecoder::from_output(output))
    }

    fn wrap_sink_error(err: SinkError) -> Self::Error {
        wrap_sink_to_codec(err)
    }

    fn push_decoder(
        self,
        data: Cow<'a, [u8]>,
        sink: &mut dyn zencodec::decode::DecodeRowSink,
        preferred: &[PixelFormat],
    ) -> Result<OutputInfo, Self::Error> {
        push_decoder_impl(self, data, sink, preferred)
    }

    fn animation_frame_decoder(
        self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<WebpAnimationFrameDecoder, At<zencodec::CodecError>> {
        if let Some(stop) = &self.pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
        }
        // Block animation if policy denies it.
        if let Some(ref policy) = self.policy
            && !policy.resolve_animation(true)
        {
            return Err(DecodeError::from(UnsupportedOperation::AnimationDecode).into());
        }

        if let Some(max) = self.effective_input_size_limit()
            && data.len() as u64 > max
        {
            return Err(zencodec::CodecError::of(at!(
                DecodeError::InvalidParameter(alloc::format!(
                    "input size {} exceeds limit {}",
                    data.len(),
                    max
                ))
            )));
        }

        let cfg = self.build_config();

        // Parse container info before moving data into the self-referential struct.
        let native_info = crate::ImageInfo::from_webp(&data).ok();

        if native_info.as_ref().is_some_and(|info| !info.has_animation) {
            use zencodec::decode::Decode;
            self.limits.check_frames(1).map_err(|error| {
                use zencodec::errors::CategorizedError;
                at!(zencodec::CodecError::from_parts(
                    Some("zenwebp"),
                    error.category(),
                    alloc::boxed::Box::new(error)
                ))
            })?;
            let emitted = self.start_frame_index != 0;
            let output = self.decoder(data, preferred).at()?.decode().at()?;
            let (pixels, details) = output.into_parts();
            return Ok(WebpAnimationFrameDecoder {
                inner: WebpAnimationInner::Still(alloc::boxed::Box::new(StillAnimation {
                    pixels: Some(pixels),
                    info: details.info,
                    emitted,
                })),
            });
        }

        // Probe animation metadata with a temporary decoder.
        let probe_anim = AnimationDecoder::new_with_config(&data, &cfg)
            .at()
            .map_err(zencodec::CodecError::of)?;
        let anim_info = probe_anim.info();
        let total_frames = anim_info.frame_count;
        let anim_loop_count = match anim_info.loop_count {
            crate::decoder::LoopCount::Forever => Some(0),
            crate::decoder::LoopCount::Times(n) => Some(n.get() as u32),
        };
        let base_info = if let Some(ref ni) = native_info {
            to_image_info(ni, Some(anim_loop_count))
        } else {
            ImageInfo::new(
                anim_info.canvas_width,
                anim_info.canvas_height,
                ImageFormat::WebP,
            )
            .with_alpha(anim_info.has_alpha)
            .with_bit_depth(8)
            .with_channel_count(if anim_info.has_alpha { 4 } else { 3 })
            .with_sequence(ImageSequence::Animation {
                frame_count: Some(anim_info.frame_count),
                loop_count: anim_loop_count,
                random_access: false,
            })
        };
        let source_desc = zencodec::helpers::pixel_format_for_decoded_pixels(
            if anim_info.has_alpha {
                SampleLayout::RGBA8
            } else {
                SampleLayout::RGB8
            },
            &base_info.source_color,
            None,
        )
        .map_err(decode_color_error)
        .at()
        .map_err(zencodec::CodecError::of)?;
        let base_info = self.apply_policy_to_info(base_info);
        let native_spec = retained_decode_spec(source_desc, &base_info)
            .at()
            .map_err(zencodec::CodecError::of)?;
        let frame_spec =
            negotiated_target_spec(&native_spec, preferred, zenpixels::SampleClaims::NONE)
                .unwrap_or_else(|| native_spec.clone());
        let orientation = resolve_orientation(self.orientation, base_info.orientation);
        let shared_info = Arc::new(report_probe_for_hint(base_info, self.orientation));
        drop(probe_anim);

        // Build the self-referential struct: owned data + borrowing AnimationDecoder.
        // The AnimationDecoder borrows &[u8] from the owned Vec, so we use self_cell
        // to safely express this relationship without unsafe code.
        let owned_data = data.into_owned();
        let alloc_pref = cfg.limits.alloc_pref;
        let decoder = OwnedAnimDecoder::try_new(
            AnimDecoderOwner {
                data: owned_data,
                config: cfg,
            },
            |owner| AnimationDecoder::new_with_config(&owner.data, &owner.config),
        )
        .at()
        .map_err(zencodec::CodecError::of)?;

        let canvas_width = anim_info.canvas_width;
        let canvas_height = anim_info.canvas_height;
        let bpp: usize = frame_spec.layout().bytes_per_pixel();
        let buf_size = shared_info.width as usize * shared_info.height as usize * bpp;
        // Canvas-sized composited-frame buffer → fallible by default (#63).
        let frame_buf = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, true, buf_size)
            .map_err(|_| zencodec::CodecError::of(at!(DecodeError::MemoryLimitExceeded)))?;

        Ok(WebpAnimationFrameDecoder {
            inner: WebpAnimationInner::Native(alloc::boxed::Box::new(
                NativeAnimationFrameDecoder {
                    decoder,
                    pulse: self.pulse.inspect(|pulse| {
                        crate::pulse::declare_total(pulse, u64::from(total_frames));
                    }),
                    failed: false,
                    frame_buf,
                    alloc_pref,
                    stored_width: canvas_width,
                    stored_height: canvas_height,
                    orientation,
                    origin: shared_info.source_color.color_origin(),
                    current_duration_ms: 0,
                    native_spec,
                    frame_spec,
                    next_frame_index: 0,
                    start_frame_index: self.start_frame_index,
                    frames_skipped: false,
                    info: shared_info,
                    total_frames,
                    anim_loop_count,
                    limits: self.limits,
                    accumulated_duration_ms: 0,
                },
            )),
        })
    }

    /// Incremental (sans-I/O) decode: the header is reported as soon as it
    /// probes, and the image decodes through `push_decoder` once the whole
    /// file is offered (VP8 parsing and reconstruction are fused per macroblock and VP8L transforms run on the whole image, so neither can yet resume between inputs).
    fn dyn_incremental_decoder(
        self,
        preferred: &[PixelFormat],
    ) -> Result<
        alloc::boxed::Box<zencodec::decode::DynIncrementalDecoder>,
        zencodec::decode::BoxedError,
    > {
        let mut limits = self.limits;
        limits.max_input_bytes = self.effective_input_size_limit();
        Ok(zencodec::decode::erase_incremental(
            crate::whole_file::LimitedWholeFile::new(
                self.clone(),
                self,
                preferred,
                limits,
                "zenwebp",
            ),
        ))
    }
}

// ── Decoder ─────────────────────────────────────────────────────────────────

/// Single-image WebP decoder.
pub struct WebpDecoder<'a> {
    pub(super) config: DecodeConfig,
    /// The operation pulse (a legacy `with_stop` token arrives wrapped in one).
    pub(super) pulse: Option<how_far::SharedPulse>,
    pub(super) input_size_limit: Option<u64>,
    pub(super) limits: ResourceLimits,
    pub(super) data: Cow<'a, [u8]>,
    pub(super) preferred: Vec<PixelFormat>,
    pub(super) policy: Option<zencodec::decode::DecodePolicy>,
    /// How to handle the image's stored EXIF orientation. Inherited from the
    /// [`WebpDecodeJob`]. Default [`OrientationHint::Preserve`].
    pub(super) orientation: OrientationHint,
}

impl WebpDecoder<'_> {
    fn decode_request<'a>(&'a self, data: &'a [u8]) -> DecodeRequest<'a> {
        let mut req = DecodeRequest::new(&self.config, data);
        let (stop, pulse) = native_controls(self.pulse.as_ref());
        if let Some(stop) = stop {
            req = req.stop(stop);
        }
        if let Some(pulse) = pulse {
            req = req.pulse(pulse);
        }
        req
    }

    fn select_output_format(
        &self,
        has_alpha: bool,
    ) -> (crate::decoder::vp8v2::OutputFormat, PixelFormat) {
        use crate::decoder::vp8v2::OutputFormat;
        let want_bgra = has_alpha && self.preferred.contains(&PixelFormat::BGRA8_SRGB);
        if want_bgra {
            (OutputFormat::Bgra, PixelFormat::BGRA8_SRGB)
        } else if has_alpha {
            (OutputFormat::Rgba, PixelFormat::RGBA8_SRGB)
        } else {
            (OutputFormat::Rgb, PixelFormat::RGB8_SRGB)
        }
    }

    fn finalize_decode_output(
        &self,
        data: &[u8],
        buf: PixelBuf,
        w: u32,
        h: u32,
        has_alpha: bool,
        native_info: Option<&crate::ImageInfo>,
    ) -> Result<DecodeOutput, At<DecodeError>> {
        let info = if let Some(ni) = native_info {
            to_image_info(ni, None)
        } else {
            ImageInfo::new(w, h, ImageFormat::WebP)
                .with_alpha(has_alpha)
                .with_bit_depth(8)
                .with_channel_count(if has_alpha { 4 } else { 3 })
        };
        let descriptor = zencodec::helpers::pixel_format_for_decoded_pixels(
            buf.format().layout(),
            &info.source_color,
            None,
        )
        .map_err(decode_color_error)?;
        let info = apply_decode_policy(self.policy.as_ref(), info);
        let descriptor = retained_decode_spec(descriptor, &info)?;
        let buf = buf
            .relabel_format(descriptor)
            .map_err(decode_buffer_error)?
            .with_origin(info.source_color.color_origin());

        let mut output = DecodeOutput::new(buf, info);
        if let Ok(probe) = crate::detect::probe(data) {
            output = output.with_source_encoding_details(probe);
        }
        Ok(output)
    }

    pub(super) fn do_decode(&self, data: &[u8]) -> Result<DecodeOutput, At<DecodeError>> {
        // Honor cancellation before any work, and never swallow a
        // cancellation from the lossy fast path by retrying the general
        // path — a pre-stopped token must fail the decode.
        if let Some(ref stop) = self.pulse {
            enough::Stop::check(stop).map_err(|e| at!(DecodeError::Cancelled(e)))?;
        }
        check_input_size(data.len(), self.input_size_limit).at()?;

        if let Ok(info) = crate::ImageInfo::from_webp(data) {
            self.limits
                .check_dimensions(info.width, info.height)
                .map_err(|e| at!(DecodeError::InvalidParameter(alloc::format!("{e}"))))?;
        }

        // Try lossy VP8 direct path first (single-pass RGB / RGBA / BGRA, preserves
        // WebPDemuxer last-chunk & simple-VP8 truncation semantics).
        match self.do_decode_lossy(data) {
            Ok(result) => return Ok(result),
            // Preserve the cancellation trace — don't retry the general path.
            Err(e) if matches!(e.error(), DecodeError::Cancelled(_)) => return Err(e),
            Err(_) => {}
        }

        // General path (lossless VP8L, animation, etc) — single-pass RGB / RGBA / BGRA.
        self.do_decode_general(data)
    }

    /// Decode lossy VP8 direct path (single-pass RGB8, RGBA8, or BGRA8 with alpha).
    fn do_decode_lossy(&self, data: &[u8]) -> Result<DecodeOutput, At<DecodeError>> {
        let native_info = crate::ImageInfo::from_webp(data).ok();
        let has_alpha = native_info.as_ref().is_some_and(|i| i.has_alpha);
        let (out_fmt, base_spec) = self.select_output_format(has_alpha);

        let (pixels, w, h) = self
            .decode_request(data)
            .decode_lossy_format(out_fmt)
            .at()?;
        let w = u32::from(w);
        let h = u32::from(h);
        let buf =
            PixelBuf::from_bytes(pixels, w, h, base_spec).map_err(decoded_pixel_count_error)?;

        self.finalize_decode_output(data, buf, w, h, has_alpha, native_info.as_ref())
    }

    /// General decode path (handles lossless VP8L, animation frames, etc.).
    fn do_decode_general(&self, data: &[u8]) -> Result<DecodeOutput, At<DecodeError>> {
        let native_info = crate::ImageInfo::from_webp(data).ok();
        let (buf, w, h) = if let Some(ref ni) = native_info {
            let (out_fmt, base_spec) = self.select_output_format(ni.has_alpha);
            let (pixels, w, h) = self.decode_request(data).decode_format(out_fmt).at()?;
            let buf =
                PixelBuf::from_bytes(pixels, w, h, base_spec).map_err(decoded_pixel_count_error)?;
            (buf, w, h)
        } else {
            let (pixels, w, h, layout) = self.decode_request(data).decode().at()?;
            let buf = match layout {
                PixelLayout::Rgb8 => PixelBuf::from_bytes(pixels, w, h, PixelFormat::RGB8_SRGB)
                    .map_err(decoded_pixel_count_error)?,
                PixelLayout::Rgba8 => PixelBuf::from_bytes(pixels, w, h, PixelFormat::RGBA8_SRGB)
                    .map_err(decoded_pixel_count_error)?,
                _ => {
                    let (rgba_pixels, rw, rh) = self.decode_request(data).decode_rgba().at()?;
                    PixelBuf::from_bytes(rgba_pixels, rw, rh, PixelFormat::RGBA8_SRGB)
                        .map_err(decoded_pixel_count_error)?
                }
            };
            (buf, w, h)
        };

        let has_alpha = buf.format().layout().order().has_alpha_slot();
        self.finalize_decode_output(data, buf, w, h, has_alpha, native_info.as_ref())
    }
}

#[track_caller]
fn decoded_pixel_count_error(error: At<zenpixels::BufferError>) -> At<DecodeError> {
    error
        .at()
        .at_crate(crate::at_crate_info())
        .map_error(|_| DecodeError::InvalidParameter("pixel count mismatch".into()))
}

pub(super) fn retained_decode_spec(
    spec: PixelFormat,
    info: &ImageInfo,
) -> Result<PixelFormat, At<DecodeError>> {
    if let ColorSpace::Icc { profile, alpha, .. } = spec.color()
        && info.source_color.icc_profile.is_none()
    {
        let (primaries, transfer) = zenpixels::icc::IccIdentification::from_icc(profile).map_or(
            (zenpixels::Primaries::Unknown, Transfer::Unknown),
            |identified| (identified.primaries(), identified.transfer()),
        );
        return PixelFormat::new(
            spec.layout(),
            ColorSpace::SRGB
                .with_primaries(primaries)
                .with_transfer(transfer)
                .with_alpha(*alpha),
        )
        .map_err(decode_color_error);
    }
    Ok(spec)
}

pub(super) fn negotiated_target_spec(
    source: &PixelFormat,
    preferred: &[PixelFormat],
    claims: zenpixels::SampleClaims,
) -> Option<PixelFormat> {
    const WEBP_DECODE_TARGETS: &[PixelFormat] = &[
        PixelFormat::RGBA8_SRGB,
        PixelFormat::RGB8_SRGB,
        PixelFormat::BGRA8_SRGB,
    ];
    let target = zencodec::decode::negotiate_decode_target(
        source,
        preferred,
        WEBP_DECODE_TARGETS,
        claims,
        zencodec::decode::DecodeNegotiationPolicy::PreferLosslessThenRequested,
    )?;
    source
        .with_layout_adapting_alpha(target.layout(), AlphaMode::Opaque)
        .ok()
}

/// Apply source-aware preferred format negotiation to decoded output.
pub(super) fn negotiate_format(
    mut pixels: PixelBuf,
    preferred: &[PixelFormat],
) -> Result<PixelBuf, At<DecodeError>> {
    let Some(dst_fmt) =
        negotiated_target_spec(pixels.format(), preferred, pixels.attached_claims())
    else {
        return Ok(pixels);
    };

    // Fast zero-allocation in-place swizzle for RGBA8 -> BGRA8 preserving source color space.
    if pixels.format().layout() == SampleLayout::RGBA8 && dst_fmt.layout() == SampleLayout::BGRA8 {
        pixels
            .swizzle_in_place(zenpixels::ChannelOrder::Bgra)
            .map_err(decode_buffer_error)?;
        return Ok(pixels);
    }

    let policy =
        zenpixels_convert::ConvertPolicy::codec_fit().with_source_claims(pixels.attached_claims());
    Ok(
        zenpixels_convert::PixelPlan::convert(&pixels.as_view(), &dst_fmt, &policy)
            .unwrap_or(pixels),
    )
}

impl WebpDecoder<'_> {
    pub(super) fn decode_with_orientation(
        self,
    ) -> Result<(DecodeOutput, Orientation), At<zencodec::CodecError>> {
        let output = self
            .do_decode(&self.data)
            .at()
            .map_err(zencodec::CodecError::of)?;
        let output = if self.preferred.is_empty() {
            output
        } else {
            let (pixels, details) = output.into_parts();
            let pixels = negotiate_format(pixels, &self.preferred)
                .at()
                .map_err(zencodec::CodecError::of)?;
            DecodeOutput::from_parts(pixels, details)
        };
        // Honor the orientation hint. On the default `Preserve` path this is a
        // no-op (`hint_bakes` is false): pixels stay stored-orientation and the
        // info keeps the intrinsic EXIF tag. On `Correct`/`ExactTransform`/
        // `CorrectAndTransform` the resolved orientation is baked into the
        // pixels and the info reports display dims + `Identity`.
        apply_orientation_to_output(output, self.orientation)
            .at()
            .map_err(zencodec::CodecError::of)
    }
}

impl zencodec::decode::Decode for WebpDecoder<'_> {
    type Error = At<zencodec::CodecError>;

    fn decode(self) -> Result<DecodeOutput, Self::Error> {
        self.decode_with_orientation().map(|(output, _)| output)
    }
}

pub(super) fn push_full_image_to_sink<'a>(
    job: WebpDecodeJob,
    data: Cow<'a, [u8]>,
    sink: &mut dyn zencodec::decode::DecodeRowSink,
    preferred: &[PixelFormat],
) -> Result<OutputInfo, At<zencodec::CodecError>> {
    use zencodec::decode::DecodeJob;

    // DecodeRequest can recover a VP8 still when the strict metadata probe
    // rejects the container. Treat the completed decode as authoritative.
    let (output, orientation) = job.decoder(data, preferred)?.decode_with_orientation()?;
    let view = output.pixels();
    let (width, height, spec) = (view.width(), view.height(), view.format().clone());
    sink.begin(width, height, spec.clone())
        .map_err(wrap_sink_to_codec)?;
    zencodec::helpers::copy_rows_to_sink(sink, zencodec::decode::BatchMeta::final_rows(0), &view)
        .map_err(wrap_sink_to_codec)?;
    sink.finish().map_err(wrap_sink_to_codec)?;
    Ok(OutputInfo::full_decode(width, height, spec).with_orientation_applied(orientation))
}

// ── push_decoder dispatch ─────────────────────────────────────────────────

/// Return `true` iff the input is a lossy VP8 single image eligible for
/// zero-copy streaming decode.
///
/// The check is intentionally quick — just enough to decide between the
/// native streaming path and the full-decode fallback:
///
/// * `VP8 ` chunk after the RIFF/WEBP magic → lossy bitstream, eligible.
/// * `VP8X` chunk → inspect VP8X flags. Animations, VP8L bitstreams, and
///   truly unknown encodings disqualify; plain lossy (optionally with ALPH)
///   qualifies.
/// * Anything else (VP8L as the first chunk, truncated, unknown) is not
///   eligible.
fn is_lossy_streaming_candidate(data: &[u8]) -> bool {
    let Ok(info) = crate::detect::probe(data) else {
        return false;
    };
    !info.has_animation && matches!(info.bitstream, crate::detect::BitstreamType::Lossy { .. })
}

/// Native row-streaming `push_decoder` for lossy VP8.
///
/// Feeds each macroblock-row strip directly to the sink, skipping the
/// full-frame RGB/RGBA allocation of the fallback. For lossless (VP8L), animations, or lossy streams where the
/// internal streaming decoder cannot be constructed, transparently falls
/// back to the full-decode helper so the caller still gets a correct image.
fn push_decoder_impl<'a>(
    job: WebpDecodeJob,
    data: Cow<'a, [u8]>,
    sink: &mut dyn zencodec::decode::DecodeRowSink,
    preferred: &[PixelFormat],
) -> Result<OutputInfo, At<zencodec::CodecError>> {
    // Fast path only applies to lossy single-image VP8. For VP8L, animation,
    // or anything the container scanner can't classify, fall back to the
    // helper-driven full decode — it handles all the same cases `decode()` does.
    if !is_lossy_streaming_candidate(&data) {
        return push_full_image_to_sink(job, data, sink, preferred);
    }

    // Dimension limit enforcement (matches `WebpDecoder::do_decode`).
    if let Ok(info) = crate::ImageInfo::from_webp(&data) {
        job.limits
            .check_dimensions(info.width, info.height)
            .map_err(|e| {
                zencodec::CodecError::of(at!(DecodeError::InvalidParameter(alloc::format!("{e}"))))
            })?;
    }

    use zencodec::decode::{DecodeJob, StreamingDecode};

    // Clone stop out of the job so we can still check cancellation after
    // `streaming_decoder` consumes `job` below.
    let stop = job.pulse.clone();
    let fallback_job = job.clone();

    // Build the streaming decoder. If this rejects the input (e.g.
    // extra_y_rows < 2 — filter disabled — or any other edge case we
    // haven't pre-filtered), retry with the full-decode helper using a
    // cloned job so `self` is not consumed.
    let mut stream = match job.streaming_decoder(Cow::Borrowed(&data), preferred) {
        Ok(s) => s,
        Err(_) => {
            return push_full_image_to_sink(fallback_job, data, sink, preferred);
        }
    };

    let (width, height) = stream.dimensions();
    let descriptor = stream.descriptor().clone();
    // Tell the sink what's coming. After this, any error path must not
    // call `sink.finish()`.
    sink.begin(width, height, descriptor.clone())
        .map_err(wrap_sink_to_codec)?;

    while let Some((y_start, pixel_slice)) = stream.next_batch()? {
        // Cooperative cancellation between strips.
        if let Some(ref s) = stop {
            use enough::Stop;
            s.check()
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
        }

        zencodec::helpers::copy_rows_to_sink(
            sink,
            zencodec::decode::BatchMeta::final_rows(y_start),
            &pixel_slice,
        )
        .map_err(wrap_sink_to_codec)?;
    }

    sink.finish().map_err(wrap_sink_to_codec)?;

    Ok(OutputInfo::full_decode(width, height, descriptor))
}

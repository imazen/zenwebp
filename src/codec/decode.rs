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
    alloc_pref_from_zencodec, apply_decode_policy, check_input_size_limit, native_controls,
    to_image_info, wrap_limit_error, wrap_sink_to_codec,
};
use crate::mux::AnimationDecoder;
use crate::{DecodeConfig, DecodeError, DecodeRequest};

// ── Decoding ────────────────────────────────────────────────────────────────

/// WebP decoder configuration implementing [`zencodec::decode::DecoderConfig`].
///
/// Wraps [`DecodeConfig`] for the trait interface.
#[derive(Clone, Debug)]
pub struct WebpDecoderConfig {
    inner: DecodeConfig,
    limits: ResourceLimits,
    prefer_streaming: bool,
}

impl WebpDecoderConfig {
    /// Create a new decoder config with defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: DecodeConfig::default(),
            limits: ResourceLimits::none(),
            prefer_streaming: true,
        }
    }

    /// Set the chroma upsampling method.
    #[must_use]
    pub fn with_upsampling(mut self, method: crate::decoder::UpsamplingMethod) -> Self {
        self.inner = self.inner.upsampling(method);
        self
    }

    /// Set chroma dithering strength (0=off, 100=max). Default: 0.
    #[must_use]
    pub fn with_dithering_strength(mut self, strength: u8) -> Self {
        self.inner = self.inner.with_dithering_strength(strength);
        self
    }

    /// Set resource limits on the inner decode config and trait job defaults.
    #[must_use]
    pub fn with_limits(mut self, limits: ResourceLimits) -> Self {
        self.limits = limits;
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
        if let Some(max_frames) = limits.max_frames {
            self.inner.limits = self.inner.limits.max_frame_count(u64::from(max_frames));
        }
        if let Some(max_input) = limits.max_input_bytes {
            self.inner.limits = self.inner.limits.max_file_size(max_input);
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
        .with_push_decoder(true)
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

    fn with_prefer_streaming(mut self, prefer: bool) -> Self {
        self.prefer_streaming = prefer;
        self
    }

    fn prefers_streaming(&self) -> Option<bool> {
        Some(self.prefer_streaming)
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
        let limits = self.limits;
        WebpDecodeJob {
            config: self,
            pulse: None,
            limits,
            start_frame_index: 0,
            policy: None,
            preferred: Vec::new(),
            orientation: OrientationHint::Preserve,
            crop_hint: None,
        }
    }
}

/// Clamp an optional source-coordinate crop hint to `[0..src_w, 0..src_h]`.
/// Returns `None` when no hint is set, when the clamped region is empty, or
/// when it covers the entire image (so no crop is needed).
pub(super) fn resolve_crop_rect(
    crop_hint: Option<zenpixels::PixelRect>,
    src_w: u32,
    src_h: u32,
) -> Option<[u32; 4]> {
    let rect = crop_hint?;
    let x = rect.x.min(src_w);
    let y = rect.y.min(src_h);
    let w = rect.width.min(src_w.saturating_sub(x));
    let h = rect.height.min(src_h.saturating_sub(y));
    if w == 0 || h == 0 || (x == 0 && y == 0 && w == src_w && h == src_h) {
        None
    } else {
        Some([x, y, w, h])
    }
}

/// Crop a decoded [`DecodeOutput`] in source coordinates before orientation.
fn crop_decode_output(
    output: DecodeOutput,
    crop_hint: Option<zenpixels::PixelRect>,
    alloc_pref: crate::decoder::alloc_util::AllocPreference,
) -> Result<(DecodeOutput, Option<[u32; 4]>), At<DecodeError>> {
    let (pixels, mut details) = output.into_parts();
    let view = pixels.as_view();
    let (src_w, src_h) = (view.width(), view.height());
    let Some(rect @ [cx, cy, cw, ch]) = resolve_crop_rect(crop_hint, src_w, src_h) else {
        return Ok((DecodeOutput::from_parts(pixels, details), None));
    };
    let spec = view.format().clone();
    let origin = pixels.origin().clone();
    let bpp = spec.layout().bytes_per_pixel();
    let row_bytes = (cw as usize)
        .checked_mul(bpp)
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    let total_bytes = row_bytes
        .checked_mul(ch as usize)
        .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
    let mut dst = crate::decoder::alloc_util::alloc_zeroed(alloc_pref, true, total_bytes)
        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
    let x_off = cx as usize * bpp;
    for r in 0..ch as usize {
        let src_row = view.row(cy + r as u32);
        dst[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(&src_row[x_off..x_off + row_bytes]);
    }
    let cropped = PixelBuf::from_bytes(dst, cw, ch, spec)
        .map_err(decoded_pixel_count_error)?
        .with_origin(origin);
    details.info.width = cw;
    details.info.height = ch;
    Ok((DecodeOutput::from_parts(cropped, details), Some(rect)))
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
    /// Optional source-coordinate crop hint set via [`DecodeJob::with_crop_hint`].
    crop_hint: Option<zenpixels::PixelRect>,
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

    /// Merge job-level [`ResourceLimits`] with any caps set on the inner native
    /// [`DecodeConfig::limits`] (taking the stricter non-`None` value).
    fn effective_limits(&self) -> ResourceLimits {
        fn min_opt<T: Ord>(a: Option<T>, b: Option<T>) -> Option<T> {
            match (a, b) {
                (Some(x), Some(y)) => Some(x.min(y)),
                (x, y) => x.or(y),
            }
        }
        let native = &self.config.inner.limits;
        let mut limits = self.limits;
        limits.max_width = min_opt(limits.max_width, native.max_width);
        limits.max_height = min_opt(limits.max_height, native.max_height);
        limits.max_pixels = min_opt(limits.max_pixels, native.max_total_pixels);
        limits.max_memory_bytes = min_opt(limits.max_memory_bytes, native.max_memory);
        limits.max_input_bytes = min_opt(limits.max_input_bytes, native.max_file_size);
        limits.max_frames = min_opt(
            limits.max_frames,
            native.max_frame_count.and_then(|n| u32::try_from(n).ok()),
        );
        limits
    }
    /// Try to extract a static lossy VP8 bitstream (+ optional unfiltered alpha
    /// plane) for native strip/direct-to-sink decoding.
    ///
    /// Returns `Ok(None)` when the file is not eligible for native VP8 strip
    /// decoding (VP8L, animation, `UpsamplingMethod::Simple`, or non-identity
    /// baked orientation). Returns `Err` for hard errors (input size limit,
    /// malformed container, memory limit).
    #[allow(clippy::type_complexity)]
    fn prepare_vp8_stream<'a>(
        &self,
        data: &'a [u8],
        cfg: &DecodeConfig,
        preferred: &[PixelFormat],
    ) -> Result<
        Option<(
            &'a [u8],
            Option<Vec<u8>>,
            crate::decoder::vp8v2::OutputFormat,
            PixelFormat,
            ImageInfo,
        )>,
        At<zencodec::CodecError>,
    > {
        check_input_size_limit(data.len(), self.effective_input_size_limit())?;

        // The strip pipeline only implements fancy upsampling.
        if cfg.upsampling == crate::decoder::UpsamplingMethod::Simple {
            return Ok(None);
        }

        let Ok(hdr) = crate::container::parse_riff_header(data) else {
            return Ok(None);
        };

        let (vp8_data, alpha_data_opt): (&'a [u8], Option<&'a [u8]>) = match &hdr.first_fourcc {
            b"VP8 " => (hdr.first_payload_clamped(data), None),
            b"VP8X" => {
                let Ok(demuxer) = crate::mux::WebPDemuxer::new(data) else {
                    return Ok(None);
                };
                if demuxer.is_animated() {
                    return Ok(None);
                }
                let Some(frame) = demuxer.frame(1) else {
                    return Ok(None);
                };
                if !frame.is_lossy {
                    return Ok(None);
                }
                (frame.bitstream, frame.alpha_data)
            }
            _ => return Ok(None),
        };

        let Ok(native_info) = crate::ImageInfo::from_webp(data) else {
            return Ok(None);
        };
        if native_info.has_animation || !native_info.is_lossy {
            return Ok(None);
        }
        if native_info.has_alpha != alpha_data_opt.is_some() {
            return Ok(None);
        }

        // Enforce dimension/pixel limits and cooperative cancellation before
        // allocating or decoding any ALPH plane.
        self.effective_limits()
            .check_dimensions(native_info.width, native_info.height)
            .map_err(wrap_limit_error)?;
        if let Some(ref p) = self.pulse {
            enough::Stop::check(p)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::Cancelled(e))))?;
        }

        // Check if orientation needs a non-identity pixel transform.
        let raw_info = to_image_info(&native_info, None);
        let resolved_orient = if self.orientation.bakes() {
            resolve_orientation(self.orientation, raw_info.orientation)
        } else {
            Orientation::Identity
        };
        if resolved_orient != Orientation::Identity {
            return Ok(None);
        }

        let has_alpha = alpha_data_opt.is_some();
        let (out_fmt, descriptor, mut info) =
            resolve_decode_target(has_alpha, raw_info, self.policy.as_ref(), preferred)
                .map_err(zencodec::CodecError::of)?;
        info = report_probe_for_hint(info, self.orientation);
        if let Ok(probe) = crate::detect::probe(data) {
            info = info.with_source_encoding_details(probe);
        }

        // Decode and unfilter the alpha plane in-place (single w*h allocation).
        let alpha_plane = if let Some(alpha_data) = alpha_data_opt {
            let w = u16::try_from(native_info.width)
                .map_err(|_| zencodec::CodecError::of(at!(DecodeError::ImageTooLarge)))?;
            let h = u16::try_from(native_info.height)
                .map_err(|_| zencodec::CodecError::of(at!(DecodeError::ImageTooLarge)))?;
            let mut alpha_chunk =
                crate::decoder::extended::read_alpha_chunk(alpha_data, w, h, &cfg.limits)
                    .map_err(zencodec::CodecError::of)?;
            crate::decoder::extended::unfilter_alpha_chunk_inplace(
                &mut alpha_chunk,
                usize::from(w),
                usize::from(h),
            );
            Some(alpha_chunk.data)
        } else {
            None
        };

        Ok(Some((vp8_data, alpha_plane, out_fmt, descriptor, info)))
    }
}

impl<'a> zencodec::decode::DecodeJob<'a> for WebpDecodeJob {
    type Error = At<zencodec::CodecError>;
    type Dec = WebpDecoder<'a>;
    type StreamDec = WebpStreamingDecoder;
    type AnimationFrameDec = WebpAnimationFrameDecoder;

    /// Cancellation and progress. Still decodes (one-shot, scanline-batch and
    /// push) declare the image height and report decoded rows. Animation
    /// decoders declare the frame count and report one unit per decoded frame.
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

    fn with_crop_hint(mut self, crop: zenpixels::PixelRect) -> Self {
        self.crop_hint = Some(crop);
        self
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
        if let Some(ref stop) = self.pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::Cancelled(e))))?;
        }
        let limits = self.effective_limits();
        check_input_size_limit(data.len(), limits.max_input_bytes)?;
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
        // Return header metadata even when dimensions/pixels/frames/future
        // pixel-buffer memory exceed decode caps so callers can inspect the
        // image and call `limits.check_image_info(&info)` (or crop/downscale).
        // Pre-cancellation and `max_input_bytes` are enforced above because
        // they bound the probe operation itself.
        //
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
        // `do_decode` and `probe` both enforce dimensions/pixels/input limits.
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
        let raw_info = to_image_info(&native, None);
        let (_, desc, _) = resolve_decode_target(
            native.has_alpha,
            raw_info,
            self.policy.as_ref(),
            &self.preferred,
        )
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
        let crop = resolve_crop_rect(self.crop_hint, native.width, native.height);
        let (base_w, base_h) =
            crop.map_or((native.width, native.height), |[_, _, cw, ch]| (cw, ch));
        let (ow, oh) = resolved.output_dimensions(base_w, base_h);
        let mut out = OutputInfo::full_decode(ow, oh, desc).with_orientation_applied(resolved);
        if let Some(rect) = crop {
            out = out.with_crop_applied(rect);
        }
        Ok(out)
    }

    fn decoder(
        mut self,
        data: Cow<'a, [u8]>,
        preferred: &[PixelFormat],
    ) -> Result<WebpDecoder<'a>, At<zencodec::CodecError>> {
        let cfg = self.build_config();
        let limits = self.effective_limits();
        let input_size_limit = limits.max_input_bytes;
        Ok(WebpDecoder {
            config: cfg,
            pulse: self.pulse.take(),
            input_size_limit,
            limits,
            data,
            preferred: preferred.to_vec(),
            policy: self.policy,
            orientation: self.orientation,
            crop_hint: self.crop_hint,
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
        // Native macroblock-row strip decoding for static lossy VP8 images
        // (supports preferred RGB8/RGBA8/BGRA8, decode policy, pulse cancellation
        // & row progress, memory limits, upright OrientationHint::Correct, and
        // early-stop vertical crop_hint). Skipped when caller explicitly sets
        // `prefer_streaming(false)`.
        if self.config.prefer_streaming {
            let cfg = self.build_config();
            if let Some((vp8_data, alpha_plane, out_fmt, descriptor, stream_info)) =
                self.prepare_vp8_stream(&data, &cfg, preferred)?
            {
                let crop_rect =
                    resolve_crop_rect(self.crop_hint, stream_info.width, stream_info.height);
                match WebpStreamingDecoder::new(
                    vp8_data,
                    alpha_plane,
                    out_fmt,
                    descriptor,
                    stream_info,
                    cfg.dithering_strength,
                    &cfg.limits,
                    self.pulse.clone(),
                    crop_rect,
                ) {
                    Ok(stream) => return Ok(stream),
                    Err(err)
                        if matches!(
                            err.error(),
                            DecodeError::Cancelled(_) | DecodeError::MemoryLimitExceeded
                        ) =>
                    {
                        return Err(zencodec::CodecError::of(err));
                    }
                    Err(_) => {
                        // Structural fallback (e.g. filter-off extra_y_rows < 2).
                    }
                }
            }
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

        check_input_size_limit(data.len(), self.effective_input_size_limit())?;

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
        let limits = self.effective_limits();
        if let Some(ref ni) = native_info {
            limits
                .check_dimensions(ni.width, ni.height)
                .map_err(wrap_limit_error)?;
        }
        let probe_anim = AnimationDecoder::new_with_config(&data, &cfg)
            .at()
            .map_err(|e| {
                if let DecodeError::InvalidParameter(msg) = e.error()
                    && let Some(rest) = msg.strip_prefix("frame count ")
                    && let Some((a, m)) = rest.split_once(" exceeds limit ")
                    && let (Ok(actual), Ok(max)) = (a.parse::<u32>(), m.parse::<u32>())
                {
                    return wrap_limit_error(zencodec::LimitExceeded::Frames { actual, max });
                }
                zencodec::CodecError::of(e)
            })?;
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
        // Defer `frame_buf` allocation when `render_next_frame` can borrow the
        // composited canvas directly (`native_layout == frame_layout` and
        // identity orientation); `render_next_frame_owned` allocates lazily.
        let borrow_direct =
            native_spec.layout() == frame_spec.layout() && orientation.is_identity();
        let frame_buf = if borrow_direct {
            Vec::new()
        } else {
            let bpp: usize = frame_spec.layout().bytes_per_pixel();
            let buf_size = shared_info.width as usize * shared_info.height as usize * bpp;
            // Canvas-sized composited-frame buffer → fallible by default (#63).
            crate::decoder::alloc_util::alloc_zeroed(alloc_pref, true, buf_size)
                .map_err(|_| zencodec::CodecError::of(at!(DecodeError::MemoryLimitExceeded)))?
        };

        let limits = self.effective_limits();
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
                    limits,
                    accumulated_duration_ms: 0,
                    accumulated_pixels: 0,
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

type CroppedDecode = (DecodeOutput, Option<[u32; 4]>);

pub(super) struct OrientedDecode {
    pub(super) output: DecodeOutput,
    pub(super) orientation: Orientation,
    pub(super) crop_applied: Option<[u32; 4]>,
}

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
    /// Optional source-coordinate crop hint inherited from [`WebpDecodeJob`].
    pub(super) crop_hint: Option<zenpixels::PixelRect>,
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

    pub(super) fn do_decode(
        &self,
        data: &[u8],
    ) -> Result<(DecodeOutput, Option<[u32; 4]>), At<zencodec::CodecError>> {
        // Honor cancellation before any work, and never swallow a
        // cancellation from the lossy fast path by retrying the general
        // path — a pre-stopped token must fail the decode.
        if let Some(ref stop) = self.pulse {
            enough::Stop::check(stop)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::Cancelled(e))))?;
        }
        check_input_size_limit(data.len(), self.input_size_limit)?;

        if let Ok(info) = crate::ImageInfo::from_webp(data) {
            self.limits
                .check_dimensions(info.width, info.height)
                .map_err(wrap_limit_error)?;
            let min_out = u64::from(info.width)
                .saturating_mul(u64::from(info.height))
                .saturating_mul(if info.has_alpha { 4 } else { 3 });
            self.limits
                .check_memory(min_out)
                .map_err(wrap_limit_error)?;
        }

        // Try early-stop cropped VP8 strip decode when a partial source crop
        // is requested (skips all VP8 macroblock rows below `cy + ch` and
        // avoids allocating a full-frame output buffer).
        if self.crop_hint.is_some()
            && let Some(cropped) = self
                .try_decode_vp8_cropped(data)
                .map_err(zencodec::CodecError::of)?
        {
            return Ok(cropped);
        }

        // Try lossy VP8 direct path first (single-pass RGB / RGBA / BGRA, preserves
        // unified first-chunk & simple-VP8 truncation semantics).
        match self.do_decode_lossy(data) {
            Ok(result) => return Ok((result, None)),
            // Preserve the cancellation trace — don't retry the general path.
            Err(e) if matches!(e.error(), DecodeError::Cancelled(_)) => {
                return Err(zencodec::CodecError::of(e));
            }
            Err(_) => {}
        }

        // General path (lossless VP8L, animation, etc) — single-pass RGB / RGBA / BGRA.
        self.do_decode_general(data)
            .map(|out| (out, None))
            .map_err(zencodec::CodecError::of)
    }

    /// Fast early-stop VP8 strip decode for partial `crop_hint` requests:
    /// decodes only macroblock rows up to `cy + ch` and writes `[cx..cx+cw]`
    /// directly into the `cw × ch` output buffer without allocating full-frame
    /// output pixels.
    fn try_decode_vp8_cropped(
        &self,
        data: &[u8],
    ) -> Result<Option<CroppedDecode>, At<DecodeError>> {
        if self.config.upsampling == crate::decoder::UpsamplingMethod::Simple {
            return Ok(None);
        }
        let Ok(hdr) = crate::container::parse_riff_header(data) else {
            return Ok(None);
        };
        let (vp8_data, alpha_data_opt): (&[u8], Option<&[u8]>) = match &hdr.first_fourcc {
            b"VP8 " => (hdr.first_payload_clamped(data), None),
            b"VP8X" => {
                let Ok(demuxer) = crate::mux::WebPDemuxer::new(data) else {
                    return Ok(None);
                };
                if demuxer.is_animated() {
                    return Ok(None);
                }
                let Some(frame) = demuxer.frame(1) else {
                    return Ok(None);
                };
                if !frame.is_lossy {
                    return Ok(None);
                }
                (frame.bitstream, frame.alpha_data)
            }
            _ => return Ok(None),
        };
        let Ok(ni) = crate::ImageInfo::from_webp(data) else {
            return Ok(None);
        };
        if ni.has_animation || !ni.is_lossy || ni.has_alpha != alpha_data_opt.is_some() {
            return Ok(None);
        }
        let Some(rect @ [cx, cy, cw, ch]) = resolve_crop_rect(self.crop_hint, ni.width, ni.height)
        else {
            return Ok(None);
        };

        let raw_info = to_image_info(&ni, None);
        let (out_fmt, target_spec, mut info) = resolve_decode_target(
            ni.has_alpha,
            raw_info,
            self.policy.as_ref(),
            &self.preferred,
        )?;

        let mut ctx = crate::decoder::vp8v2::DecoderContext::new()
            .with_dithering_strength(self.config.dithering_strength);
        ctx.set_alloc_pref(self.config.limits.alloc_pref);
        if ctx.read_frame_header(vp8_data).is_err() {
            return Ok(None);
        }
        let width = u32::from(ctx.width());
        let height = u32::from(ctx.height());
        if width != ni.width || height != ni.height {
            return Ok(None);
        }
        let mbheight = usize::from(ctx.mbheight());
        let extra_y_rows = ctx.extra_y_rows();
        if extra_y_rows < 2 {
            return Ok(None);
        }

        let bpp = out_fmt.bpp();
        let full_row_bytes = width as usize * bpp;
        let max_strip_rows = if mbheight == 1 { 16 } else { extra_y_rows + 16 };
        let strip_buf_size = full_row_bytes
            .checked_mul(max_strip_rows)
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let out_row_bytes = cw as usize * bpp;
        let out_total = out_row_bytes
            .checked_mul(ch as usize)
            .ok_or_else(|| at!(DecodeError::ImageTooLarge))?;
        let row_cache_bytes = (width as usize).div_ceil(16) * 16 * (extra_y_rows + 16) * 3 / 2;
        let alpha_plane = if let Some(alpha_data) = alpha_data_opt {
            let w = u16::try_from(width).map_err(|_| at!(DecodeError::ImageTooLarge))?;
            let h = u16::try_from(height).map_err(|_| at!(DecodeError::ImageTooLarge))?;
            let mut alpha_chunk =
                crate::decoder::extended::read_alpha_chunk(alpha_data, w, h, &self.config.limits)?;
            crate::decoder::extended::unfilter_alpha_chunk_inplace(
                &mut alpha_chunk,
                usize::from(w),
                usize::from(h),
            );
            Some(alpha_chunk.data)
        } else {
            None
        };
        let alpha_bytes = alpha_plane.as_ref().map_or(0, Vec::len);
        self.config
            .limits
            .check_memory(
                out_total
                    .saturating_add(strip_buf_size)
                    .saturating_add(alpha_bytes)
                    .saturating_add(row_cache_bytes),
            )
            .at()?;

        ctx.init_streaming_uv_buffers();
        let mut strip_buf = crate::decoder::alloc_util::alloc_zeroed(
            self.config.limits.alloc_pref,
            true,
            strip_buf_size,
        )
        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;
        let mut out_pixels = crate::decoder::alloc_util::alloc_zeroed(
            self.config.limits.alloc_pref,
            true,
            out_total,
        )
        .map_err(|_| at!(DecodeError::MemoryLimitExceeded))?;

        if let Some(ref p) = self.pulse
            && how_far::Report::may_report(p)
        {
            crate::pulse::declare_total(p, u64::from(ch));
        }

        let crop_y0 = cy as usize;
        let crop_y1 = (cy + ch) as usize;
        let x_off = cx as usize * bpp;
        let fw = width as usize;
        let alpha_offset = out_fmt.alpha_offset();

        for mby in 0..mbheight {
            if let Some(ref p) = self.pulse {
                enough::Stop::check(p).map_err(|e| at!(DecodeError::Cancelled(e)))?;
            }
            let (y_start, num_rows) = ctx
                .decode_strip_mb_row(mby, &mut strip_buf, full_row_bytes, out_fmt)
                .map_err(|e| at!(DecodeError::from(e)))?;
            if num_rows == 0 {
                break;
            }
            let y_lo = y_start.max(crop_y0);
            let y_hi = (y_start + num_rows).min(crop_y1);
            if y_hi > y_lo {
                let src_base = y_lo - y_start;
                let count = y_hi - y_lo;
                for r in 0..count {
                    let img_y = y_lo + r;
                    let src_row = &mut strip_buf
                        [(src_base + r) * full_row_bytes..(src_base + r + 1) * full_row_bytes];
                    if let (Some(alpha), Some(a_off)) = (alpha_plane.as_deref(), alpha_offset) {
                        let a_row = &alpha[img_y * fw..img_y * fw + fw];
                        for (px, &a) in src_row.as_chunks_mut::<4>().0.iter_mut().zip(a_row.iter())
                        {
                            px[a_off] = a;
                        }
                    }
                    let dst_row_idx = img_y - crop_y0;
                    out_pixels[dst_row_idx * out_row_bytes..(dst_row_idx + 1) * out_row_bytes]
                        .copy_from_slice(&src_row[x_off..x_off + out_row_bytes]);
                }
                if let Some(ref p) = self.pulse
                    && how_far::Report::may_report(p)
                {
                    how_far::Report::advance(p, count as u64);
                }
            }
            if y_start + num_rows >= crop_y1 {
                break;
            }
        }

        info.width = cw;
        info.height = ch;
        let buf = PixelBuf::from_bytes(out_pixels, cw, ch, target_spec)
            .map_err(decoded_pixel_count_error)?
            .with_origin(info.source_color.color_origin());
        let mut output = DecodeOutput::new(buf, info);
        if let Ok(probe) = crate::detect::probe(data) {
            output = output.with_source_encoding_details(probe);
        }
        Ok(Some((output, Some(rect))))
    }

    /// Decode lossy VP8 direct path (single-pass RGB8, RGBA8, or BGRA8 — including
    /// opaque images requesting BGRA8/RGBA8 directly without a second full-frame alloc).
    fn do_decode_lossy(&self, data: &[u8]) -> Result<DecodeOutput, At<DecodeError>> {
        let native_info = crate::ImageInfo::from_webp(data).ok();
        if let Some(ref ni) = native_info {
            let raw_info = to_image_info(ni, None);
            let (out_fmt, target_spec, info) = resolve_decode_target(
                ni.has_alpha,
                raw_info,
                self.policy.as_ref(),
                &self.preferred,
            )?;
            let (pixels, w, h) = self
                .decode_request(data)
                .decode_lossy_format(out_fmt)
                .at()?;
            let w = u32::from(w);
            let h = u32::from(h);
            let buf = PixelBuf::from_bytes(pixels, w, h, target_spec)
                .map_err(decoded_pixel_count_error)?
                .with_origin(info.source_color.color_origin());
            let mut output = DecodeOutput::new(buf, info);
            if let Ok(probe) = crate::detect::probe(data) {
                output = output.with_source_encoding_details(probe);
            }
            return Ok(output);
        }

        let (pixels, w, h) = self
            .decode_request(data)
            .decode_lossy_format(crate::decoder::vp8v2::OutputFormat::Rgb)
            .at()?;
        let w = u32::from(w);
        let h = u32::from(h);
        let buf = PixelBuf::from_bytes(pixels, w, h, PixelFormat::RGB8_SRGB)
            .map_err(decoded_pixel_count_error)?;
        self.finalize_decode_output(data, buf, w, h, false, None)
    }

    /// General decode path (handles lossless VP8L, animation frames, etc.).
    fn do_decode_general(&self, data: &[u8]) -> Result<DecodeOutput, At<DecodeError>> {
        let native_info = crate::ImageInfo::from_webp(data).ok();
        if let Some(ref ni) = native_info {
            let raw_info = to_image_info(ni, None);
            let (out_fmt, target_spec, info) = resolve_decode_target(
                ni.has_alpha,
                raw_info,
                self.policy.as_ref(),
                &self.preferred,
            )?;
            let (mut pixels, w, h) = self.decode_request(data).decode_format(out_fmt).at()?;
            if !ni.has_alpha && out_fmt.bpp() == 4 {
                // Opaque image decoded directly into 4-channel RGBA8/BGRA8 (AlphaMode::Opaque):
                // guarantee alpha bytes are 255 even on crafted VP8L with alpha_is_used=0.
                let _ = crate::packed_pixels::fill_alpha_bgra(&mut pixels);
            }
            let buf = PixelBuf::from_bytes(pixels, w, h, target_spec)
                .map_err(decoded_pixel_count_error)?
                .with_origin(info.source_color.color_origin());
            let mut output = DecodeOutput::new(buf, info);
            if let Ok(probe) = crate::detect::probe(data) {
                output = output.with_source_encoding_details(probe);
            }
            return Ok(output);
        }

        let buf = self.decode_request(data).decode().at()?;
        let (w, h) = (buf.width(), buf.height());
        let has_alpha = buf.format().layout().order().has_alpha_slot();
        self.finalize_decode_output(data, buf, w, h, has_alpha, None)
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

/// Resolve the direct decode output format, final [`PixelFormat`], and
/// policy-filtered [`ImageInfo`] consistently across `output_info`, `decode`,
/// `streaming_decoder`, and `push_decoder`.
pub(super) fn resolve_decode_target(
    has_alpha: bool,
    raw_info: ImageInfo,
    policy: Option<&zencodec::decode::DecodePolicy>,
    preferred: &[PixelFormat],
) -> Result<(crate::decoder::vp8v2::OutputFormat, PixelFormat, ImageInfo), At<DecodeError>> {
    use crate::decoder::vp8v2::OutputFormat;

    let native_layout = if has_alpha {
        SampleLayout::RGBA8
    } else {
        SampleLayout::RGB8
    };
    let source_spec = zencodec::helpers::pixel_format_for_decoded_pixels(
        native_layout,
        &raw_info.source_color,
        None,
    )
    .map_err(decode_color_error)?;
    let info = apply_decode_policy(policy, raw_info);
    let native_spec = retained_decode_spec(source_spec, &info)?;
    let target_spec = if preferred.is_empty() {
        native_spec
    } else {
        negotiated_target_spec(&native_spec, preferred, zenpixels::SampleClaims::NONE)
            .unwrap_or(native_spec)
    };
    let out_fmt = match target_spec.layout() {
        SampleLayout::BGRA8 => OutputFormat::Bgra,
        SampleLayout::RGBA8 => OutputFormat::Rgba,
        SampleLayout::RGB8 => OutputFormat::Rgb,
        _ => unreachable!("WEBP_DECODE_TARGETS only contains RGB8, RGBA8, BGRA8"),
    };
    Ok((out_fmt, target_spec, info))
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

    if pixels.format() == &dst_fmt {
        return Ok(pixels);
    }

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
    ) -> Result<OrientedDecode, At<zencodec::CodecError>> {
        let (output, already_cropped) = self.do_decode(&self.data)?;
        let (output, crop_applied) = if already_cropped.is_some() {
            (output, already_cropped)
        } else {
            crop_decode_output(output, self.crop_hint, self.config.limits.alloc_pref)
                .at()
                .map_err(zencodec::CodecError::of)?
        };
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
        let (output, orientation) = apply_orientation_to_output(output, self.orientation)
            .at()
            .map_err(zencodec::CodecError::of)?;
        Ok(OrientedDecode {
            output,
            orientation,
            crop_applied,
        })
    }
}

impl zencodec::decode::Decode for WebpDecoder<'_> {
    type Error = At<zencodec::CodecError>;

    fn decode(self) -> Result<DecodeOutput, Self::Error> {
        self.decode_with_orientation().map(|d| d.output)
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
    let OrientedDecode {
        output,
        orientation,
        crop_applied,
    } = job.decoder(data, preferred)?.decode_with_orientation()?;
    let view = output.pixels();
    let (width, height, spec) = (view.width(), view.height(), view.format().clone());
    sink.begin(width, height, spec.clone())
        .map_err(wrap_sink_to_codec)?;
    zencodec::helpers::copy_rows_to_sink(sink, zencodec::decode::BatchMeta::final_rows(0), &view)
        .map_err(wrap_sink_to_codec)?;
    sink.finish().map_err(wrap_sink_to_codec)?;
    let mut out =
        OutputInfo::full_decode(width, height, spec).with_orientation_applied(orientation);
    if let Some(rect) = crop_applied {
        out = out.with_crop_applied(rect);
    }
    Ok(out)
}

// ── push_decoder direct-to-sink paths (VP8 & VP8L) ────────────────────────

enum DirectPushOutcome {
    Done(OutputInfo),
    Fallback,
}

fn row_metadata_for_info(info: &ImageInfo) -> zencodec::decode::RowMetadata {
    let origin = info.source_color.color_origin();
    let mut meta = zencodec::decode::RowMetadata::default();
    if origin != zenpixels::ColorOrigin::assumed() {
        meta.origin = Some(origin);
    }
    meta
}

/// Direct-to-sink VP8 push decode: converts each macroblock row straight from
/// the L1/L2-hot VP8 row cache into the sink's strided `PixelViewMut` bands
/// with zero `strip_buf` allocation and zero pixel memcpy (#123).
fn push_vp8_direct_to_sink(
    job: &WebpDecodeJob,
    data: &[u8],
    sink: &mut dyn zencodec::decode::DecodeRowSink,
    preferred: &[PixelFormat],
) -> Result<DirectPushOutcome, At<zencodec::CodecError>> {
    let cfg = job.build_config();
    let Some((vp8_data, alpha_plane, out_fmt, descriptor, info)) =
        job.prepare_vp8_stream(data, &cfg, preferred)?
    else {
        return Ok(DirectPushOutcome::Fallback);
    };

    let mut ctx = crate::decoder::vp8v2::DecoderContext::new()
        .with_dithering_strength(cfg.dithering_strength);
    ctx.set_alloc_pref(cfg.limits.alloc_pref);
    if ctx.read_frame_header(vp8_data).is_err() {
        return Ok(DirectPushOutcome::Fallback);
    }

    let width = u32::from(ctx.width());
    let height = u32::from(ctx.height());
    if width != info.width || height != info.height {
        return Ok(DirectPushOutcome::Fallback);
    }
    let mbheight = usize::from(ctx.mbheight());
    let extra_y_rows = ctx.extra_y_rows();

    if extra_y_rows < 2 {
        return Ok(DirectPushOutcome::Fallback);
    }

    let crop = resolve_crop_rect(job.crop_hint, width, height);

    if let Some(rect @ [cx, cy, cw, ch]) = crop {
        let bpp = out_fmt.bpp();
        let full_row_bytes = width as usize * bpp;
        let max_strip_rows = if mbheight == 1 { 16 } else { extra_y_rows + 16 };
        let strip_buf_size = full_row_bytes
            .checked_mul(max_strip_rows)
            .ok_or_else(|| zencodec::CodecError::of(at!(DecodeError::ImageTooLarge)))?;
        let alpha_bytes = alpha_plane.as_ref().map_or(0, Vec::len);
        let row_cache_bytes = (width as usize).div_ceil(16) * 16 * (extra_y_rows + 16) * 3 / 2;
        cfg.limits
            .check_memory(
                strip_buf_size
                    .saturating_add(alpha_bytes)
                    .saturating_add(row_cache_bytes),
            )
            .map_err(zencodec::CodecError::of)?;

        ctx.init_streaming_uv_buffers();
        let mut strip_buf =
            crate::decoder::alloc_util::alloc_zeroed(cfg.limits.alloc_pref, true, strip_buf_size)
                .map_err(|_| zencodec::CodecError::of(at!(DecodeError::MemoryLimitExceeded)))?;

        if let Some(ref p) = job.pulse
            && how_far::Report::may_report(p)
        {
            crate::pulse::declare_total(p, u64::from(ch));
        }

        sink.begin(cw, ch, descriptor.clone())
            .map_err(wrap_sink_to_codec)?;

        let max_rows = sink.max_buffer_rows().get() as usize;
        let row_meta = row_metadata_for_info(&info);
        let fw = width as usize;
        let alpha_offset = out_fmt.alpha_offset();
        let crop_y0 = cy as usize;
        let crop_y1 = (cy + ch) as usize;
        let x_off = cx as usize * bpp;
        let out_row_bytes = cw as usize * bpp;

        for mby in 0..mbheight {
            if let Some(ref p) = job.pulse {
                enough::Stop::check(p)
                    .map_err(|e| zencodec::CodecError::of(at!(DecodeError::Cancelled(e))))?;
            }
            let (y_start, num_rows) = ctx
                .decode_strip_mb_row(mby, &mut strip_buf, full_row_bytes, out_fmt)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;
            if num_rows == 0 {
                break;
            }
            let y_lo = y_start.max(crop_y0);
            let y_hi = (y_start + num_rows).min(crop_y1);
            if y_hi > y_lo {
                let src_base = y_lo - y_start;
                let count = y_hi - y_lo;
                if let (Some(alpha), Some(a_off)) = (alpha_plane.as_deref(), alpha_offset) {
                    for r in 0..count {
                        let img_y = y_lo + r;
                        let a_row = &alpha[img_y * fw..img_y * fw + fw];
                        let row_slice = &mut strip_buf
                            [(src_base + r) * full_row_bytes..(src_base + r + 1) * full_row_bytes];
                        for (px, &a) in row_slice
                            .as_chunks_mut::<4>()
                            .0
                            .iter_mut()
                            .zip(a_row.iter())
                        {
                            px[a_off] = a;
                        }
                    }
                }
                let mut offset = 0usize;
                while offset < count {
                    let chunk_rows = max_rows.min(count - offset);
                    let mut dst = sink
                        .provide_buffer_with_metadata(
                            zencodec::decode::BatchMeta::final_rows(
                                (y_lo - crop_y0 + offset) as u32,
                            ),
                            zencodec::decode::StripDimensions::new(cw, chunk_rows as u32),
                            &descriptor,
                            &row_meta,
                        )
                        .map_err(wrap_sink_to_codec)?;
                    if dst.width() != cw
                        || dst.height() != chunk_rows as u32
                        || dst.format() != &descriptor
                    {
                        return Err(wrap_sink_to_codec(
                            "sink returned a buffer with a different geometry or descriptor".into(),
                        ));
                    }
                    for mut band in dst.bands_mut() {
                        let band_rel_y = band.start_y() as usize;
                        let band_h = band.height() as usize;
                        let band_stride = band.stride_bytes();
                        let band_bytes = band.as_bytes_mut();
                        for r in 0..band_h {
                            let src_row_idx = src_base + offset + band_rel_y + r;
                            let src_start = src_row_idx * full_row_bytes + x_off;
                            band_bytes[r * band_stride..r * band_stride + out_row_bytes]
                                .copy_from_slice(&strip_buf[src_start..src_start + out_row_bytes]);
                        }
                    }
                    offset += chunk_rows;
                }
                if let Some(ref p) = job.pulse
                    && how_far::Report::may_report(p)
                {
                    how_far::Report::advance(p, count as u64);
                }
            }
            if y_start + num_rows >= crop_y1 {
                break;
            }
        }

        sink.finish().map_err(wrap_sink_to_codec)?;
        return Ok(DirectPushOutcome::Done(
            OutputInfo::full_decode(cw, ch, descriptor)
                .with_orientation_applied(Orientation::Identity)
                .with_crop_applied(rect),
        ));
    }

    let alpha_bytes = alpha_plane.as_ref().map_or(0, Vec::len);
    let row_cache_bytes = (width as usize).div_ceil(16) * 16 * (extra_y_rows + 16) * 3 / 2;
    cfg.limits
        .check_memory(alpha_bytes.saturating_add(row_cache_bytes))
        .map_err(zencodec::CodecError::of)?;

    ctx.init_streaming_uv_buffers();

    if let Some(ref p) = job.pulse
        && how_far::Report::may_report(p)
    {
        crate::pulse::declare_total(p, u64::from(height));
    }

    sink.begin(width, height, descriptor.clone())
        .map_err(wrap_sink_to_codec)?;

    let max_rows = sink.max_buffer_rows().get() as usize;
    let row_meta = row_metadata_for_info(&info);
    let fw = width as usize;
    let alpha_offset = out_fmt.alpha_offset();

    for mby in 0..mbheight {
        if let Some(ref p) = job.pulse {
            enough::Stop::check(p)
                .map_err(|e| zencodec::CodecError::of(at!(DecodeError::Cancelled(e))))?;
        }

        let mut emitted_rows = 0usize;
        let sink_res = ctx
            .decode_strip_mb_row_direct(mby, out_fmt, |y_start, num_rows, convert_substrip| {
                emitted_rows = num_rows;
                let mut offset = 0usize;
                while offset < num_rows {
                    let chunk_rows = max_rows.min(num_rows - offset);
                    let mut dst = sink.provide_buffer_with_metadata(
                        zencodec::decode::BatchMeta::final_rows((y_start + offset) as u32),
                        zencodec::decode::StripDimensions::new(width, chunk_rows as u32),
                        &descriptor,
                        &row_meta,
                    )?;
                    if dst.width() != width
                        || dst.height() != chunk_rows as u32
                        || dst.format() != &descriptor
                    {
                        return Err(
                            "sink returned a buffer with a different geometry or descriptor".into(),
                        );
                    }
                    for mut band in dst.bands_mut() {
                        let band_rel_y = band.start_y() as usize;
                        let band_h = band.height() as usize;
                        let band_stride = band.stride_bytes();
                        let band_bytes = band.as_bytes_mut();
                        convert_substrip(offset + band_rel_y, band_h, band_bytes, band_stride);
                        if let (Some(alpha), Some(a_off)) = (alpha_plane.as_deref(), alpha_offset) {
                            let img_y_base = y_start + offset + band_rel_y;
                            for r in 0..band_h {
                                let img_y = img_y_base + r;
                                let a_row = &alpha[img_y * fw..img_y * fw + fw];
                                let dst_row = &mut band_bytes[r * band_stride..][..fw * 4];
                                for (px, &a) in
                                    dst_row.as_chunks_mut::<4>().0.iter_mut().zip(a_row.iter())
                                {
                                    px[a_off] = a;
                                }
                            }
                        }
                    }
                    offset += chunk_rows;
                }
                Ok::<(), SinkError>(())
            })
            .map_err(|e| zencodec::CodecError::of(at!(DecodeError::from(e))))?;

        sink_res.map_err(wrap_sink_to_codec)?;

        if let Some(ref p) = job.pulse
            && how_far::Report::may_report(p)
            && emitted_rows > 0
        {
            how_far::Report::advance(p, emitted_rows as u64);
        }
    }

    sink.finish().map_err(wrap_sink_to_codec)?;
    Ok(DirectPushOutcome::Done(
        OutputInfo::full_decode(width, height, descriptor)
            .with_orientation_applied(Orientation::Identity),
    ))
}

/// Direct-to-sink VP8L push decode: emits each L2-hot 16-row inverse-transformed
/// strip straight into the sink's strided `PixelViewMut` bands with zero
/// full-frame output buffer allocation (#123).
fn push_vp8l_direct_to_sink(
    job: &WebpDecodeJob,
    data: &[u8],
    sink: &mut dyn zencodec::decode::DecodeRowSink,
    preferred: &[PixelFormat],
) -> Result<DirectPushOutcome, At<zencodec::CodecError>> {
    use crate::decoder::lossless::{EmitRowsFn, emit_bgra_rows, emit_rgb_rows, emit_rgba_rows};
    use crate::decoder::vp8v2::OutputFormat;

    check_input_size_limit(data.len(), job.effective_input_size_limit())?;

    if let Some(ref p) = job.pulse {
        enough::Stop::check(p)
            .map_err(|e| zencodec::CodecError::of(at!(DecodeError::Cancelled(e))))?;
    }

    let cfg = job.build_config();
    let (stop, pulse) = native_controls(job.pulse.as_ref());
    let mut decoder = match crate::WebPDecoder::new_with_options_and_limits(
        data,
        cfg.to_options(),
        cfg.limits,
        stop,
        pulse,
    ) {
        Ok(d) => d,
        Err(e)
            if matches!(
                e.error(),
                DecodeError::Cancelled(_) | DecodeError::MemoryLimitExceeded
            ) =>
        {
            return Err(zencodec::CodecError::of(e));
        }
        Err(_) => return Ok(DirectPushOutcome::Fallback),
    };

    if !decoder.is_static_lossless() {
        return Ok(DirectPushOutcome::Fallback);
    }

    let (width, height) = decoder.dimensions();
    if resolve_crop_rect(job.crop_hint, width, height).is_some() {
        return Ok(DirectPushOutcome::Fallback);
    }
    job.effective_limits()
        .check_dimensions(width, height)
        .map_err(wrap_limit_error)?;

    let native_info = decoder.info();
    let raw_info = to_image_info(&native_info, None);
    let resolved_orient = if job.orientation.bakes() {
        resolve_orientation(job.orientation, raw_info.orientation)
    } else {
        Orientation::Identity
    };
    if resolved_orient != Orientation::Identity {
        return Ok(DirectPushOutcome::Fallback);
    }

    let has_alpha = native_info.has_alpha;
    let (out_fmt, descriptor, info) =
        resolve_decode_target(has_alpha, raw_info, job.policy.as_ref(), preferred)
            .map_err(zencodec::CodecError::of)?;

    let emit_rows: EmitRowsFn = match out_fmt {
        OutputFormat::Rgb => emit_rgb_rows,
        OutputFormat::Rgba => emit_rgba_rows,
        OutputFormat::Bgra => emit_bgra_rows,
        _ => unreachable!("resolve_decode_target only returns Rgb/Rgba/Bgra"),
    };
    let force_opaque_alpha = !has_alpha && out_fmt.bpp() == 4;

    sink.begin(width, height, descriptor.clone())
        .map_err(wrap_sink_to_codec)?;

    let max_rows = sink.max_buffer_rows().get() as usize;
    let row_meta = row_metadata_for_info(&info);
    let mut sink_err: Option<SinkError> = None;

    let decode_res = decoder.read_lossless_to_strips(&mut |final_argb, fw, y_start, num_rows| {
        let mut offset = 0usize;
        while offset < num_rows {
            let chunk_rows = max_rows.min(num_rows - offset);
            let mut dst = match sink.provide_buffer_with_metadata(
                zencodec::decode::BatchMeta::final_rows((y_start + offset) as u32),
                zencodec::decode::StripDimensions::new(width, chunk_rows as u32),
                &descriptor,
                &row_meta,
            ) {
                Ok(v) => v,
                Err(e) => {
                    sink_err = Some(e);
                    return false;
                }
            };
            if dst.width() != width
                || dst.height() != chunk_rows as u32
                || dst.format() != &descriptor
            {
                sink_err =
                    Some("sink returned a buffer with a different geometry or descriptor".into());
                return false;
            }
            for mut band in dst.bands_mut() {
                let band_rel_y = band.start_y() as usize;
                let band_h = band.height() as usize;
                let band_stride = band.stride_bytes();
                let band_bytes = band.as_bytes_mut();
                let sub_y = offset + band_rel_y;
                let sub_argb = &final_argb[sub_y * fw..(sub_y + band_h) * fw];
                emit_rows(sub_argb, fw, band_h, band_bytes, band_stride);
                if force_opaque_alpha {
                    for r in 0..band_h {
                        let _ = crate::packed_pixels::fill_alpha_bgra(
                            &mut band_bytes[r * band_stride..][..fw * 4],
                        );
                    }
                }
            }
            offset += chunk_rows;
        }
        true
    });

    if let Some(err) = sink_err {
        return Err(wrap_sink_to_codec(err));
    }
    decode_res.map_err(zencodec::CodecError::of)?;

    sink.finish().map_err(wrap_sink_to_codec)?;
    Ok(DirectPushOutcome::Done(
        OutputInfo::full_decode(width, height, descriptor)
            .with_orientation_applied(Orientation::Identity),
    ))
}

/// Native direct-to-sink `push_decoder` for both lossy VP8 and lossless VP8L.
///
/// Writes decoded strips straight into the sink's strided `PixelViewMut` bands
/// without intermediate staging buffers or full-frame output copies. Transparently
/// falls back to the full-decode helper only when required (animations, baked
/// non-identity orientation, `UpsamplingMethod::Simple`, VP8 filter-off
/// `extra_y_rows < 2`, or container recovery edge cases).
fn push_decoder_impl<'a>(
    job: WebpDecodeJob,
    data: Cow<'a, [u8]>,
    sink: &mut dyn zencodec::decode::DecodeRowSink,
    preferred: &[PixelFormat],
) -> Result<OutputInfo, At<zencodec::CodecError>> {
    if job.config.prefer_streaming
        && let Ok(probe) = crate::detect::probe(&data)
        && !probe.has_animation
    {
        match probe.bitstream {
            crate::detect::BitstreamType::Lossy { .. } => {
                match push_vp8_direct_to_sink(&job, &data, sink, preferred)? {
                    DirectPushOutcome::Done(info) => return Ok(info),
                    DirectPushOutcome::Fallback => {}
                }
            }
            crate::detect::BitstreamType::Lossless => {
                match push_vp8l_direct_to_sink(&job, &data, sink, preferred)? {
                    DirectPushOutcome::Done(info) => return Ok(info),
                    DirectPushOutcome::Fallback => {}
                }
            }
        }
    }

    push_full_image_to_sink(job, data, sink, preferred)
}

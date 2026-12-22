//! Byte configuration shared by sweep cells and operating points.

use super::{CostModel, EncoderConfig, EncoderParams, Preset};

/// Fingerprint the native encoder configuration after normal encoder lowering.
///
/// Compare these digests for the same input and job context. Retain alpha
/// settings even for opaque inputs so a sweep cell can be identified before
/// it has an image. Metadata, limits, cancellation and allocation preferences
/// belong to the job. WebP encoding runs serially and has no thread-count knob.
pub(crate) fn fingerprint(config: &EncoderConfig) -> u64 {
    let EncoderParams {
        use_lossy,
        lossy_quality,
        method,
        sns_strength,
        filter_strength,
        filter_sharpness,
        num_segments,
        preset,
        target_size,
        target_psnr,
        sharp_yuv,
        alpha_quality,
        alpha_effort,
        partition_limit,
        exact,
        near_lossless,
        smooth_segment_map,
        cost_model,
        multi_pass_stats,
        segment_quant_overrides,
        spatial_guidance: _,
        alloc_pref: _,
    } = config.to_params();

    // Fixed-width fields and explicit little-endian floats make the byte
    // sequence independent of platform and standard-library Hash encodings.
    let mut digest = Fingerprint(0xcbf2_9ce4_8422_2325);
    digest.write(b"zenwebp-encoder-v1");
    digest.write(&[u8::from(use_lossy), lossy_quality, method]);
    if !use_lossy {
        // VP8L shares the quality/method dials and encodes alpha losslessly.
        digest.write(&[near_lossless, u8::from(exact)]);
        return digest.0;
    }

    // Concrete presets resolve to the four native tuning values. Auto can
    // still choose new values during encoding.
    let auto = preset == Preset::Auto;
    digest.write(&[
        u8::from(auto),
        sns_strength,
        filter_strength,
        filter_sharpness,
        num_segments,
        alpha_quality,
        alpha_effort.unwrap_or(method),
        u8::from(smooth_segment_map && (num_segments > 1 || auto)),
        match cost_model {
            CostModel::ZenwebpDefault => 0,
            CostModel::StrictLibwebpParity => 1,
        },
        u8::from(multi_pass_stats && method == 4),
    ]);
    digest.write(&target_size.to_le_bytes());
    digest.float(target_psnr);
    // Automatic retries and an explicit zero partition limit differ.
    digest.optional(partition_limit, Fingerprint::byte);
    digest.optional(sharp_yuv, |digest, sharp| match sharp {
        crate::encoder::SharpYuvConfig::Libwebp => digest.byte(0),
        crate::encoder::SharpYuvConfig::Newton {
            max_iterations,
            convergence_threshold,
            refine_y,
        } => {
            digest.byte(1);
            digest.write(&max_iterations.to_le_bytes());
            digest.float(convergence_threshold);
            digest.byte(u8::from(refine_y));
        }
    });
    digest.optional(segment_quant_overrides, |digest, offsets| {
        digest.write(&offsets.map(|offset| offset as u8));
    });
    digest.optional(
        config.as_lossy().and_then(|vp8| vp8.target_zensim),
        |digest, target| {
            // The target also selects a single-pass starting quality when the
            // scoring feature is disabled. Only measured search uses the tolerances.
            digest.float(target.target);
            if cfg!(feature = "target-zensim") {
                digest.optional(target.max_overshoot, Fingerprint::float);
                digest.optional(target.max_undershoot_ship, Fingerprint::float);
                digest.optional(target.max_undershoot, Fingerprint::float);
                digest.byte(target.max_passes);
            }
        },
    );
    digest.0
}

struct Fingerprint(u64);

impl Fingerprint {
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn byte(&mut self, byte: u8) {
        self.write(&[byte]);
    }

    fn float(&mut self, value: f32) {
        let bits = if value == 0.0 { 0 } else { value.to_bits() };
        self.write(&bits.to_le_bytes());
    }

    fn optional<T>(&mut self, value: Option<T>, write: impl FnOnce(&mut Self, T)) {
        self.byte(u8::from(value.is_some()));
        if let Some(value) = value {
            write(self, value);
        }
    }
}

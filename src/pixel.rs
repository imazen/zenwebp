//! Type-safe pixel format traits for encoding.
//!
//! When the `pixel-types` feature is enabled, you can encode generic pixel types
//! from the [`rgb`] crate instead of raw byte slices:
//!
//! ```rust,no_run
//! use rgb::Rgb;
//! use zenwebp::EncoderConfig;
//!
//! let pixels: Vec<Rgb<u8>> = vec![Rgb::new(255, 0, 0); 4 * 4];
//! let config = EncoderConfig::new_lossy();
//! let webp = config.encode_pixels(&pixels, 4, 4)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! For decoding, use [`crate::decoder`] (returning color- and
//! orientation-tagged [`zenpixels::PixelBuf`] / [`zenpixels::PlanarBuf`]).

use alloc::vec::Vec;

use rgb::{ComponentBytes, Rgb, Rgba};

use crate::encoder::{EncodeRequest, EncodeResult, EncoderConfig, PixelLayout};

mod private {
    pub trait Sealed {}
}

/// Pixel type that can be encoded to WebP.
pub trait EncodePixel: Copy + 'static + private::Sealed {
    /// Number of color channels.
    const CHANNELS: usize;
    /// The corresponding [`PixelLayout`] for encoding.
    fn color_type() -> PixelLayout;
}

// --- Sealed impls ---

impl private::Sealed for Rgb<u8> {}
impl private::Sealed for Rgba<u8> {}
impl private::Sealed for rgb::Bgr<u8> {}
impl private::Sealed for rgb::Bgra<u8> {}
impl private::Sealed for rgb::Argb<u8> {}
impl private::Sealed for rgb::Gray<u8> {}
impl private::Sealed for rgb::GrayAlpha<u8> {}

// --- EncodePixel impls ---

impl EncodePixel for Rgb<u8> {
    const CHANNELS: usize = 3;
    fn color_type() -> PixelLayout {
        PixelLayout::Rgb8
    }
}

impl EncodePixel for Rgba<u8> {
    const CHANNELS: usize = 4;
    fn color_type() -> PixelLayout {
        PixelLayout::Rgba8
    }
}

impl EncodePixel for rgb::Bgr<u8> {
    const CHANNELS: usize = 3;
    fn color_type() -> PixelLayout {
        PixelLayout::Bgr8
    }
}

impl EncodePixel for rgb::Bgra<u8> {
    const CHANNELS: usize = 4;
    fn color_type() -> PixelLayout {
        PixelLayout::Bgra8
    }
}

impl EncodePixel for rgb::Argb<u8> {
    const CHANNELS: usize = 4;
    fn color_type() -> PixelLayout {
        PixelLayout::Argb8
    }
}

impl EncodePixel for rgb::Gray<u8> {
    const CHANNELS: usize = 1;
    fn color_type() -> PixelLayout {
        PixelLayout::L8
    }
}

impl EncodePixel for rgb::GrayAlpha<u8> {
    const CHANNELS: usize = 2;
    fn color_type() -> PixelLayout {
        PixelLayout::La8
    }
}

/// Encode an [`imgref::ImgRef`] to WebP with default settings.
///
/// # Example
///
/// ```rust,no_run
/// use rgb::Rgba;
/// use imgref::ImgVec;
///
/// let img = ImgVec::new(vec![Rgba::new(255, 0, 0, 255); 4 * 4], 4, 4);
/// let webp = zenwebp::pixel::encode_img(img.as_ref())?;
/// # Ok::<(), whereat::At<zenwebp::EncodeError>>(())
/// ```
#[cfg(feature = "imgref")]
pub fn encode_img<P: EncodePixel>(img: imgref::ImgRef<'_, P>) -> EncodeResult<Vec<u8>>
where
    [P]: ComponentBytes<u8>,
{
    let width = img.width() as u32;
    let height = img.height() as u32;
    let buf: &[u8] = img.buf().as_bytes();
    let config = EncoderConfig::new_lossy();
    EncodeRequest::new(&config, buf, P::color_type(), width, height)
        .with_stride(img.stride())
        .encode()
}

/// Encode typed pixel data to WebP with default settings.
///
/// For custom settings, use [`EncoderConfig::encode_pixels`].
pub fn encode<P: EncodePixel>(pixels: &[P], width: u32, height: u32) -> EncodeResult<Vec<u8>>
where
    [P]: ComponentBytes<u8>,
{
    EncoderConfig::new_lossy().encode_pixels(pixels, width, height)
}

impl EncoderConfig {
    /// Encode typed pixel data to WebP.
    ///
    /// Supports [`Rgb<u8>`], [`Rgba<u8>`], [`Bgr<u8>`](rgb::Bgr),
    /// [`Bgra<u8>`](rgb::Bgra), [`Gray<u8>`](rgb::Gray), and
    /// [`GrayAlpha<u8>`](rgb::GrayAlpha).
    pub fn encode_pixels<P: EncodePixel>(
        &self,
        pixels: &[P],
        width: u32,
        height: u32,
    ) -> EncodeResult<Vec<u8>>
    where
        [P]: ComponentBytes<u8>,
    {
        let bytes: &[u8] = pixels.as_bytes();
        let color = P::color_type();
        EncodeRequest::new(self, bytes, color, width, height).encode()
    }

    /// Encode an [`imgref::ImgRef`] to WebP.
    #[cfg(feature = "imgref")]
    pub fn encode_img<P: EncodePixel>(&self, img: imgref::ImgRef<'_, P>) -> EncodeResult<Vec<u8>>
    where
        [P]: ComponentBytes<u8>,
    {
        let width = img.width() as u32;
        let height = img.height() as u32;
        let buf: &[u8] = img.buf().as_bytes();
        EncodeRequest::new(self, buf, P::color_type(), width, height)
            .with_stride(img.stride())
            .encode()
    }
}

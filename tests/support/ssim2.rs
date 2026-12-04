use fast_ssim2::{PixelDescriptor, PixelSlice, compute_ssimulacra2};

/// Score two tightly packed sRGB images using the standard SDR metric.
pub fn score_rgb8(
    source: &[u8],
    distorted: &[u8],
    width: u32,
    height: u32,
) -> Result<f64, Box<dyn std::error::Error>> {
    let stride = usize::try_from(width)?
        .checked_mul(3)
        .ok_or("RGB row overflow")?;
    let n = stride
        .checked_mul(usize::try_from(height)?)
        .ok_or("RGB image overflow")?;
    if source.len() != n || distorted.len() != n {
        return Err("RGB buffer length does not match the image dimensions".into());
    }
    let source = PixelSlice::new(source, width, height, stride, PixelDescriptor::RGB8_SRGB)?;
    let distorted = PixelSlice::new(distorted, width, height, stride, PixelDescriptor::RGB8_SRGB)?;
    Ok(compute_ssimulacra2(&source, &distorted)?)
}

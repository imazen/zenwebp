//! Bridge byte-strided views to the native encoder's whole-pixel stride.
use alloc::borrow::Cow;
use zenpixels::PixelView;

pub(super) fn whole_pixel_rows<'a>(
    pixels: &PixelView<'a>,
) -> Result<(Cow<'a, [u8]>, usize), whereat::At<zenpixels::BufferError>> {
    let pixel_size = pixels.row_bytes() / pixels.width() as usize;
    if let Some((bytes, stride)) = pixels.as_strided()
        && stride.is_multiple_of(pixel_size)
    {
        Ok((Cow::Borrowed(bytes), stride / pixel_size))
    } else {
        Ok((pixels.to_contiguous_bytes()?, pixels.width() as usize))
    }
}

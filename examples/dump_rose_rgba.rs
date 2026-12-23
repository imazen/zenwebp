use std::fs;
fn main() {
    let bytes = fs::read("/home/lilith/work/imageflow-zen-v3/.image-cache/sources/imageflow-resources/test_inputs/1_webp_ll.webp").unwrap();
    let __pixels_buf = zenwebp::decoder::decode_rgba(&bytes).unwrap();
    let (w, h) = (__pixels_buf.width(), __pixels_buf.height());
    let pixels = __pixels_buf.into_vec::<u8>().unwrap();
    fs::write("/tmp/zenwebp_oneshot_decoded.rgba", &pixels).unwrap();
    println!("Decoded {w}x{h}, {} bytes", pixels.len());
}

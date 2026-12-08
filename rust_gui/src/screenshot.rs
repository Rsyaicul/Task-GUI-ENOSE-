use std::fs;
use std::io::Write;
use std::path::Path;

/// Minimal lossless RGBA PNG encoder (RFC 2083 + RFC 1950 uncompressed DEFLATE store blocks)
/// used to save genuine `egui::Event::Screenshot` framebuffers from the running OpenGL desktop window
/// without adding external image crate dependencies.
pub fn save_color_image_png(image: &egui::ColorImage, path: &Path) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let w = image.size[0] as u32;
    let h = image.size[1] as u32;
    if w == 0 || h == 0 {
        return Err("Empty screenshot dimensions".into());
    }

    let mut raw_scanlines = Vec::with_capacity((w as usize * 4 + 1) * h as usize);
    for y in 0..(h as usize) {
        raw_scanlines.push(0u8); // Filter type 0 (None)
        let row_start = y * (w as usize);
        for x in 0..(w as usize) {
            let px = image.pixels[row_start + x];
            raw_scanlines.extend_from_slice(&px.to_srgba_unmultiplied());
        }
    }

    let zlib_data = wrap_zlib_store(&raw_scanlines);

    let mut out = Vec::with_capacity(zlib_data.len() + 128);
    // PNG Magic Signature
    out.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    // IHDR chunk
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8-bit RGBA, non-interlaced
    write_png_chunk(&mut out, b"IHDR", &ihdr);

    // IDAT chunk
    write_png_chunk(&mut out, b"IDAT", &zlib_data);

    // IEND chunk
    write_png_chunk(&mut out, b"IEND", &[]);

    let mut f = fs::File::create(path).map_err(|e| e.to_string())?;
    f.write_all(&out).map_err(|e| e.to_string())?;
    Ok(())
}

fn wrap_zlib_store(data: &[u8]) -> Vec<u8> {
    let mut z = Vec::with_capacity(data.len() + (data.len() / 65535 + 2) * 5 + 6);
    // Zlib header: CMF=0x78 (Deflate, 32K), FLG=0x01 ((0x78*256 + 0x01) % 31 == 0)
    z.extend_from_slice(&[0x78, 0x01]);

    let chunks: Vec<&[u8]> = if data.is_empty() {
        vec![&[]]
    } else {
        data.chunks(65_535).collect()
    };
    for (i, ch) in chunks.iter().enumerate() {
        let is_last = i + 1 == chunks.len();
        z.push(if is_last { 0x01 } else { 0x00 });
        let len = ch.len() as u16;
        let nlen = !len;
        z.extend_from_slice(&len.to_le_bytes());
        z.extend_from_slice(&nlen.to_le_bytes());
        z.extend_from_slice(ch);
    }

    let adler = adler32(data);
    z.extend_from_slice(&adler.to_be_bytes());
    z
}

fn adler32(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % MOD_ADLER;
        b = (b + a) % MOD_ADLER;
    }
    (b << 16) | a
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let c = crc32(&out[crc_start..]);
    out.extend_from_slice(&c.to_be_bytes());
}

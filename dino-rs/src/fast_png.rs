//! Non-interlaced, 8-bit RGB(A) PNGs. The png reader validates the header.
//! Fall back to it for any unsupported or malformed stream.
#[cfg(target_arch = "x86_64")]
mod scaled;

#[cfg(target_arch = "x86_64")]
pub(super) enum Scaled<'a> {
    /// Vertically reduced rows still require horizontal resampling.
    Rows(&'a [u8]),
    /// Both axes have been resampled.
    Rgb(Vec<u8>),
}

#[derive(Default)]
pub(super) struct Scratch {
    compressed: Vec<u8>,
    inflater: Option<Box<sirocco::inflate::Decoder>>,
    filtered: Vec<u8>,
    #[cfg(target_arch = "x86_64")]
    scale: scaled::Scale,
}

impl Scratch {
    pub fn decode(&mut self, data: &[u8], info: &png::Info<'_>, dst: &mut [u8]) -> Option<()> {
        let channels = match info.color_type {
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            _ => return None,
        };
        // Bound both per-worker scratch buffers. Other inputs still go through
        // the streaming decoder using the already validated header.
        if data.len() > 32 << 20
            || info.interlaced
            || info.bit_depth != png::BitDepth::Eight
            || info.animation_control.is_some()
        {
            return None;
        }
        let width = info.width as usize;
        let height = info.height as usize;
        let row = width.checked_mul(channels)?;
        if width == 0
            || height == 0
            || row.checked_mul(height)? != dst.len()
            || dst.len() > 32 << 20
        {
            return None;
        }
        let timer = super::profile::now();
        let compressed = idat(data, &mut self.compressed)?;
        let n = dst.len() + height;
        if self.filtered.len() < n {
            self.filtered.resize(n, 0);
        }
        let inflater = self
            .inflater
            .get_or_insert_with(|| Box::new(sirocco::inflate::Decoder::new(sirocco::Format::Zlib)));
        // An aborted or malformed stream must not affect the next file.
        inflater.reset();
        let result = inflater
            .decompress(compressed, &mut self.filtered[..n], true)
            .ok()?;
        if !result.done || result.output.len() != n || result.consumed != compressed.len() {
            return None;
        }
        super::profile::add(timer, |t| &mut t.inflate);
        let timer = super::profile::now();
        let lines = result.output;
        if channels == 3 {
            reconstruct::<3>(lines, row, dst)?;
        } else {
            reconstruct::<4>(lines, row, dst)?;
        }
        super::profile::add(timer, |t| &mut t.filter);
        Some(())
    }
}

fn idat<'a>(data: &'a [u8], scratch: &'a mut Vec<u8>) -> Option<&'a [u8]> {
    // Only concatenate consecutive IDAT chunks. In the common single-chunk
    // case the inflater can borrow directly from the encoded file.
    let mut chunks = data.get(8..)?;
    let mut first: Option<&[u8]> = None;
    scratch.clear();
    loop {
        let len = u32::from_be_bytes(chunks.get(..4)?.try_into().ok()?) as usize;
        if len > data.len() {
            return None;
        }
        let chunk = chunks.get(4..8 + len)?;
        let crc = chunks.get(8 + len..12 + len)?;
        chunks = chunks.get(12 + len..)?;
        if &chunk[..4] == b"IDAT" {
            if crc32fast::hash(chunk).to_be_bytes() != crc {
                return None;
            }
            if let Some(prev) = first {
                if scratch.is_empty() {
                    scratch.reserve(data.len());
                    scratch.extend_from_slice(prev);
                }
                scratch.extend_from_slice(&chunk[4..]);
            } else {
                first = Some(&chunk[4..]);
            }
        } else if let Some(prev) = first {
            if &chunk[..4] != b"IEND" || len != 0 || crc32fast::hash(chunk).to_be_bytes() != crc {
                return None;
            }
            return if scratch.is_empty() {
                Some(prev)
            } else {
                Some(scratch)
            };
        }
    }
}

fn reconstruct<const C: usize>(lines: &[u8], row: usize, dst: &mut [u8]) -> Option<()> {
    reconstruct_after::<C>(lines, row, dst, &[])
}
fn reconstruct_after<'a, const C: usize>(
    lines: &[u8],
    row: usize,
    dst: &'a mut [u8],
    mut above: &'a [u8],
) -> Option<()> {
    if !matches!(C, 3 | 4)
        || row == 0
        || !row.is_multiple_of(C)
        || !dst.len().is_multiple_of(row)
        || lines.len() != dst.len() + dst.len() / row
    {
        return None;
    }
    if !above.is_empty() && above.len() != row {
        return None;
    }
    let mut dst = dst;
    let mut lines = lines;
    while !lines.is_empty() {
        #[cfg(target_arch = "x86_64")]
        if row >= C * 8
            && !above.is_empty()
            && lines.len() >= 4 * (row + 1)
            && (0..4).all(|k| lines[k * (row + 1)] == 4)
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
        {
            let (block, tail) = dst.split_at_mut(4 * row);
            // SAFETY: four whole rows, at least eight pixels per row, and a
            // separate previous row. CPU feature detection precedes the call.
            unsafe {
                simd::paeth4::<C>(lines, row, above, block);
            }
            above = &block[3 * row..];
            dst = tail;
            lines = &lines[4 * (row + 1)..];
            continue;
        }
        let (line, rest) = lines.split_at(row + 1);
        lines = rest;
        let (out, tail) = dst.split_at_mut(row);
        dst = tail;
        let src = &line[1..];
        match line[0] {
            0 => out.copy_from_slice(src),
            2 if above.is_empty() => out.copy_from_slice(src),
            2 => {
                for ((o, &a), &v) in out.iter_mut().zip(above).zip(src) {
                    *o = a.wrapping_add(v);
                }
            }
            1..=4 => {
                #[cfg(target_arch = "x86_64")]
                if std::is_x86_feature_detected!("sse4.1") && !above.is_empty() {
                    // SAFETY: input, output, and previous row have equal length and contain whole pixels.
                    unsafe {
                        simd::filter::<C>(line[0], src, above, out);
                    }
                    above = out;
                    continue;
                }
                scalar::<C>(line[0], src, above, out, 0);
            }
            _ => return None,
        }
        above = out;
    }
    Some(())
}
#[inline]
fn scalar<const C: usize>(filter: u8, src: &[u8], up: &[u8], dst: &mut [u8], start: usize) {
    for i in start..src.len() {
        let a = if i < C { 0 } else { dst[i - C] as i16 };
        let b = if up.is_empty() { 0 } else { up[i] as i16 };
        let c = if i < C || up.is_empty() {
            0
        } else {
            up[i - C] as i16
        };
        let p = match filter {
            1 => a,
            3 => (a + b) / 2,
            _ => {
                let t = 3 * c - a - b;
                if t <= a.min(b) {
                    a.max(b)
                } else if t >= a.max(b) {
                    a.min(b)
                } else {
                    c
                }
            }
        };
        dst[i] = src[i].wrapping_add(p as u8);
    }
}

#[cfg(target_arch = "x86_64")]
mod simd {
    use std::arch::x86_64::*;
    #[target_feature(enable = "sse4.1")]
    pub(super) unsafe fn filter<const C: usize>(kind: u8, src: &[u8], up: &[u8], dst: &mut [u8]) {
        let mut i = 0;
        // SAFETY: at least 16 (Sub) or 4 (Avg, Paeth) bytes remain for every
        // unaligned load/store. RGB stores overlap by one byte, overwritten by
        // the next iteration or scalar tail. Only the low C bytes carry state.
        unsafe {
            let mut left = _mm_setzero_si128();
            let mut corner = left;
            if kind == 1 {
                while i + 16 <= src.len() {
                    let mut v = _mm_loadu_si128(src.as_ptr().add(i).cast());
                    if C == 3 {
                        v = _mm_add_epi8(v, _mm_slli_si128::<3>(v));
                        v = _mm_add_epi8(v, _mm_slli_si128::<6>(v));
                        v = _mm_add_epi8(v, _mm_slli_si128::<12>(v));
                        v = _mm_add_epi8(v, left);
                        left = _mm_shuffle_epi8(
                            v,
                            _mm_setr_epi8(
                                12, 13, 14, 12, 13, 14, 12, 13, 14, 12, 13, 14, 12, 13, 14, 12,
                            ),
                        );
                    } else {
                        v = _mm_add_epi8(v, _mm_slli_si128::<4>(v));
                        v = _mm_add_epi8(v, _mm_slli_si128::<8>(v));
                        v = _mm_add_epi8(v, left);
                        left = _mm_shuffle_epi32::<255>(v);
                    }
                    _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), v);
                    i += if C == 3 { 15 } else { 16 };
                }
            } else if kind == 3 {
                while i + 4 <= src.len() {
                    let top = _mm_loadu_si32(up.as_ptr().add(i));
                    let delta = _mm_loadu_si32(src.as_ptr().add(i));
                    let ceil = _mm_avg_epu8(left, top);
                    let carry = _mm_and_si128(_mm_xor_si128(left, top), _mm_set1_epi8(1));
                    left = _mm_add_epi8(_mm_sub_epi8(ceil, carry), delta);
                    _mm_storeu_si32(dst.as_mut_ptr().add(i), left);
                    i += C;
                }
            } else {
                while i + 4 <= src.len() {
                    let top = _mm_cvtepu8_epi16(_mm_loadu_si32(up.as_ptr().add(i)));
                    let delta = _mm_cvtepu8_epi16(_mm_loadu_si32(src.as_ptr().add(i)));
                    let lo = _mm_min_epi16(left, top);
                    let hi = _mm_max_epi16(left, top);
                    let base = _mm_sub_epi16(_mm_mullo_epi16(corner, _mm_set1_epi16(3)), top);
                    let limit = _mm_sub_epi16(base, left);
                    let under = _mm_cmpgt_epi16(limit, lo);
                    let over = _mm_cmpgt_epi16(hi, limit);
                    let pred = _mm_blendv_epi8(hi, _mm_blendv_epi8(lo, corner, over), under);
                    left = _mm_add_epi8(pred, delta);
                    corner = top;
                    _mm_storeu_si32(dst.as_mut_ptr().add(i), _mm_packus_epi16(left, left));
                    i += C;
                }
            }
        }
        super::scalar::<C>(kind, src, up, dst, i);
    }

    // Four Paeth rows processed as a diagonal. At column x the SIMD lanes
    // decode (y,x),(y+1,x-1),(y+2,x-2),(y+3,x-3). Therefore the previous
    // iteration's output supplies both left and upper neighbors.
    #[target_feature(enable = "avx512bw,avx512vl")]
    pub(super) unsafe fn paeth4<const C: usize>(
        lines: &[u8],
        row: usize,
        above: &[u8],
        dst: &mut [u8],
    ) {
        let step = row + 1;
        for k in 0..3 {
            let (prev, cur) = dst.split_at_mut(k * row);
            let top = if k == 0 {
                above
            } else {
                &prev[(k - 1) * row..]
            };
            let n = (3 - k) * C;
            super::scalar::<C>(4, &lines[k * step + 1..][..n], top, &mut cur[..n], 0);
        }
        let mut x = 3 * C;
        // SAFETY: the prefix initialized three, two, one and zero pixels.
        // Each diagonal reads and writes 4 bytes starting at x - k*C in
        // row k. x starts at 3*C and x+4 never exceeds row. Extra bytes in
        // RGB stores are overwritten by the next pixel or the scalar tail.
        unsafe {
            let d = dst.as_mut_ptr();
            let r = lines.as_ptr().add(1);
            let up = above.as_ptr();
            let load = |p: *const u8| p.cast::<i32>().read_unaligned();
            let mut left = _mm256_cvtepu8_epi16(_mm_setr_epi32(
                load(d.add(2 * C)),
                load(d.add(row + C)),
                load(d.add(2 * row)),
                0,
            ));
            let mut corner = _mm256_cvtepu8_epi16(_mm_setr_epi32(
                load(up.add(2 * C)),
                load(d.add(C)),
                load(d.add(row)),
                0,
            ));
            let shift = _mm256_setr_epi16(16, 17, 18, 19, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
            while x + 4 <= row {
                let top = _mm256_permutex2var_epi16(
                    left,
                    shift,
                    _mm256_cvtepu8_epi16(_mm_loadu_si32(up.add(x))),
                );
                let lo = _mm256_min_epi16(left, top);
                let hi = _mm256_max_epi16(left, top);
                let limit = _mm256_sub_epi16(
                    _mm256_mullo_epi16(corner, _mm256_set1_epi16(3)),
                    _mm256_add_epi16(left, top),
                );
                let under = _mm256_cmpge_epi16_mask(lo, limit);
                let over = _mm256_cmpge_epi16_mask(limit, hi);
                let p = _mm256_mask_mov_epi16(_mm256_mask_mov_epi16(corner, over, lo), under, hi);
                let delta = _mm_setr_epi32(
                    load(r.add(x)),
                    load(r.add(x + step - C)),
                    load(r.add(x + 2 * (step - C))),
                    load(r.add(x + 3 * (step - C))),
                );
                left = _mm256_add_epi8(p, _mm256_cvtepu8_epi16(delta));
                corner = top;
                let packed = _mm256_cvtepi16_epi8(left);
                _mm_storeu_si32(d.add(x), packed);
                d.add(x + row - C)
                    .cast::<i32>()
                    .write_unaligned(_mm_extract_epi32::<1>(packed));
                d.add(x + 2 * (row - C))
                    .cast::<i32>()
                    .write_unaligned(_mm_extract_epi32::<2>(packed));
                d.add(x + 3 * (row - C))
                    .cast::<i32>()
                    .write_unaligned(_mm_extract_epi32::<3>(packed));
                x += C;
            }
        }
        for k in 0..4 {
            let (prev, cur) = dst.split_at_mut(k * row);
            let top = if k == 0 {
                above
            } else {
                &prev[(k - 1) * row..]
            };
            super::scalar::<C>(
                4,
                &lines[k * step + 1..][..row],
                top,
                &mut cur[..row],
                x - k * C,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reconstruct_all_filters() {
        for w in [
            1, 2, 3, 4, 5, 6, 10, 15, 16, 17, 18, 22, 31, 32, 33, 63, 65, 77, 101, 256, 301, 512,
            855, 1600,
        ] {
            for k in 0..=5u8 {
                test_rows::<3>(w, k);
                test_rows::<4>(w, k);
            }
        }
    }
    fn test_rows<const C: usize>(w: usize, k: u8) {
        let row = w * C;
        let h = 21;
        let mut seed = 813555291u32;
        let mut encoded = vec![0; (row + 1) * h];
        let mut expected = vec![0; row * h];
        for (j, line) in encoded.chunks_exact_mut(row + 1).enumerate() {
            line[0] = if k != 5 { k } else { (j % 5) as u8 };
            let (prev, out) = expected.split_at_mut(row * j);
            for i in 0..row {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                line[i + 1] = seed as u8;
                let a = if i >= C { out[i - C] as i16 } else { 0 };
                let b = if j > 0 {
                    prev[(j - 1) * row + i] as i16
                } else {
                    0
                };
                let c = if i >= C && j > 0 {
                    prev[(j - 1) * row + i - C] as i16
                } else {
                    0
                };
                let pa = (b - c).abs();
                let pb = (a - c).abs();
                let pc = (a + b - 2 * c).abs();
                let p = match line[0] {
                    0 => 0,
                    1 => a,
                    2 => b,
                    3 => (a + b) / 2,
                    _ if pa <= pb && pa <= pc => a,
                    _ if pb <= pc => b,
                    _ => c,
                };
                out[i] = line[i + 1].wrapping_add(p as u8);
            }
        }
        let mut actual = vec![17; row * h];
        reconstruct::<C>(&encoded, row, &mut actual).unwrap();
        assert!(
            actual == expected,
            "C {C}, w {w}, k {k}, first diff {:?}",
            actual.iter().zip(&expected).position(|(x, y)| x != y)
        );
    }
}

#[cfg(test)]
mod stream_tests {
    use super::*;
    use std::io::Cursor;

    pub(super) fn chunk(tag: &[u8; 4], body: &[u8], out: &mut Vec<u8>) {
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        out.extend_from_slice(&crc32fast::hash(&out[start..]).to_be_bytes());
    }

    #[test]
    fn split_stream_crc_adler_and_recovery() {
        let mut scratch = Scratch::default();
        for color in [png::ColorType::Rgb, png::ColorType::Rgba] {
            let mut original = vec![];
            let raw: Vec<_> = (0..(37 * 61 * color.samples()))
                .map(|i| (i * 31 + i / 7) as u8)
                .collect();
            {
                let mut encoder = png::Encoder::new(&mut original, 37, 61);
                encoder.set_color(color);
                encoder.set_depth(png::BitDepth::Eight);
                encoder
                    .write_header()
                    .unwrap()
                    .write_image_data(&raw)
                    .unwrap();
            }
            let reader = png::Decoder::new(Cursor::new(&original))
                .read_info()
                .unwrap();
            let info = reader.info();
            let z = idat(&original, &mut Vec::new()).unwrap().to_vec();
            let rebuild = |z: &[u8]| {
                let mut bytes = original[..33].to_vec();
                chunk(b"IDAT", &[], &mut bytes);
                for part in z.chunks(37) {
                    chunk(b"IDAT", part, &mut bytes);
                }
                chunk(b"IEND", &[], &mut bytes);
                bytes
            };
            let mut out = vec![0; raw.len()];
            scratch.decode(&rebuild(&z), info, &mut out).unwrap();
            assert!(out == raw);
            let mut corrupt_crc = rebuild(&z);
            corrupt_crc[54] ^= 1;
            assert!(scratch.decode(&corrupt_crc, info, &mut out).is_none());
            let mut corrupt_adler = z.clone();
            *corrupt_adler.last_mut().unwrap() ^= 1;
            assert!(scratch
                .decode(&rebuild(&corrupt_adler), info, &mut out)
                .is_none());
            assert!(scratch
                .decode(&rebuild(&z[..z.len() - 5]), info, &mut out)
                .is_none());
            assert!(scratch
                .decode(&original[..original.len() - 1], info, &mut out)
                .is_none());
            out.fill(0);
            scratch.decode(&original, info, &mut out).unwrap();
            assert!(out == raw);
        }
    }
}

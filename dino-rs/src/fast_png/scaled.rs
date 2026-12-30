//! Stream non-interlaced PNG rows directly into the 256 px vertical
//! Lanczos3 pass. Only reconstructed filter history and the reduced
//! intermediate need to survive a chunk boundary.

use super::{idat, reconstruct_after, Scaled, Scratch};
use crate::profile;
use std::arch::x86_64::*;

const SIDE: usize = 256;
// Match the adaptive Lanczos3 radius (at most 96 source rows across),
// plus rounding at the edges, pair padding and previous-row history.
const HISTORY: usize = 104;
const DICTIONARY: usize = 32 * 1024;

#[derive(Default)]
pub(super) struct Scale {
    window: Vec<u8>,
    reduced: Vec<u8>,
    horizontal: std::collections::VecDeque<(usize, Horizontal)>,
    axes: std::collections::VecDeque<(usize, Axis)>,
}

/// Each i32 packs two signed i16 taps for VNNI. Match fast_image_resize's
/// fixed-point precision and clamp to a byte after each pass.
struct Axis {
    shift: i32,
    starts: Vec<usize>,
    indices: Vec<usize>,
    weights: Vec<i32>,
}

fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let z = x * std::f64::consts::PI;
        z.sin() / z
    }
}

impl Axis {
    fn new(size: usize) -> Self {
        let scale = size as f64 / SIDE as f64;
        let inv = 1. / scale;
        let mut weights = Vec::<f64>::new();
        let mut starts = vec![];
        let mut indices = vec![];
        for j in 0..SIDE {
            let center = (j as f64 + 0.5) * scale;
            let left = (center - 3. * scale).floor().max(0.) as usize;
            let end = ((center + 3. * scale).ceil() as usize).min(size);
            let mut start = left;
            let old = weights.len();
            let mut total = 0.;
            for k in left..end {
                let x = (k as f64 - (center - 0.5)) * inv;
                let coeff = if (-3.0..3.0).contains(&x) {
                    sinc(x) * sinc(x / 3.)
                } else {
                    0.
                };
                if coeff == 0. && k == start {
                    start += 1;
                    continue;
                }
                total += coeff;
                weights.push(coeff);
            }
            // Keep row pairs in bounds even for the bottom edge.
            if (weights.len() - old) % 2 == 1 {
                if end == size && start > 0 {
                    weights.insert(old, 0.);
                    start -= 1;
                } else {
                    weights.push(0.);
                }
            }
            starts.push(start);
            indices.push(old / 2);
            for f in &mut weights[old..] {
                *f /= total;
            }
        }
        indices.push(weights.len() / 2);
        let max = weights.iter().copied().fold(0., f64::max);
        let shift = (0..22)
            .find(|&s| (max * ((2u32 << s) as f64)).round() >= 32768.)
            .unwrap_or(21);
        let q = |f: f64| (f * ((1u32 << shift) as f64)).round() as i16 as u16 as u32;
        let weights = weights
            .chunks_exact(2)
            .map(|p| (q(p[0]) | (q(p[1]) << 16)) as i32)
            .collect();
        Self {
            shift,
            starts,
            indices,
            weights,
        }
    }
}

#[target_feature(enable = "avx512vnni,avx512bw")]
unsafe fn vertical(row: &mut [u8], src: &[u8], weights: &[i32], shift: i32) {
    let stride = row.len();
    debug_assert!(stride >= 64);
    debug_assert_eq!(src.len(), 2 * weights.len() * stride);
    let round = _mm512_set1_epi32(1 << (shift - 1));
    let count = _mm_cvtsi32_si128(shift);
    let mut x = 0;
    while x < stride {
        let (mut a, mut b, mut c, mut d) = (round, round, round, round);
        let mut p = src.as_ptr().add(x);
        for &pair in weights {
            let w = _mm512_set1_epi32(pair);
            let top = _mm512_loadu_si512(p.cast());
            let bottom = _mm512_loadu_si512(p.add(stride).cast());
            let lo = _mm512_unpacklo_epi8(top, bottom);
            let hi = _mm512_unpackhi_epi8(top, bottom);
            a = _mm512_dpwssd_epi32(a, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(lo)), w);
            b = _mm512_dpwssd_epi32(
                b,
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(lo)),
                w,
            );
            c = _mm512_dpwssd_epi32(c, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(hi)), w);
            d = _mm512_dpwssd_epi32(
                d,
                _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64::<1>(hi)),
                w,
            );
            p = p.wrapping_add(2 * stride);
        }
        let lo = _mm512_packs_epi32(_mm512_sra_epi32(a, count), _mm512_sra_epi32(c, count));
        let hi = _mm512_packs_epi32(_mm512_sra_epi32(b, count), _mm512_sra_epi32(d, count));
        let packed = _mm512_packus_epi16(lo, hi);
        let ord = _mm512_setr_epi32(0, 4, 1, 5, 8, 12, 9, 13, 2, 6, 3, 7, 10, 14, 11, 15);
        _mm512_storeu_si512(
            row.as_mut_ptr().add(x).cast(),
            _mm512_permutexvar_epi32(ord, packed),
        );
        // Overlap the last vector instead of reading into the next row.
        if x + 64 == stride {
            break;
        }
        x = (x + 64).min(stride - 64);
    }
}

impl Scratch {
    fn vertical_pass(&mut self, data: &[u8], info: &png::Info<'_>) -> Option<()> {
        let (w, h) = (info.width as usize, info.height as usize);
        let c = match info.color_type {
            png::ColorType::Rgb => 3,
            png::ColorType::Rgba => 4,
            _ => return None,
        };
        if !(257..=4096).contains(&w)
            || !(257..=4096).contains(&h)
            || info.bit_depth != png::BitDepth::Eight
            || info.animation_control.is_some()
            || info.interlaced
            || data.len() > 32 << 20
            || w * c * h > 32 << 20
            || !std::is_x86_feature_detected!("avx512vnni")
            || !std::is_x86_feature_detected!("avx512bw")
        {
            return None;
        }
        let stride = w * c;
        let timer = profile::now();
        let mut input = idat(data, &mut self.compressed)?;
        profile::add(timer, |t| &mut t.inflate);
        let inflater = self
            .inflater
            .get_or_insert_with(|| Box::new(sirocco::inflate::Decoder::new(sirocco::Format::Zlib)));
        inflater.reset();
        let idx = if let Some(i) = self.scale.axes.iter().position(|(k, _)| *k == h) {
            i
        } else {
            if self.scale.axes.len() == 8 {
                self.scale.axes.pop_back();
            }
            self.scale.axes.push_front((h, Axis::new(h)));
            0
        };
        let axis = &self.scale.axes[idx].1;
        // The first inflate starts at zero. Subsequent calls retain exactly
        // one DEFLATE dictionary followed by a whole number of PNG rows.
        let chunk = (128 * 1024usize).div_ceil(stride).next_multiple_of(4);
        let mut start = 0usize;
        let mut y = 0usize;
        let mut output = 0;
        let mut prefix = 0;
        self.scale.reduced.resize(SIDE * stride, 0);
        self.filtered.resize(DICTIONARY + chunk * (stride + 1), 0);
        self.scale.window.resize((chunk + HISTORY) * stride, 0);
        loop {
            let timer = profile::now();
            let n = prefix + chunk.min(h - y) * (stride + 1);
            let p = inflater
                .decompress(input, &mut self.filtered[..n], true)
                .ok()?;
            input = input.get(p.consumed..)?;
            if p.output.len() != n - prefix || !(p.full || p.done) {
                return None;
            }
            profile::add(timer, |s| &mut s.inflate);
            let timer = profile::now();
            let offset = (y - start) * stride;
            let rows = p.output.len() / (stride + 1);
            let (old, new) = self.scale.window.split_at_mut(offset);
            let prev = if y > 0 {
                old.get(offset.checked_sub(stride)?..)?
            } else {
                &[]
            };
            let pixels = new.get_mut(..rows * stride)?;
            if c == 3 {
                reconstruct_after::<3>(p.output, stride, pixels, prev)?;
            } else {
                reconstruct_after::<4>(p.output, stride, pixels, prev)?;
            }
            y += rows;
            profile::add(timer, |s| &mut s.filter);
            let timer = profile::now();
            while output < SIDE {
                let first = axis.starts[output];
                let taps = &axis.weights[axis.indices[output]..axis.indices[output + 1]];
                let end = first + 2 * taps.len();
                if end > y {
                    break;
                }
                let src = self
                    .scale
                    .window
                    .get((first.checked_sub(start)?) * stride..(end - start) * stride)?;
                // SAFETY: runtime detection above, stride >= 64, and the
                // checked slice contains two complete rows for every pair.
                unsafe {
                    vertical(
                        &mut self.scale.reduced[output * stride..(output + 1) * stride],
                        src,
                        taps,
                        axis.shift,
                    );
                }
                output += 1;
            }
            profile::add(timer, |s| &mut s.resize);
            if y == h {
                return (p.done && input.is_empty() && output == SIDE).then_some(());
            }
            if p.done || rows == 0 || output == SIDE {
                return None;
            }
            // Preserve filter history and any input needed by the next
            // output row. The final pair can start one row earlier at the edge.
            let keep = axis.starts[output].saturating_sub(2).min(y - 1);
            if keep < start || y - keep > HISTORY {
                return None;
            }
            self.scale
                .window
                .copy_within((keep - start) * stride..(y - start) * stride, 0);
            start = keep;
            if inflater.make_room(&mut self.filtered[..n]) == 0 {
                return None;
            }
            prefix = DICTIONARY;
        }
    }
}

#[repr(C, align(64))]
struct PairTable {
    tap: [i32; 16],
    index: [u8; 64],
}
struct Horizontal {
    shift: i32,
    run: Vec<(usize, usize, usize)>,
    taps: Vec<PairTable>,
}
impl Horizontal {
    fn new(w: usize) -> Option<Self> {
        let axis = Axis::new(w);
        let mut taps = vec![];
        let mut run = vec![];
        for i in (0..SIDE).step_by(4) {
            // Two 64-byte loads supply four adjacent output pixels. Reject a
            // plan if even one source pair would cross the 128-byte window.
            let first = (axis.starts[i..i + 4].iter().min()? * 3).min(w * 3 - 128);
            let pairs = (i..i + 4)
                .map(|j| axis.indices[j + 1] - axis.indices[j])
                .max()?;
            let off = taps.len();
            for k in 0..pairs {
                let mut tab = PairTable {
                    tap: [0; 16],
                    index: [0; 64],
                };
                for j in 0..4 {
                    let m = i + j;
                    let n = axis.indices[m] + k;
                    if n >= axis.indices[m + 1] {
                        continue;
                    }
                    let x = 3 * (axis.starts[m] + 2 * k) - first;
                    if x + 6 > 128 {
                        return None;
                    }
                    for c in 0..3 {
                        tab.tap[3 * j + c] = axis.weights[n];
                        let u = 2 * (3 * j + c);
                        tab.index[u] = (x + c) as u8;
                        tab.index[u + 1] = (x + c + 3) as u8;
                    }
                }
                taps.push(tab);
            }
            run.push((first, off, pairs));
        }
        Some(Self {
            shift: axis.shift,
            run,
            taps,
        })
    }
    #[target_feature(enable = "avx512vbmi,avx512vnni,avx512bw,avx512vl")]
    unsafe fn apply(&self, src: &[u8], stride: usize, dst: &mut [u8]) {
        let round = _mm512_set1_epi32(1 << (self.shift - 1));
        let count = _mm_cvtsi32_si128(self.shift);
        for (j, &(x, off, n)) in self.run.iter().enumerate() {
            let taps = &self.taps[off..off + n];
            for y in (0..SIDE).step_by(4) {
                let row = src.as_ptr().add(y * stride + x);
                let mut v = [round; 4];
                let mut a = [round; 4];
                let mut b = [round; 4];
                for i in 0..4 {
                    a[i] = _mm512_loadu_si512(row.add(stride * i).cast());
                    b[i] = _mm512_loadu_si512(row.add(stride * i + 64).cast());
                }
                for tab in taps {
                    let w = _mm512_load_si512(tab.tap.as_ptr().cast());
                    let idx = _mm512_load_si512(tab.index.as_ptr().cast());
                    for i in 0..4 {
                        let data = _mm512_permutex2var_epi8(a[i], idx, b[i]);
                        v[i] = _mm512_dpwssd_epi32(
                            v[i],
                            _mm512_cvtepu8_epi16(_mm512_castsi512_si256(data)),
                            w,
                        );
                    }
                }
                for (i, s) in v.iter().enumerate() {
                    let clipped =
                        _mm512_max_epi32(_mm512_sra_epi32(*s, count), _mm512_setzero_si512());
                    let packed = _mm512_cvtusepi32_epi8(clipped);
                    _mm_mask_storeu_epi8(
                        dst.as_mut_ptr().add((y + i) * SIDE * 3 + j * 12).cast(),
                        4095,
                        packed,
                    );
                }
            }
        }
    }
}

impl Scratch {
    pub(crate) fn scaled(&mut self, data: &[u8], info: &png::Info<'_>) -> Option<Scaled<'_>> {
        self.vertical_pass(data, info)?;
        if info.color_type == png::ColorType::Rgb {
            let timer = profile::now();
            let out = self.horizontal(info.width as usize);
            profile::add(timer, |t| &mut t.resize);
            if let Some(rgb) = out {
                return Some(Scaled::Rgb(rgb));
            }
        }
        Some(Scaled::Rows(&self.scale.reduced))
    }
    fn horizontal(&mut self, w: usize) -> Option<Vec<u8>> {
        if self.scale.reduced.len() != SIDE * w * 3
            || !(257..=1280).contains(&w)
            || !std::is_x86_feature_detected!("avx512vnni")
            || !std::is_x86_feature_detected!("avx512bw")
            || !std::is_x86_feature_detected!("avx512vbmi")
            || !std::is_x86_feature_detected!("avx512vl")
        {
            return None;
        }
        let idx = if let Some(i) = self.scale.horizontal.iter().position(|a| a.0 == w) {
            i
        } else {
            if self.scale.horizontal.len() == 6 {
                self.scale.horizontal.pop_back();
            }
            self.scale.horizontal.push_front((w, Horizontal::new(w)?));
            0
        };
        let mut dst = vec![0; SIDE * SIDE * 3];
        // SAFETY: each plan fixes the width and clamps its 128-byte reads
        // to one row. Each masked store writes four RGB pixels (12 bytes).
        // Both slices cover SIDE rows and all required CPU features are present.
        unsafe {
            self.scale.horizontal[idx]
                .1
                .apply(&self.scale.reduced, w * 3, &mut dst);
        }
        Some(dst)
    }
}

#[test]
fn streaming_passes_match_lanczos3() {
    if !std::is_x86_feature_detected!("avx512vnni") || !std::is_x86_feature_detected!("avx512bw") {
        return;
    }
    use fast_image_resize::{
        images::{Image, ImageRef},
        FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer,
    };
    let mut scratch = Scratch::default();
    let mut s = 16777103u32;
    for (w, h) in [
        (257, 260),
        (515, 857),
        (1043, 259),
        (3001, 511),
        (320, 289),
        (512, 512),
        (832, 1216),
        (1024, 1024),
        (1536, 816),
        (2048, 340),
        (512, 4096),
    ] {
        for c in [3, 4] {
            let raw: Vec<u8> = (0..w * h * c)
                .map(|_| {
                    s ^= s << 13;
                    s ^= s >> 17;
                    s ^= s << 5;
                    s as u8
                })
                .collect();
            let mut buf = Vec::new();
            let mut enc = png::Encoder::new(&mut buf, w, h);
            enc.set_color(if c == 3 {
                png::ColorType::Rgb
            } else {
                png::ColorType::Rgba
            });
            enc.write_header().unwrap().write_image_data(&raw).unwrap();
            let dec = png::Decoder::new(std::io::Cursor::new(&buf))
                .read_info()
                .unwrap();
            scratch.vertical_pass(&buf, dec.info()).unwrap();
            let scaled = &scratch.scale.reduced[..];
            let ty = if c == 3 {
                PixelType::U8x3
            } else {
                PixelType::U8x4
            };
            let mut want = Image::new(w, 256, ty);
            let opts = ResizeOptions::new()
                .resize_alg(ResizeAlg::Convolution(FilterType::Lanczos3))
                .use_alpha(false);
            Resizer::new()
                .resize(
                    &ImageRef::new(w, h, &raw, ty).unwrap(),
                    &mut want,
                    Some(&opts),
                )
                .unwrap();
            assert!(want.buffer() == scaled, "{w} {h} {c}");
            if c == 3 {
                let result = scratch.horizontal(w as usize);
                if w == 512
                    && std::is_x86_feature_detected!("avx512vbmi")
                    && std::is_x86_feature_detected!("avx512vl")
                {
                    assert!(result.is_some());
                }
                if let Some(actual) = result {
                    let mut dst = Image::new(256, 256, ty);
                    Resizer::new()
                        .resize(
                            &ImageRef::new(w, h, &raw, ty).unwrap(),
                            &mut dst,
                            Some(&opts),
                        )
                        .unwrap();
                    assert!(dst.buffer() == actual, "hor {w} {h}");
                }
            }
        }
    }
}

#[test]
fn malformed_stream_rejected_before_reuse() {
    if !std::is_x86_feature_detected!("avx512vnni") || !std::is_x86_feature_detected!("avx512bw") {
        return;
    }
    use super::stream_tests::chunk;
    let mut scratch = Scratch::default();
    let mut original = vec![];
    let mut enc = png::Encoder::new(&mut original, 513, 787);
    enc.set_color(png::ColorType::Rgb);
    enc.set_filter(png::Filter::Paeth);
    let raw: Vec<u8> = (0..513 * 787 * 3)
        .map(|i| (i * 23 + i / 137) as u8)
        .collect();
    enc.write_header().unwrap().write_image_data(&raw).unwrap();
    let reader = png::Decoder::new(std::io::Cursor::new(&original))
        .read_info()
        .unwrap();
    let rebuild = |z: &[u8]| {
        let mut bytes = original[..33].to_vec();
        for part in z.chunks(151) {
            chunk(b"IDAT", part, &mut bytes);
        }
        chunk(b"IEND", &[], &mut bytes);
        bytes
    };
    let z = idat(&original, &mut Vec::new()).unwrap().to_vec();
    let info = reader.info();
    let mut damaged = rebuild(&z);
    damaged[48] ^= 1;
    assert!(scratch.scaled(&damaged, info).is_none());
    let mut adler = z.clone();
    *adler.last_mut().unwrap() ^= 1;
    assert!(scratch.scaled(&rebuild(&adler), info).is_none());
    assert!(scratch.scaled(&rebuild(&z[..z.len() - 6]), info).is_none());
    let mut extra = z.clone();
    extra.extend_from_slice(&[0, 0]);
    assert!(scratch.scaled(&rebuild(&extra), info).is_none());
    scratch.vertical_pass(&rebuild(&z), info).unwrap();
    let valid = scratch.scale.reduced.clone();
    scratch.vertical_pass(&original, info).unwrap();
    assert!(valid == scratch.scale.reduced);
}

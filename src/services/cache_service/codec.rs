//! Compact, independently decodable vectors. FP32 never goes through floating
//! point arithmetic. FP16 and INT8 are explicitly selected storage formats.
use super::Precision;
use crate::dinov3::l2_normalize;
use half::f16;
use sirocco::{
    Format,
    deflate::{Encoder, Flush, Level},
};

const RAW: u8 = 0;
const PACKED: u8 = 1;
const DEFLATE: u8 = 2;
pub(super) const MAX_DIM: usize = 1 << 20;

pub(super) struct Codec {
    encoder: Encoder<Box<[u16]>>,
}
impl Default for Codec {
    fn default() -> Self {
        Self {
            encoder: Encoder::new(Format::Deflate, Level::BEST),
        }
    }
}

impl Codec {
    pub fn encode(&mut self, mode: Precision, v: &[f32]) -> Result<Vec<u8>, String> {
        if v.is_empty() || v.len() > MAX_DIM {
            return Err("Invalid feature dimension".into());
        }
        let mut raw = Vec::with_capacity(v.len() * mode.bytes() + 4);
        match mode {
            Precision::Fp32 => {
                for x in v {
                    raw.extend_from_slice(&x.to_le_bytes());
                }
            }
            Precision::Fp16 => {
                for &x in v {
                    let h = f16::from_f32(x);
                    if !h.is_finite() {
                        return Err("Feature outside FP16 range".into());
                    }
                    raw.extend_from_slice(&h.to_le_bytes());
                }
            }
            Precision::Int8 => {
                if !v.iter().all(|x| x.is_finite()) {
                    return Err("Non-finite feature".into());
                }
                let peak = v.iter().fold(0f32, |m, x| m.max(x.abs()));
                let scale = if peak == 0. { 1. } else { peak / 127. };
                if scale == 0. {
                    return Err("Feature outside INT8 range".into());
                }
                raw.extend_from_slice(&scale.to_le_bytes());
                raw.extend(
                    v.iter()
                        .map(|x| (x / scale).round().clamp(-127., 127.) as i8 as u8),
                );
            }
        }
        // Select the shortest representation per row. Repeated or sparse
        // vectors can compress better with DEFLATE than with exponent codes.
        let mut compressed = vec![0; raw.len()];
        self.encoder.reset();
        let p = self.encoder.compress(&raw, &mut compressed, Flush::Finish);
        let packed = pack(mode, &raw);
        let (mut tag, mut data) = (RAW, raw.as_slice());
        if packed.len() < data.len() {
            tag = PACKED;
            data = &packed;
        }
        if p.done && p.output.len() < data.len() {
            tag = DEFLATE;
            data = p.output;
        }
        let mut out = Vec::with_capacity(data.len() + 5);
        out.push(tag);
        out.extend_from_slice(data);
        let crc = checksum(mode, v.len(), &out);
        out.extend_from_slice(&crc.to_le_bytes());
        Ok(out)
    }
}

fn checksum(mode: Precision, n: usize, bytes: &[u8]) -> u32 {
    let mut hash = crc32fast::Hasher::new();
    hash.update(&[mode as u8]);
    hash.update(&(n as u32).to_le_bytes());
    hash.update(bytes);
    hash.finalize()
}

pub(super) fn decode(mode: Precision, n: usize, blob: &[u8]) -> Option<Vec<f32>> {
    if !(1..=MAX_DIM).contains(&n) || blob.len() < 6 {
        return None;
    }
    let (record, crc) = blob.split_at(blob.len() - 4);
    if checksum(mode, n, record).to_le_bytes() != crc {
        return None;
    }
    let (&tag, body) = record.split_first()?;
    let len = n * mode.bytes() + if mode == Precision::Int8 { 4 } else { 0 };
    if body.len() > len {
        return None;
    }
    let buf;
    let raw = match tag {
        RAW => body,
        DEFLATE => {
            buf = sirocco::decompress(Format::Deflate, body, len).ok()?;
            &buf
        }
        PACKED => {
            buf = unpack(mode, n, body)?;
            &buf
        }
        _ => return None,
    };
    if raw.len() != len {
        return None;
    }
    let mut v: Vec<f32> = match mode {
        Precision::Fp32 => {
            return Some(
                raw.chunks_exact(4)
                    .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                    .collect(),
            );
        }
        Precision::Fp16 => raw
            .chunks_exact(2)
            .map(|b| f16::from_le_bytes(b.try_into().unwrap()).to_f32())
            .collect(),
        Precision::Int8 => {
            let scale = f32::from_le_bytes(raw[..4].try_into().unwrap());
            if !scale.is_finite() || scale <= 0. {
                return None;
            }
            raw[4..].iter().map(|&b| b as i8 as f32 * scale).collect()
        }
    };
    if !v.iter().all(|x| x.is_finite()) {
        return None;
    }
    l2_normalize(&mut v);
    Some(v)
}

// Unit vectors have tightly clustered exponents. Rank them per vector
// so pooled and full-token descriptors can have different distributions.
// Keep every sign and mantissa bit. The top three exponents use two bits,
// then unary codes grow by one bit per rank. Eight ones escape to a literal.
fn layout(mode: Precision) -> (u32, u32) {
    match mode {
        Precision::Fp32 => (23, 8),
        Precision::Fp16 => (10, 5),
        Precision::Int8 => unreachable!(),
    }
}

fn pack_float(mode: Precision, raw: &[u8], mut put: impl FnMut(u32, u32)) {
    let (mant, exp) = layout(mode);
    let words = raw.chunks_exact(mode.bytes()).map(|chunk| {
        let mut word = [0; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        u32::from_le_bytes(word)
    });
    let exponent = |word: u32| (word >> mant) & ((1 << exp) - 1);
    let mut freq = [0usize; 256];
    for word in words.clone() {
        freq[exponent(word) as usize] += 1;
    }
    let mut order: [u8; 256] = std::array::from_fn(|i| i as u8);
    order[..1 << exp].sort_unstable_by_key(|&i| std::cmp::Reverse(freq[i as usize]));
    let mut rank = [9u32; 256];
    for (i, &e) in order[..9].iter().enumerate() {
        put(e as u32, exp);
        rank[e as usize] = i as u32;
    }
    for word in words {
        let exponent = exponent(word);
        let sign = word >> (mant + exp);
        let payload = (word & ((1 << mant) - 1)) | (sign << mant);
        put(payload, mant + 1);
        match rank[exponent as usize] {
            r @ 0..=2 => put(r, 2),
            r @ 3..=8 => put((1 << (r - 1)) - 1, r),
            _ => put(255 | (exponent << 8), 8 + exp),
        }
    }
}

// Rice coding is lossless relative to the quantized bytes. Keep the
// scale verbatim and choose the shortest code for this row's magnitudes.
fn pack_int8(raw: &[u8], mut put: impl FnMut(u32, u32)) {
    let values = raw[4..]
        .iter()
        .map(|&b| ((b << 1) ^ ((b as i8 >> 7) as u8)) as u32);
    let k = (3u32..=6)
        .min_by_key(|&k| values.clone().map(|v| (v >> k) + k + 1).sum::<u32>())
        .unwrap();
    put(u32::from_le_bytes(raw[..4].try_into().unwrap()), 32);
    put(k - 3, 2);
    for v in values {
        let q = v >> k;
        put((1 << q) - 1, q + 1);
        put(v & ((1 << k) - 1), k);
    }
}

fn pack(mode: Precision, raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(raw.len());
    let (mut bits, mut used) = (0u64, 0u32);
    let put = |code: u32, len: u32| {
        bits |= u64::from(code) << used;
        used += len;
        while used >= 8 {
            out.push(bits as u8);
            bits >>= 8;
            used -= 8;
        }
    };
    match mode {
        Precision::Int8 => pack_int8(raw, put),
        _ => pack_float(mode, raw, put),
    }
    if used > 0 {
        out.push(bits as u8);
    }
    out
}

fn unpack(mode: Precision, n: usize, src: &[u8]) -> Option<Vec<u8>> {
    let mut bytes = src.iter();
    let (mut bits, mut used) = (0u64, 0u32);
    let mut take = |count: u32| -> Option<u32> {
        while used < count {
            bits |= u64::from(*bytes.next()?) << used;
            used += 8;
        }
        let v = (bits & ((1u64 << count) - 1)) as u32;
        bits >>= count;
        used -= count;
        Some(v)
    };
    let mut out = Vec::with_capacity(n * mode.bytes() + 4);
    if mode == Precision::Int8 {
        out.extend_from_slice(&take(32)?.to_le_bytes());
        let k = take(2)? + 3;
        for _ in 0..n {
            let mut q = 0;
            while take(1)? != 0 {
                q += 1;
                if q > (255 >> k) {
                    return None;
                }
            }
            let v = ((q << k) | take(k)?) as u8;
            out.push((v >> 1) ^ (0u8.wrapping_sub(v & 1)));
        }
        return (bits == 0 && bytes.len() == 0).then_some(out);
    }
    let (mant, exp) = layout(mode);
    let mut order = [0u32; 9];
    for e in &mut order {
        *e = take(exp)?;
    }
    for _ in 0..n {
        let payload = take(mant + 1)?;
        let exponent = match take(2)? {
            rank @ 0..=2 => order[rank as usize],
            _ => {
                let mut k = 2;
                while k < 8 && take(1)? != 0 {
                    k += 1;
                }
                if k == 8 { take(exp)? } else { order[k + 1] }
            }
        };
        let word = (payload & ((1 << mant) - 1))
            | (exponent << mant)
            | ((payload >> mant) << (exp + mant));
        out.extend_from_slice(&word.to_le_bytes()[..mode.bytes()]);
    }
    (bits == 0 && bytes.len() == 0).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_payload_preserves_all_bit_patterns() {
        for mode in [Precision::Fp16, Precision::Fp32, Precision::Int8] {
            let raw: Vec<u8> = match mode {
                Precision::Fp16 => (0..=u16::MAX).flat_map(u16::to_le_bytes).collect(),
                Precision::Fp32 => (0..512u32)
                    .map(|i| (i << 23) | (i * 9937))
                    .flat_map(u32::to_le_bytes)
                    .collect(),
                Precision::Int8 => (0..=255u8)
                    .chain(std::iter::repeat_n(0, 4096))
                    .chain(0..=255u8)
                    .collect(),
            };
            let n = if mode == Precision::Int8 {
                raw.len() - 4
            } else {
                raw.len() / mode.bytes()
            };
            let data = pack(mode, &raw);
            assert_eq!(unpack(mode, n, &data).unwrap(), raw);
            assert!(unpack(mode, n, &data[..data.len() - 1]).is_none());
        }
    }
}

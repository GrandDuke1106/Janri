use anyhow::{Context, Result, bail};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use flate2::Compression;
use flate2::read::GzDecoder;
use flate2::write::GzEncoder;
use janri_nn::{JanriWeights, SafetensorsDtype, keep_tensor_fp32_in_bf16_safetensors};
use rayon::prelude::*;
use std::io::{Cursor, Read, Write};

pub(super) const XOR_DELTA_MAGIC: [u8; 8] = *b"JRXD\x01\x00\x00\x00";
pub(super) const ZZ16_DELTA_MAGIC: [u8; 8] = *b"JRZD\x02\x00\x00\x00";

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256 {
    const fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress_block(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let j = i * 4;
            *slot = u32::from_be_bytes([block[j], block[j + 1], block[j + 2], block[j + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                Self::compress_block(&mut self.state, &self.buf);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().expect("64-byte slice");
            Self::compress_block(&mut self.state, block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            Self::compress_block(&mut self.state, &self.buf);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        Self::compress_block(&mut self.state, &self.buf);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write as _;
            let _ = write!(out, "{word:08x}");
        }
        out
    }
}

/// Compute lowercase 64-character `SHA-256` hex digest of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize_hex()
}

/// Compute parallel deterministic `SHA-256` content hash of [`JanriWeights`] (across tensor metadata + IEEE-754 bits).
pub fn hash_janri_weights(weights: &JanriWeights, wire_dtype: SafetensorsDtype) -> String {
    let per_tensor: Vec<[u8; 32]> = weights
        .tensors
        .par_iter()
        .map(|pt| {
            let mut h = Sha256::new();
            h.update(pt.name.as_bytes());
            for &d in &pt.shape {
                h.update(&(d as u64).to_le_bytes());
            }
            match wire_dtype {
                SafetensorsDtype::F32 => {
                    for &v in &pt.data {
                        h.update(&v.to_le_bytes());
                    }
                }
                SafetensorsDtype::BF16 => {
                    if keep_tensor_fp32_in_bf16_safetensors(&pt.name, &pt.shape) {
                        for &v in &pt.data {
                            h.update(&v.to_le_bytes());
                        }
                    } else {
                        for &v in &pt.data {
                            let bits = half::bf16::from_f32(v).to_bits();
                            h.update(&bits.to_le_bytes());
                        }
                    }
                }
            }
            let hex = h.finalize_hex();
            let mut raw = [0u8; 32];
            for i in 0..32 {
                raw[i] = u8::from_str_radix(&hex[i * 2..i * 2 + 2], 16).unwrap_or(0);
            }
            raw
        })
        .collect();

    let mut root = Sha256::new();
    root.update(weights.config.generation.as_str().as_bytes());
    root.update(&weights.config.v2_arch_version.to_le_bytes());
    root.update(&[u8::from(weights.config.has_oracle_critic)]);
    if weights.config.num_players != 4 {
        root.update(&[weights.config.num_players]);
    }
    root.update(&[match wire_dtype {
        SafetensorsDtype::F32 => 32,
        SafetensorsDtype::BF16 => 16,
    }]);
    for digest in &per_tensor {
        root.update(digest);
    }
    root.finalize_hex()
}

// ============================================================================
// Gzip Helpers & Lossless Safetensors Delta Encoding
// ============================================================================

pub(super) fn gzip_compress_fast(raw: &[u8]) -> Result<Vec<u8>> {
    let mut enc = GzEncoder::new(Vec::with_capacity(raw.len() / 2 + 64), Compression::fast());
    enc.write_all(raw)?;
    Ok(enc.finish()?)
}

pub(super) fn gzip_compress_default(raw: &[u8]) -> Result<Vec<u8>> {
    let mut enc = GzEncoder::new(
        Vec::with_capacity(raw.len() / 4 + 64),
        Compression::default(),
    );
    enc.write_all(raw)?;
    Ok(enc.finish()?)
}

pub(super) fn gzip_decompress(compressed: &[u8]) -> Result<Vec<u8>> {
    let mut dec = GzDecoder::new(compressed);
    let mut out = Vec::new();
    dec.read_to_end(&mut out)?;
    Ok(out)
}

/// Split a serialized `.safetensors` byte buffer into `(header_with_8b_len_prefix, tensor_data_section)`.
pub fn split_safetensors_header_and_data(bytes: &[u8]) -> Result<(&[u8], &[u8])> {
    if bytes.len() < 8 {
        bail!(
            "safetensors buffer too short ({} bytes < 8-byte header length)",
            bytes.len()
        );
    }
    let header_len_u64 = u64::from_le_bytes(bytes[..8].try_into().expect("8-byte slice"));
    let header_len = usize::try_from(header_len_u64).context("safetensors header_len overflow")?;
    let header_end = 8usize
        .checked_add(header_len)
        .context("safetensors header_end overflow")?;
    if header_end > bytes.len() {
        bail!(
            "safetensors header_end ({header_end}) exceeds buffer len ({})",
            bytes.len()
        );
    }
    Ok((&bytes[..header_end], &bytes[header_end..]))
}

/// Encode a lossless 16-bit High/Low Byte-Plane `XOR` delta from `base_bytes` to `new_bytes`
/// (tolerating arbitrary `HashMap` JSON metadata key reordering in the `.safetensors` header)
/// and compress it with `flate2::Compression::default()` (Level 6).
pub fn encode_safetensors_xor_delta_gz(
    base_key: &str,
    base_bytes: &[u8],
    new_bytes: &[u8],
) -> Result<Vec<u8>> {
    let (_base_hdr, base_data) = split_safetensors_header_and_data(base_bytes)?;
    let (new_hdr, new_data) = split_safetensors_header_and_data(new_bytes)?;
    if base_data.len() != new_data.len() {
        bail!(
            "safetensors tensor data section length mismatch: base={} vs new={}",
            base_data.len(),
            new_data.len()
        );
    }
    if !new_data.len().is_multiple_of(2) {
        bail!(
            "safetensors tensor data length ({}) is not 16-bit aligned",
            new_data.len()
        );
    }

    let target_sha256 = sha256_hex(new_bytes);
    let base_key_bytes = base_key.as_bytes();
    let half_n = new_data.len() / 2;

    let mut raw = Vec::with_capacity(
        8 + 2 + base_key_bytes.len() + 64 + 8 + new_hdr.len() + 8 + new_data.len(),
    );
    raw.extend_from_slice(&ZZ16_DELTA_MAGIC);
    raw.write_u16::<LittleEndian>(base_key_bytes.len() as u16)?;
    raw.extend_from_slice(base_key_bytes);
    raw.extend_from_slice(target_sha256.as_bytes());
    raw.write_u64::<LittleEndian>(new_hdr.len() as u64)?;
    raw.extend_from_slice(new_hdr);
    raw.write_u64::<LittleEndian>(new_data.len() as u64)?;

    // ZigZag-encoded `u16::wrapping_sub` High/Low Byte-Plane split:
    // Eliminates power-of-2 mantissa carry avalanches (`0x3F -> 0x40` is `d = +1 -> zz = 2` instead of `0x7F`!)
    // AND maps both positive and negative small RL updates (`|d| <= 127` ULPs) to `hi_byte == 0x00`.
    for (nb, bb) in new_data
        .as_chunks::<2>()
        .0
        .iter()
        .zip(base_data.as_chunks::<2>().0.iter())
    {
        let d = u16::from_le_bytes(*nb).wrapping_sub(u16::from_le_bytes(*bb)) as i16;
        let zz = ((d << 1) ^ (d >> 15)) as u16;
        raw.push((zz >> 8) as u8);
    }
    debug_assert_eq!(
        raw.len(),
        8 + 2 + base_key_bytes.len() + 64 + 8 + new_hdr.len() + 8 + half_n
    );
    for (nb, bb) in new_data
        .as_chunks::<2>()
        .0
        .iter()
        .zip(base_data.as_chunks::<2>().0.iter())
    {
        let d = u16::from_le_bytes(*nb).wrapping_sub(u16::from_le_bytes(*bb)) as i16;
        let zz = ((d << 1) ^ (d >> 15)) as u16;
        raw.push((zz & 0xFF) as u8);
    }

    gzip_compress_default(&raw)
}

/// Reconstruct bit-exact `.safetensors` bytes from a `flate2`-compressed High/Low Byte-Plane
/// `ZigZag-u16` (or legacy `XOR`) delta stream, verifying full-file `SHA-256` integrity before returning.
pub fn decode_safetensors_xor_delta_gz<'a, F>(
    compressed_gz: &[u8],
    lookup_base: F,
) -> Result<Vec<u8>>
where
    F: FnOnce(&str) -> Option<&'a [u8]>,
{
    let raw = gzip_decompress(compressed_gz)?;
    if raw.len() < 8 {
        bail!("truncated delta magic header");
    }
    let is_zz16 = raw[..8] == ZZ16_DELTA_MAGIC;
    let is_xor_v1 = raw[..8] == XOR_DELTA_MAGIC;
    if !is_zz16 && !is_xor_v1 {
        bail!("invalid delta magic header");
    }
    let mut cur = Cursor::new(raw.as_slice());
    cur.set_position(8);

    let base_key_len = cur.read_u16::<LittleEndian>()? as usize;
    let pos = cur.position() as usize;
    if pos + base_key_len + 64 + 8 > raw.len() {
        bail!("truncated XOR delta metadata header");
    }
    let base_key = std::str::from_utf8(&raw[pos..pos + base_key_len])
        .context("invalid UTF-8 base_key in XOR delta")?;
    let sha_start = pos + base_key_len;
    let expected_sha256 = std::str::from_utf8(&raw[sha_start..sha_start + 64])
        .context("invalid UTF-8 target_sha256 in XOR delta")?;
    cur.set_position((sha_start + 64) as u64);

    let new_hdr_len = cur.read_u64::<LittleEndian>()? as usize;
    let hdr_pos = cur.position() as usize;
    if hdr_pos + new_hdr_len + 8 > raw.len() {
        bail!("truncated new safetensors header in XOR delta");
    }
    let new_hdr = &raw[hdr_pos..hdr_pos + new_hdr_len];
    cur.set_position((hdr_pos + new_hdr_len) as u64);

    let data_len = cur.read_u64::<LittleEndian>()? as usize;
    if !data_len.is_multiple_of(2) {
        bail!("XOR delta data_len ({data_len}) is not 16-bit aligned");
    }
    let planes_pos = cur.position() as usize;
    if planes_pos + data_len != raw.len() {
        bail!(
            "XOR delta payload size mismatch: expected {} bytes of planes, got {}",
            data_len,
            raw.len().saturating_sub(planes_pos)
        );
    }

    let base_bytes = lookup_base(base_key).with_context(|| {
        format!("missing local base safetensors '{base_key}' required to reconstruct XOR delta")
    })?;
    let (_base_hdr, base_data) = split_safetensors_header_and_data(base_bytes)?;
    if base_data.len() != data_len {
        bail!(
            "base safetensors data length ({}) != delta data_len ({data_len})",
            base_data.len()
        );
    }

    let half_n = data_len / 2;
    let hi_plane = &raw[planes_pos..planes_pos + half_n];
    let lo_plane = &raw[planes_pos + half_n..planes_pos + data_len];

    let mut out = Vec::with_capacity(new_hdr_len + data_len);
    out.extend_from_slice(new_hdr);
    if is_zz16 {
        for ((bb, &hi_b), &lo_b) in base_data
            .as_chunks::<2>()
            .0
            .iter()
            .zip(hi_plane.iter())
            .zip(lo_plane.iter())
        {
            let zz = u16::from_le_bytes([lo_b, hi_b]);
            let d = ((zz >> 1) as i16) ^ (-((zz & 1) as i16));
            let rec = u16::from_le_bytes(*bb).wrapping_add(d as u16);
            out.extend_from_slice(&rec.to_le_bytes());
        }
    } else {
        for ((bb, &hi_xor), &lo_xor) in base_data
            .as_chunks::<2>()
            .0
            .iter()
            .zip(hi_plane.iter())
            .zip(lo_plane.iter())
        {
            out.push(bb[0] ^ lo_xor);
            out.push(bb[1] ^ hi_xor);
        }
    }

    let actual_sha256 = sha256_hex(&out);
    if actual_sha256 != expected_sha256 {
        bail!(
            "delta reconstructed SHA-256 mismatch: got {actual_sha256}, expected {expected_sha256}"
        );
    }
    Ok(out)
}


use std::collections::{HashMap, VecDeque};
use std::io::Cursor;
use std::sync::{Arc, Mutex};

use image::{DynamicImage, ImageDecoder, ImageReader};
use serde::{Deserialize, Serialize};

use crate::error::{Result, VegaError};
use crate::gguf::{GgufFile, GgufValue};
use crate::ids::ImageHash;

/// Default minimum image token budget (`8` merged `2x2` tokens).
pub const DEFAULT_VISION_MIN_TOKENS: u32 = 8;
/// Default maximum image token budget (`1024` merged `2x2` tokens, matching production serving).
pub const DEFAULT_VISION_MAX_TOKENS: u32 = 1024;
/// Maximum raw decoded image byte payload accepted by default (`32 MiB`).
pub const MAX_IMAGE_PAYLOAD_BYTES: usize = 32 * 1024 * 1024;
/// Maximum input pixel count allowed before resize (`64 MP`, guards against decompression bombs).
pub const MAX_IMAGE_PIXELS: u64 = 64 * 1024 * 1024;

/// Fixed-point fractional bits matching Pillow's `ImagingResample` (`32 - 8 - 2 = 22`).
const BICUBIC_PRECISION_BITS: i32 = 22;

/// Parsed Qwen3-VL / `qwen3vl_merger` vision tower geometry from `mmproj-*.gguf`.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VitGeometry {
    pub layers: u32,
    pub width: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub ffn: u32,
    pub patch: u32,
    pub merge: u32,
    pub image_size: u32,
    pub pos_grid: u32,
    pub merger_hidden: u32,
    pub out_dim: u32,
    pub eps: f32,
    pub rope_theta: f32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub patch_taps: u32,
}

impl Default for VitGeometry {
    fn default() -> Self {
        Self {
            layers: 27,
            width: 1152,
            heads: 16,
            head_dim: 72,
            ffn: 4304,
            patch: 16,
            merge: 2,
            image_size: 768,
            pos_grid: 48,
            merger_hidden: 4608,
            out_dim: 2560,
            eps: 1e-6,
            rope_theta: 10_000.0,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            patch_taps: 2,
        }
    }
}

impl VitGeometry {
    /// Spatial pixel alignment multiple (`patch * merge`, e.g. `16 * 2 = 32`).
    #[inline]
    pub const fn align(&self) -> u32 {
        self.patch * self.merge
    }

    /// Number of input pixels per merged vision token (`align * align`, e.g. `1024`).
    #[inline]
    pub const fn patch_area(&self) -> u32 {
        let a = self.align();
        a * a
    }

    /// Parse and validate vision tower geometry from an `mmproj-*.gguf` header.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let get_u32 = |key: &str, default: u32| -> u32 {
            gguf.metadata
                .get(key)
                .and_then(GgufValue::as_u64)
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(default)
        };
        let get_f32 = |key: &str, default: f32| -> f32 {
            gguf.metadata
                .get(key)
                .and_then(GgufValue::as_f32)
                .unwrap_or(default)
        };
        let get_f32x3 = |key: &str, default: [f32; 3]| -> [f32; 3] {
            if let Some(GgufValue::Array(arr)) = gguf.metadata.get(key) {
                if arr.len() >= 3 {
                    let a = arr[0].as_f32().unwrap_or(default[0]);
                    let b = arr[1].as_f32().unwrap_or(default[1]);
                    let c = arr[2].as_f32().unwrap_or(default[2]);
                    return [a, b, c];
                }
            }
            default
        };

        let layers = get_u32("clip.vision.block_count", 27);
        let width = get_u32("clip.vision.embedding_length", 1152);
        let heads = get_u32("clip.vision.attention.head_count", 16);
        let ffn = get_u32("clip.vision.feed_forward_length", 4304);
        let patch = get_u32("clip.vision.patch_size", 16);
        let merge = get_u32("clip.vision.spatial_merge_size", 2);
        let image_size = get_u32("clip.vision.image_size", 768);
        let out_dim = get_u32("clip.vision.projection_dim", 2560);
        let eps = get_f32("clip.vision.attention.layer_norm_epsilon", 1e-6);
        let rope_theta = get_f32("clip.vision.rope.freq_base", 10_000.0);
        let mean = get_f32x3("clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let std = get_f32x3("clip.vision.image_std", [0.5, 0.5, 0.5]);

        if layers == 0 || width == 0 || heads == 0 || width % heads != 0 || patch == 0 || merge != 2
        {
            return Err(VegaError::InvalidLayout(format!(
                "unsupported mmproj geometry: layers={layers} width={width} heads={heads} patch={patch} merge={merge}"
            )));
        }
        let head_dim = width / heads;
        if head_dim % 4 != 0 || head_dim > 128 {
            return Err(VegaError::InvalidLayout(format!(
                "unsupported vision head_dim={head_dim} (must be multiple of 4 and <= 128)"
            )));
        }
        let pos_grid = if let Some(t) = gguf.tensors.get("v.position_embd.weight") {
            let rows = t.dims.get(1).copied().unwrap_or(0) as u32;
            let g = (rows as f64).sqrt().round() as u32;
            if g * g != rows || g == 0 {
                return Err(VegaError::InvalidLayout(format!(
                    "v.position_embd.weight rows={rows} is not a square grid"
                )));
            }
            g
        } else {
            image_size / patch
        };
        let merger_hidden = gguf
            .tensors
            .get("mm.0.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|d| d as u32)
            .unwrap_or(width * merge * merge);
        let patch_taps = if gguf.tensors.contains_key("v.patch_embd.weight.1") {
            2
        } else {
            1
        };

        Ok(Self {
            layers,
            width,
            heads,
            head_dim,
            ffn,
            patch,
            merge,
            image_size,
            pos_grid,
            merger_hidden,
            out_dim,
            eps,
            rope_theta,
            mean,
            std,
            patch_taps,
        })
    }
}

/// Resized, padded, normalized CHW FP32 image ready for the GPU/CPU vision tower.
#[derive(Clone, Debug)]
pub struct PreparedImage {
    /// Aligned pixel width (`nx * align`).
    pub width: u32,
    /// Aligned pixel height (`ny * align`).
    pub height: u32,
    /// Merged vision grid width (`width / (patch * merge)`).
    pub nx: u32,
    /// Merged vision grid height (`height / (patch * merge)`).
    pub ny: u32,
    /// Content hash of the original raw image bytes.
    pub hash: ImageHash,
    /// Planar CHW FP32 pixels `[3, height, width]`, normalized `(px / 255.0 - mean[c]) / std[c]`.
    pub chw_f32: Vec<f32>,
}

impl PreparedImage {
    #[inline]
    pub const fn n_tokens(&self) -> usize {
        (self.nx as usize) * (self.ny as usize)
    }
}

/// Encoded vision token embeddings for one image (`[nx * ny, out_dim]` FP32).
#[derive(Clone, Debug)]
pub struct EncodedImage {
    pub nx: u32,
    pub ny: u32,
    pub out_dim: u32,
    pub hash: ImageHash,
    pub embeddings: Arc<Vec<f32>>,
}

impl EncodedImage {
    #[inline]
    pub const fn n_tokens(&self) -> usize {
        (self.nx as usize) * (self.ny as usize)
    }
}

/// Lightweight per-image grid placement kept on `Sequence` and `DecodeSeqInput` for `O(1)`
/// exact Interleaved M-RoPE (`(pos_t, pos_h, pos_w)`) computation across prefill & decode.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageSpanMeta {
    /// Starting logical token index of the first `<|image_pad|>` token of this image.
    pub token_offset: usize,
    /// Merged grid width (`nx`).
    pub nx: u32,
    /// Merged grid height (`ny`).
    pub ny: u32,
}

impl ImageSpanMeta {
    #[inline]
    pub const fn token_len(self) -> usize {
        (self.nx as usize) * (self.ny as usize)
    }

    /// Rotary position advance after this image (`max(nx, ny)`).
    #[inline]
    pub const fn mrope_advance(self) -> usize {
        let a = self.nx as usize;
        let b = self.ny as usize;
        if a > b { a } else { b }
    }

    /// Cumulative rotary-position compression (`nx * ny - max(nx, ny)`) for tokens after this image.
    #[inline]
    pub const fn mrope_delta(self) -> usize {
        self.token_len().saturating_sub(self.mrope_advance())
    }
}

/// Full multimodal image span carrying both exact placement and FP32 vision embeddings for prefill.
#[derive(Clone, Debug)]
pub struct ImageSpanEmbed {
    pub meta: ImageSpanMeta,
    pub out_dim: u32,
    pub hash: ImageHash,
    pub embeddings: Arc<Vec<f32>>,
}

/// Compute the exact Qwen3-VL / Qwen3.8 Interleaved M-RoPE triple `(pos_t, pos_h, pos_w)`
/// at `logical_pos` given a sorted slice of `ImageSpanMeta`s in the sequence.
///
/// Matches llama.cpp `mtmd_helper_eval_chunk_single` + `qwen35moe` / `qwen4exp` IMRoPE:
/// - Text tokens advance `(p, p, p)` by `+1`.
/// - Image token `i` (`x = i % nx`, `y = i / nx`) gets `(p_base, p_base + y, p_base + x)`.
/// - Text immediately following an image continues at `p_base + max(nx, ny)`.
#[inline]
pub fn mrope_pos_at(logical_pos: usize, spans: &[ImageSpanMeta]) -> [u32; 3] {
    let mut p_base: usize = 0;
    let mut cursor: usize = 0;
    for &span in spans {
        if logical_pos < span.token_offset {
            let p = (p_base + (logical_pos - cursor)) as u32;
            return [p, p, p];
        }
        p_base += span.token_offset.saturating_sub(cursor);
        let len = span.token_len();
        if logical_pos < span.token_offset + len {
            let idx = logical_pos - span.token_offset;
            let nx = (span.nx as usize).max(1);
            let x = idx % nx;
            let y = idx / nx;
            return [p_base as u32, (p_base + y) as u32, (p_base + x) as u32];
        }
        p_base += span.mrope_advance();
        cursor = span.token_offset + len;
    }
    let p = (p_base + logical_pos.saturating_sub(cursor)) as u32;
    [p, p, p]
}

/// Total M-RoPE compression delta (`logical_pos - rotary_pos`) for any text/decode token
/// appearing after all image spans in `spans`.
#[inline]
pub fn mrope_delta_after(spans: &[ImageSpanMeta]) -> u32 {
    spans.iter().map(|s| s.mrope_delta()).sum::<usize>() as u32
}

/// HuggingFace Qwen2-VL / Qwen3-VL `smart_resize` rule matching `image_resize.cpp` bit-for-bit.
pub fn smart_resize(w: u32, h: u32, align: u32, min_pixels: u32, max_pixels: u32) -> (u32, u32) {
    if w == 0 || h == 0 || align == 0 {
        return (0, 0);
    }
    let wf = w as f32;
    let hf = h as f32;
    let af = align as f32;
    let mut w_bar = ((wf / af).round() as i32 * align as i32).max(align as i32);
    let mut h_bar = ((hf / af).round() as i32 * align as i32).max(align as i32);
    let area = (h_bar as i64) * (w_bar as i64);
    if max_pixels > 0 && area > max_pixels as i64 {
        let beta = ((hf * wf) / (max_pixels as f32)).sqrt();
        h_bar = (((hf / beta / af).floor() as i32) * align as i32).max(align as i32);
        w_bar = (((wf / beta / af).floor() as i32) * align as i32).max(align as i32);
    } else if min_pixels > 0 && area < min_pixels as i64 {
        let beta = ((min_pixels as f32) / (hf * wf)).sqrt();
        h_bar = ((hf * beta / af).ceil() as i32) * align as i32;
        w_bar = ((wf * beta / af).ceil() as i32) * align as i32;
    }
    (w_bar.max(align as i32) as u32, h_bar.max(align as i32) as u32)
}

/// Keys cubic convolution kernel (`a = -0.5`) matching Pillow's `Image.BICUBIC`.
#[inline]
fn cubic_weight(x: f64) -> f64 {
    let a = -0.5_f64;
    let x = x.abs();
    if x < 1.0 {
        let mut t = (a + 2.0) * x;
        t -= a + 3.0;
        t *= x;
        t *= x;
        t + 1.0
    } else if x < 2.0 {
        let mut t = x - 5.0;
        t *= x;
        t += 8.0;
        t *= x;
        t -= 4.0;
        t * a
    } else {
        0.0
    }
}

struct BicubicTaps {
    stride: usize,
    first: Vec<usize>,
    count: Vec<usize>,
    weights: Vec<i32>,
}

fn make_bicubic_taps(in_size: usize, out_size: usize) -> BicubicTaps {
    let scale = (in_size as f64) / (out_size as f64);
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let stride = (support.ceil() as usize) * 2 + 1;
    let mut first = vec![0usize; out_size];
    let mut count = vec![0usize; out_size];
    let mut weights = vec![0i32; out_size * stride];
    let mut real = vec![0.0_f64; stride];
    let inv_fs = 1.0 / filter_scale;
    let fp_scale = (1u64 << BICUBIC_PRECISION_BITS) as f64;

    for o in 0..out_size {
        let center = (o as f64 + 0.5) * scale;
        let lo = ((center - support + 0.5) as isize).max(0) as usize;
        let hi = ((center + support + 0.5) as isize).min(in_size as isize) as usize;
        let n = hi.saturating_sub(lo);
        let mut sum = 0.0_f64;
        for (i, r) in real.iter_mut().enumerate().take(n) {
            let v = cubic_weight(((i + lo) as f64 - center + 0.5) * inv_fs);
            *r = v;
            sum += v;
        }
        let dst = &mut weights[o * stride..o * stride + n];
        for i in 0..n {
            let mut v = real[i];
            if sum != 0.0 {
                v /= sum;
            }
            dst[i] = if v < 0.0 {
                (-0.5 + v * fp_scale) as i32
            } else {
                (0.5 + v * fp_scale) as i32
            };
        }
        first[o] = lo;
        count[o] = n;
    }

    BicubicTaps {
        stride,
        first,
        count,
        weights,
    }
}

#[inline]
fn clip_fixed(acc: i64) -> u8 {
    let v = acc >> BICUBIC_PRECISION_BITS;
    v.clamp(0, 255) as u8
}

fn bicubic_pass_x(src: &[u8], w: usize, h: usize, dst: &mut [u8], out_w: usize) {
    let taps = make_bicubic_taps(w, out_w);
    let bias = 1i64 << (BICUBIC_PRECISION_BITS - 1);
    for y in 0..h {
        let row = &src[y * w * 3..(y + 1) * w * 3];
        let orow = &mut dst[y * out_w * 3..(y + 1) * out_w * 3];
        for o in 0..out_w {
            let k = &taps.weights[o * taps.stride..];
            let n = taps.count[o];
            let p = &row[taps.first[o] * 3..];
            let (mut a0, mut a1, mut a2) = (bias, bias, bias);
            for i in 0..n {
                let ki = i64::from(k[i]);
                a0 += i64::from(p[3 * i]) * ki;
                a1 += i64::from(p[3 * i + 1]) * ki;
                a2 += i64::from(p[3 * i + 2]) * ki;
            }
            orow[3 * o] = clip_fixed(a0);
            orow[3 * o + 1] = clip_fixed(a1);
            orow[3 * o + 2] = clip_fixed(a2);
        }
    }
}

fn bicubic_pass_y(src: &[u8], w: usize, h: usize, dst: &mut [u8], out_h: usize) {
    let taps = make_bicubic_taps(h, out_h);
    let rb = w * 3;
    let bias = 1i64 << (BICUBIC_PRECISION_BITS - 1);
    for o in 0..out_h {
        let k = &taps.weights[o * taps.stride..];
        let n = taps.count[o];
        let base = &src[taps.first[o] * rb..];
        let orow = &mut dst[o * rb..(o + 1) * rb];
        for (x, out_px) in orow.iter_mut().enumerate().take(rb) {
            let mut acc = bias;
            for i in 0..n {
                acc += i64::from(base[i * rb + x]) * i64::from(k[i]);
            }
            *out_px = clip_fixed(acc);
        }
    }
}

/// Pillow-exact 22-bit fixed-point bicubic resize on packed 8-bit RGB (`w * h * 3`).
pub fn resize_bicubic_rgb(src: &[u8], w: u32, h: u32, target_w: u32, target_h: u32) -> Vec<u8> {
    let (w, h, tw, th) = (w as usize, h as usize, target_w as usize, target_h as usize);
    if w == 0 || h == 0 || tw == 0 || th == 0 || src.len() < w * h * 3 {
        return Vec::new();
    }
    let need_x = tw != w;
    let need_y = th != h;
    if !need_x && !need_y {
        return src[..w * h * 3].to_vec();
    }
    if need_x && !need_y {
        let mut out = vec![0u8; tw * th * 3];
        bicubic_pass_x(src, w, h, &mut out, tw);
        return out;
    }
    if !need_x && need_y {
        let mut out = vec![0u8; tw * th * 3];
        bicubic_pass_y(src, w, h, &mut out, th);
        return out;
    }
    let mut mid = vec![0u8; tw * h * 3];
    bicubic_pass_x(src, w, h, &mut mid, tw);
    let mut out = vec![0u8; tw * th * 3];
    bicubic_pass_y(&mid, tw, h, &mut out, th);
    out
}

/// Aspect-preserving `ceil`-rounded bicubic resize + zero center-padding matching `resize_pad_ceil`.
pub fn resize_pad_ceil_rgb(src: &[u8], w: u32, h: u32, target_w: u32, target_h: u32) -> Vec<u8> {
    let r = (target_w as f64 / w as f64).min(target_h as f64 / h as f64);
    let nw = target_w.min(((w as f64) * r).ceil() as u32).max(1);
    let nh = target_h.min(((h as f64) * r).ceil() as u32).max(1);
    let resized = resize_bicubic_rgb(src, w, h, nw, nh);
    if nw == target_w && nh == target_h {
        return resized;
    }
    let (tw, th, nw_u, nh_u) = (target_w as usize, target_h as usize, nw as usize, nh as usize);
    let mut out = vec![0u8; tw * th * 3];
    let left = (tw - nw_u) / 2;
    let top = (th - nh_u) / 2;
    for y in 0..nh_u {
        let dst_off = ((y + top) * tw + left) * 3;
        let src_off = y * nw_u * 3;
        out[dst_off..dst_off + nw_u * 3].copy_from_slice(&resized[src_off..src_off + nw_u * 3]);
    }
    out
}

/// Decode an image payload (PNG/JPEG/GIF/BMP/WebP/TIFF) with EXIF orientation applied and alpha
/// composited onto white, returning `(width, height, rgb8)`.
pub fn decode_image_to_rgb8(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    if bytes.is_empty() {
        return Err(VegaError::InvalidRequest("empty image payload".into()));
    }
    if bytes.len() > MAX_IMAGE_PAYLOAD_BYTES {
        return Err(VegaError::InvalidRequest(format!(
            "image payload exceeds maximum allowed size ({} > {} bytes)",
            bytes.len(),
            MAX_IMAGE_PAYLOAD_BYTES
        )));
    }
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| VegaError::InvalidRequest(format!("failed to detect image format: {e}")))?;
    let mut decoder = reader
        .into_decoder()
        .map_err(|e| VegaError::InvalidRequest(format!("unsupported or corrupt image: {e}")))?;
    let (w, h) = decoder.dimensions();
    if w == 0 || h == 0 || (u64::from(w) * u64::from(h)) > MAX_IMAGE_PIXELS {
        return Err(VegaError::InvalidRequest(format!(
            "invalid image dimensions {w}x{h}"
        )));
    }
    let orientation = decoder
        .orientation()
        .unwrap_or(image::metadata::Orientation::NoTransforms);
    let mut dyn_img = DynamicImage::from_decoder(decoder)
        .map_err(|e| VegaError::InvalidRequest(format!("failed to decode image pixels: {e}")))?;
    dyn_img.apply_orientation(orientation);

    let (fw, fh) = (dyn_img.width(), dyn_img.height());
    let has_alpha = dyn_img.color().has_alpha();
    let rgb = if has_alpha {
        let rgba = dyn_img.to_rgba8();
        let raw = rgba.as_raw();
        let mut out = Vec::with_capacity((fw as usize) * (fh as usize) * 3);
        for px in raw.chunks_exact(4) {
            let a = u16::from(px[3]);
            if a == 255 {
                out.push(px[0]);
                out.push(px[1]);
                out.push(px[2]);
            } else {
                let inv = 255 - a;
                out.push(((u16::from(px[0]) * a + 255 * inv + 127) / 255) as u8);
                out.push(((u16::from(px[1]) * a + 255 * inv + 127) / 255) as u8);
                out.push(((u16::from(px[2]) * a + 255 * inv + 127) / 255) as u8);
            }
        }
        out
    } else {
        dyn_img.to_rgb8().into_raw()
    };
    Ok((fw, fh, rgb))
}

/// Full preprocessing pipeline: decode -> EXIF transpose -> `smart_resize` -> Pillow-exact
/// bicubic + center pad -> CHW FP32 normalization.
pub fn prepare_image_bytes(
    bytes: &[u8],
    geom: &VitGeometry,
    min_tokens: u32,
    max_tokens: u32,
) -> Result<PreparedImage> {
    let hash = ImageHash::from_bytes(bytes);
    let (w, h, rgb) = decode_image_to_rgb8(bytes)?;
    let align = geom.align();
    if geom.patch == 14 && geom.merge == 2 && geom.image_size == 1540 {
        return Ok(prepare_pixtral(hash, w, h, &rgb, geom, max_tokens));
    }
    let patch_area = geom.patch_area();
    let min_px = min_tokens.saturating_mul(patch_area);
    let max_px = max_tokens.saturating_mul(patch_area);
    let (tw, th) = smart_resize(w, h, align, min_px, max_px);
    if tw == 0 || th == 0 || tw % align != 0 || th % align != 0 {
        return Err(VegaError::InvalidRequest(format!(
            "failed to compute aligned vision grid for {w}x{h} image"
        )));
    }
    let padded = resize_pad_ceil_rgb(&rgb, w, h, tw, th);
    let plane = (tw as usize) * (th as usize);
    let mut chw = vec![0.0_f32; 3 * plane];
    let inv255 = 1.0_f32 / 255.0_f32;
    let [m0, m1, m2] = geom.mean;
    let [is0, is1, is2] = [1.0 / geom.std[0], 1.0 / geom.std[1], 1.0 / geom.std[2]];
    let (c0, rest) = chw.split_at_mut(plane);
    let (c1, c2) = rest.split_at_mut(plane);
    for (idx, px) in padded.chunks_exact(3).enumerate() {
        c0[idx] = (f32::from(px[0]) * inv255 - m0) * is0;
        c1[idx] = (f32::from(px[1]) * inv255 - m1) * is1;
        c2[idx] = (f32::from(px[2]) * inv255 - m2) * is2;
    }
    Ok(PreparedImage {
        width: tw,
        height: th,
        nx: tw / align,
        ny: th / align,
        hash,
        chw_f32: chw,
    })
}

// Tekken v15 covers the entire image with a ceil-rounded grid. Area resampling
// is done in float before CLIP normalization, without ChatML's center padding.
fn prepare_pixtral(hash: ImageHash, w: u32, h: u32, rgb: &[u8], g: &VitGeometry, max_tokens: u32) -> PreparedImage {
    let align = g.align();
    let ratio = (f64::from(w.max(h)) / f64::from(g.image_size)).max(1.0);
    let grid = |n| ((f64::from(n) / ratio).round_ties_even() as u32).max(1).div_ceil(align);
    let (mut nx, mut ny) = (grid(w), grid(h));
    while nx * ny > max_tokens.max(1) {
        if nx > 1 && (ny == 1 || u64::from(nx)*u64::from(h) > u64::from(ny)*u64::from(w)) {
            nx -= 1;
        } else {
            ny -= 1;
        }
    }
    let (width, height) = (nx * align, ny * align);
    let plane = (width * height) as usize;
    let mut chw_f32 = vec![0.0; 3 * plane];
    let sx = f64::from(w) / f64::from(width);
    let sy = f64::from(h) / f64::from(height);
    for y in 0..height {
        let y0 = f64::from(y)*sy;
        let y1 = f64::from(y+1)*sy;
        for x in 0..width {
            let x0 = f64::from(x)*sx;
            let x1 = f64::from(x+1)*sx;
            let mut sum = [0.0; 3];
            for j in y0 as u32..(y1.ceil() as u32).min(h) {
                let dy = y1.min(f64::from(j+1))-y0.max(f64::from(j));
                for i in x0 as u32..(x1.ceil() as u32).min(w) {
                    let dx = x1.min(f64::from(i+1))-x0.max(f64::from(i));
                    for c in 0..3 { sum[c] += f64::from(rgb[(j*w+i) as usize*3+c])*dx*dy; }
                }
            }
            for c in 0..3 {
                let v = (sum[c]/(sx*sy)) as f32;
                chw_f32[c*plane+(y*width+x) as usize] = (v/255.0-g.mean[c])/g.std[c];
            }
        }
    }
    PreparedImage { width, height, nx, ny, hash, chw_f32 }
}

/// Thread-safe bounded LRU cache of encoded vision embeddings keyed by `(ImageHash, min_tokens, max_tokens)`.
///
/// Prevents re-running the vision tower across multi-turn conversations referencing the same image.
#[derive(Debug)]
pub struct ImageEmbeddingCache {
    max_entries: usize,
    inner: Mutex<ImageCacheInner>,
}

#[derive(Debug)]
struct ImageCacheInner {
    map: HashMap<(ImageHash, u32, u32), EncodedImage>,
    order: VecDeque<(ImageHash, u32, u32)>,
}

impl ImageEmbeddingCache {
    pub fn new(max_entries: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            inner: Mutex::new(ImageCacheInner {
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
        }
    }

    pub fn get(&self, hash: ImageHash, min_tokens: u32, max_tokens: u32) -> Option<EncodedImage> {
        let mut g = self.inner.lock().unwrap();
        let key = (hash, min_tokens, max_tokens);
        let hit = g.map.get(&key).cloned();
        if hit.is_some() {
            if let Some(pos) = g.order.iter().position(|k| *k == key) {
                g.order.remove(pos);
            }
            g.order.push_back(key);
        }
        hit
    }

    pub fn insert(&self, min_tokens: u32, max_tokens: u32, img: EncodedImage) {
        let mut g = self.inner.lock().unwrap();
        let key = (img.hash, min_tokens, max_tokens);
        if g.map.contains_key(&key) {
            if let Some(pos) = g.order.iter().position(|k| *k == key) {
                g.order.remove(pos);
            }
        } else if g.map.len() >= self.max_entries {
            if let Some(oldest) = g.order.pop_front() {
                g.map.remove(&oldest);
            }
        }
        g.map.insert(key, img);
        g.order.push_back(key);
    }

    pub fn len(&self) -> usize {
        self.inner.lock().unwrap().map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_qwen_vl_rules() {
        // 640x416 -> aligns cleanly to 20x13 = 260 tokens (640x416)
        assert_eq!(smart_resize(640, 416, 32, 8 * 1024, 1024 * 1024), (640, 416));
        // Tiny image scales up to at least min_pixels
        let (w, h) = smart_resize(16, 16, 32, 8 * 1024, 1024 * 1024);
        assert_eq!(w % 32, 0);
        assert_eq!(h % 32, 0);
        assert!(w * h >= 8 * 1024);
        // Huge image scales down to <= max_pixels
        let (w2, h2) = smart_resize(4000, 3000, 32, 8 * 1024, 1024 * 1024);
        assert_eq!(w2 % 32, 0);
        assert_eq!(h2 % 32, 0);
        assert!(w2 * h2 <= 1024 * 1024);
    }

    #[test]
    fn bicubic_resize_preserves_constant_image_exact() {
        let src = vec![123u8; 64 * 48 * 3];
        let shrunk = resize_bicubic_rgb(&src, 64, 48, 32, 24);
        assert_eq!(shrunk.len(), 32 * 24 * 3);
        assert!(shrunk.iter().all(|&v| v == 123));
        let grown = resize_bicubic_rgb(&src, 64, 48, 96, 72);
        assert_eq!(grown.len(), 96 * 72 * 3);
        assert!(grown.iter().all(|&v| v == 123));
    }

    #[test]
    fn mrope_positions_match_single_and_multi_image_specs() {
        let spans = [
            ImageSpanMeta {
                token_offset: 10,
                nx: 20,
                ny: 13,
            },
            ImageSpanMeta {
                token_offset: 275,
                nx: 4,
                ny: 6,
            },
        ];
        // Text before first image
        assert_eq!(mrope_pos_at(0, &spans), [0, 0, 0]);
        assert_eq!(mrope_pos_at(9, &spans), [9, 9, 9]);
        // First image (len=260, p_base=10, advance=20)
        assert_eq!(mrope_pos_at(10, &spans), [10, 10, 10]);
        assert_eq!(mrope_pos_at(11, &spans), [10, 10, 11]);
        assert_eq!(mrope_pos_at(30, &spans), [10, 11, 10]);
        assert_eq!(mrope_pos_at(269, &spans), [10, 22, 29]);
        // Text between images (tokens 270..275 -> p=30..35)
        assert_eq!(mrope_pos_at(270, &spans), [30, 30, 30]);
        assert_eq!(mrope_pos_at(274, &spans), [34, 34, 34]);
        // Second image (len=24, p_base=35, advance=6)
        assert_eq!(mrope_pos_at(275, &spans), [35, 35, 35]);
        assert_eq!(mrope_pos_at(279, &spans), [35, 36, 35]);
        assert_eq!(mrope_pos_at(298, &spans), [35, 40, 38]);
        // Text after both images (token 299 -> p=41, delta=(260-20)+(24-6)=258 -> 299-258=41)
        assert_eq!(mrope_pos_at(299, &spans), [41, 41, 41]);
        assert_eq!(mrope_delta_after(&spans), 258);
        assert_eq!(mrope_pos_at(500, &spans), [500 - 258, 500 - 258, 500 - 258]);
    }

    #[test]
    fn image_embedding_cache_evicts_lru() {
        let cache = ImageEmbeddingCache::new(2);
        let mk = |tag: &[u8]| EncodedImage {
            nx: 2,
            ny: 2,
            out_dim: 4,
            hash: ImageHash::from_bytes(tag),
            embeddings: Arc::new(vec![1.0; 16]),
        };
        let a = mk(b"img-a");
        let b = mk(b"img-b");
        let c = mk(b"img-c");
        cache.insert(8, 1024, a.clone());
        cache.insert(8, 1024, b.clone());
        assert!(cache.get(a.hash, 8, 1024).is_some()); // touches a -> b becomes LRU
        cache.insert(8, 1024, c.clone());
        assert!(cache.get(a.hash, 8, 1024).is_some());
        assert!(cache.get(b.hash, 8, 1024).is_none());
        assert!(cache.get(c.hash, 8, 1024).is_some());
    }
}

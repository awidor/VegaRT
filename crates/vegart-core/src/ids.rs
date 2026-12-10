use std::fmt;

use serde::{Deserialize, Serialize};

/// Number of hardware QSA pages (`page_size = 4`) contained in one CoW KV block (`64` tokens).
pub const PAGES_PER_BLOCK: u32 = 16;

/// Number of tokens per hardware QSA page (`page_size = 4`, aligned 1:1 with `idx_block = 4`).
pub const TOKENS_PER_PAGE: u32 = 4;

/// Number of tokens per CoW KV allocation block (`16 * 4 = 64`).
pub const TOKENS_PER_BLOCK: u32 = PAGES_PER_BLOCK * TOKENS_PER_PAGE;

macro_rules! define_u32_id {
    ($(#[$meta:meta])* $name:ident, $prefix:literal) => {
        $(#[$meta])*
        #[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub u32);

        impl $name {
            #[inline]
            pub const fn new(raw: u32) -> Self {
                Self(raw)
            }

            #[inline]
            pub const fn as_u32(self) -> u32 {
                self.0
            }

            #[inline]
            pub const fn as_usize(self) -> usize {
                self.0 as usize
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", $prefix, self.0)
            }
        }
    };
}

macro_rules! define_u64_id {
    ($(#[$meta:meta])* $name:ident, $prefix:literal) => {
        $(#[$meta])*
        #[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(pub u64);

        impl $name {
            #[inline]
            pub const fn new(raw: u64) -> Self {
                Self(raw)
            }

            #[inline]
            pub const fn as_u64(self) -> u64 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "{}{}", $prefix, self.0)
            }
        }
    };
}

define_u32_id!(
    /// Physical 64-token CoW KV + paged `idx_pooled` block identifier in the L1 VRAM pool.
    BlockId,
    "blk:"
);

define_u32_id!(
    /// Physical 4-token hardware QSA page identifier (`block_id * 16 + sub_page`).
    PageId,
    "pg:"
);

define_u32_id!(
    /// Identifier of a node inside the `UnifiedRadixTree`.
    NodeId,
    "node:"
);

define_u32_id!(
    /// Vocabulary token ID.
    TokenId,
    "tok:"
);

define_u64_id!(
    /// Unique identifier for an active or queued inference sequence.
    SeqId,
    "seq:"
);

define_u64_id!(
    /// Unique identifier for an external API request.
    ReqId,
    "req:"
);

define_u64_id!(
    /// Handle referencing an exact FP32 GDN + PLE conv state snapshot in L1/L2/L3 HiCache.
    GdnHandle,
    "gdn:"
);

define_u64_id!(
    /// Handle referencing a compact DFlash2 context tap ring snapshot in L2/L3 HiCache.
    TapHandle,
    "tap:"
);

define_u64_id!(
    /// Handle referencing a spilled 64-token `k8v4` + `idx_pooled` block in L2 RAM or L3 NVMe.
    KvSpillHandle,
    "kvspill:"
);

define_u64_id!(
    /// Unique, never-reused identity of one radix checkpoint (GDN + tap snapshot) instance.
    /// Replacing or re-inserting a checkpoint at the same `NodeId` mints a new `CheckpointId`.
    CheckpointId,
    "cp:"
);

impl BlockId {
    /// Convert this 64-token block and intra-block page offset (`0..16`) into a hardware `PageId`.
    #[inline]
    pub const fn page_id(self, sub_page: u32) -> Option<PageId> {
        if sub_page >= PAGES_PER_BLOCK {
            return None;
        }
        match self.0.checked_mul(PAGES_PER_BLOCK) {
            Some(base) => match base.checked_add(sub_page) {
                Some(id) => Some(PageId(id)),
                None => None,
            },
            None => None,
        }
    }

    /// Return all 16 hardware `PageId`s owned by this 64-token block.
    #[inline]
    pub const fn pages(self) -> [PageId; PAGES_PER_BLOCK as usize] {
        let base = self.0 * PAGES_PER_BLOCK;
        [
            PageId(base),
            PageId(base + 1),
            PageId(base + 2),
            PageId(base + 3),
            PageId(base + 4),
            PageId(base + 5),
            PageId(base + 6),
            PageId(base + 7),
            PageId(base + 8),
            PageId(base + 9),
            PageId(base + 10),
            PageId(base + 11),
            PageId(base + 12),
            PageId(base + 13),
            PageId(base + 14),
            PageId(base + 15),
        ]
    }
}

impl PageId {
    /// Parent 64-token `BlockId` owning this 4-token page.
    #[inline]
    pub const fn block_id(self) -> BlockId {
        BlockId(self.0 / PAGES_PER_BLOCK)
    }

    /// Sub-page index (`0..16`) within the parent block.
    #[inline]
    pub const fn sub_page(self) -> u32 {
        self.0 % PAGES_PER_BLOCK
    }
}

/// Active execution slot identifier owning one live GDN recurrent state and one DFlash2 ring.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SlotId(pub u16);

impl SlotId {
    #[inline]
    pub const fn new(raw: u16) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for SlotId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "slot:{}", self.0)
    }
}

/// Layer index within the model trunk.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct LayerId(pub u16);

impl LayerId {
    #[inline]
    pub const fn new(raw: u16) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for LayerId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "L{}", self.0)
    }
}

/// Routed MoE expert index (`0..n_experts`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExpertId(pub u16);

impl ExpertId {
    #[inline]
    pub const fn new(raw: u16) -> Self {
        Self(raw)
    }

    #[inline]
    pub const fn as_u16(self) -> u16 {
        self.0
    }

    #[inline]
    pub const fn as_usize(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for ExpertId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "exp:{}", self.0)
    }
}

/// Fixed 2-stage pipeline (`PP=2`) GPU stage identifier.
///
/// VegaRT intentionally supports only fixed `PP=2` over a pinned host-RAM bounce link
/// over pinned host bounce buffers.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum StageId {
    /// GPU 0: lower trunk (`layers 0..layer_split`) + elastic vision projector.
    Stage0 = 0,
    /// GPU 1: upper trunk (`layers layer_split..n_layers`) + LM head + DFlash2 drafter.
    Stage1 = 1,
}

impl StageId {
    pub const ALL: [StageId; 2] = [StageId::Stage0, StageId::Stage1];

    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn device_ordinal(self) -> i32 {
        self as i32
    }

    #[inline]
    pub const fn other(self) -> Self {
        match self {
            Self::Stage0 => Self::Stage1,
            Self::Stage1 => Self::Stage0,
        }
    }

    #[inline]
    pub const fn from_index(idx: usize) -> Option<Self> {
        match idx {
            0 => Some(Self::Stage0),
            1 => Some(Self::Stage1),
            _ => None,
        }
    }
}

impl fmt::Display for StageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Stage0 => write!(f, "stage0(gpu0)"),
            Self::Stage1 => write!(f, "stage1(gpu1)"),
        }
    }
}

/// Content-addressed BLAKE3 digest of an image payload for multimodal radix prefix matching.
#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ImageHash(pub [u8; 32]);

impl ImageHash {
    /// Compute the BLAKE3 digest of raw image bytes.
    pub fn from_bytes(data: &[u8]) -> Self {
        Self(*blake3::hash(data).as_bytes())
    }

    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }

    /// Encode as lowercase 64-character hexadecimal string.
    pub fn to_hex(&self) -> String {
        let mut s = String::with_capacity(64);
        for b in self.0 {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

impl fmt::Debug for ImageHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ImageHash({})", &self.to_hex()[..16])
    }
}

impl fmt::Display for ImageHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}

/// Multimodal image span inside a tokenized prompt for exact radix prefix matching.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ImageSpanKey {
    /// Starting token index inside the prompt token sequence.
    pub token_offset: usize,
    /// Number of image placeholder tokens occupied by this image.
    pub token_len: usize,
    /// BLAKE3 hash of the normalized image payload.
    pub hash: ImageHash,
}

/// Atomic key unit stored along edges of the `UnifiedRadixTree`.
///
/// Using an enum allows exact prefix matching across both text tokens and multimodal
/// image tokens without colliding placeholder token IDs of different images.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum PrefixAtom {
    /// Regular vocabulary token.
    Token(TokenId),
    /// Single token position belonging to a specific image payload (distinguished by hash + intra-image offset).
    ImageToken {
        token: TokenId,
        image_hash: ImageHash,
        image_token_index: u32,
    },
}

impl PrefixAtom {
    /// Build a sequence of `PrefixAtom`s from raw tokens plus optional multimodal image spans.
    pub fn build_sequence(tokens: &[TokenId], image_spans: &[ImageSpanKey]) -> Vec<PrefixAtom> {
        let mut atoms: Vec<PrefixAtom> = tokens.iter().copied().map(PrefixAtom::Token).collect();
        for span in image_spans {
            let end = span.token_offset.saturating_add(span.token_len).min(atoms.len());
            for (idx, pos) in (span.token_offset..end).enumerate() {
                atoms[pos] = PrefixAtom::ImageToken {
                    token: tokens[pos],
                    image_hash: span.hash,
                    image_token_index: idx as u32,
                };
            }
        }
        atoms
    }

    /// Extract the underlying vocabulary token ID.
    #[inline]
    pub const fn token_id(self) -> TokenId {
        match self {
            Self::Token(t) => t,
            Self::ImageToken { token, .. } => token,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_and_page_id_roundtrip() {
        let blk = BlockId::new(42);
        let pages = blk.pages();
        assert_eq!(pages.len(), 16);
        for (i, pg) in pages.iter().enumerate() {
            assert_eq!(pg.block_id(), blk);
            assert_eq!(pg.sub_page(), i as u32);
            assert_eq!(blk.page_id(i as u32), Some(*pg));
        }
        assert_eq!(blk.page_id(16), None);
    }

    #[test]
    fn prefix_atom_distinguishes_images_with_same_placeholder_tokens() {
        let tokens = [TokenId(1), TokenId(99), TokenId(99), TokenId(2)];
        let h1 = ImageHash::from_bytes(b"image-a");
        let h2 = ImageHash::from_bytes(b"image-b");
        let s1 = PrefixAtom::build_sequence(
            &tokens,
            &[ImageSpanKey {
                token_offset: 1,
                token_len: 2,
                hash: h1,
            }],
        );
        let s2 = PrefixAtom::build_sequence(
            &tokens,
            &[ImageSpanKey {
                token_offset: 1,
                token_len: 2,
                hash: h2,
            }],
        );
        assert_eq!(s1[0], s2[0]);
        assert_ne!(s1[1], s2[1]);
        assert_ne!(s1[2], s2[2]);
        assert_eq!(s1[3], s2[3]);
        assert_eq!(s1[1].token_id(), TokenId(99));
    }
}

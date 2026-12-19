//! Launch shapes for the native Nano target pass. Keep the single-row
//! logits switch, TOP and the sharded selector on exact bucket boundaries.
//! Beyond TOP, max_end sets the index grid, score pitch and selector
//! scratch layout. index_scores and select_keys guard accesses by Row.pos.
//! Even the largest pitch fits four rows in TILE * WINDOW (16 * 2^20).

const LIMITS: [u32; 13] = [
    256, 512, 1_024, 2_048, 4_096, 8_192, 16_384, 32_768, 65_536, 131_072, 262_144, 524_288, 1_048_576,
];

#[derive(Debug, Default)]
pub(crate) struct NanoGraphWarmup {
    // At most 52 graphs per stage. Draft offsets, images, multiple slots
    // and partial logits never participate in warmup or graph replay.
    hits: [[u8; 4]; LIMITS.len()],
}

impl NanoGraphWarmup {
    pub(crate) fn select(
        &mut self,
        end: u32,
        rows: u32,
        outputs: u32,
        sequences: u32,
        mode: u32,
        images: bool,
    ) -> Option<(u8, u32)> {
        if images || mode != 0 || sequences != 1 || !(1..=4).contains(&rows)
            || outputs != rows || end < rows
        {
            return None;
        }
        let bucket = LIMITS.partition_point(|&limit| limit < end);
        let limit = *LIMITS.get(bucket)?;
        let hits = &mut self.hits[bucket][rows as usize - 1];
        if *hits < 3 {
            *hits += 1;
            return None;
        }
        Some((bucket as u8, limit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_width_and_range_warms_up_independently() {
        let mut policy = NanoGraphWarmup::default();
        for width in 1..=4 {
            let mut first = width;
            for (bucket, &limit) in LIMITS.iter().enumerate() {
                let mut select = |end| policy.select(end, width, width, 1, 0, false);
                for end in [first, limit, first + 1] {
                    assert_eq!(select(end), None);
                }
                for end in [first, limit - 1, limit] {
                    assert_eq!(select(end), Some((bucket as u8, limit)));
                }
                first = limit + 1;
            }
        }
    }

    #[test]
    fn no_padding_across_attention_transitions_or_context_limit() {
        let mut policy = NanoGraphWarmup::default();
        for (end, limit) in [
            (512, 512), (513, 1_024), (2_048, 2_048), (2_049, 4_096),
            (32_768, 32_768), (32_769, 65_536),
            (524_289, 1_048_576), (1_048_576, 1_048_576),
        ] {
            for _ in 0..3 {
                let _ = policy.select(end, 4, 4, 1, 0, false);
            }
            assert_eq!(policy.select(end, 4, 4, 1, 0, false).unwrap().1, limit);
        }
        for _ in 0..5 {
            assert_eq!(policy.select(1_048_577, 4, 4, 1, 0, false), None);
            assert_eq!(policy.select(u32::MAX, 4, 4, 1, 0, false), None);
        }
    }

    #[test]
    fn direct_shapes_cannot_prime_or_reuse_a_graph() {
        let mut policy = NanoGraphWarmup::default();
        for pass in 0..6 {
            for (rows, outputs, slots, mode, images) in [
                (0, 0, 1, 0, false), (5, 5, 1, 0, false), (4, 1, 1, 0, false),
                (4, 4, 2, 0, false), (4, 4, 1, 1, false), (4, 4, 1, 2, false),
                (4, 4, 1, 0, true),
            ] {
                assert_eq!(policy.select(2_050, rows, outputs, slots, mode, images), None);
            }
            assert_eq!(policy.select(2_050, 4, 4, 1, 0, false).is_some(), pass >= 3);
        }
    }
}

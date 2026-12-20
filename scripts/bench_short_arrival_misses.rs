
#[test]
#[ignore = "CPU microbenchmark for already-indexed misses at later prefill boundaries"]
fn time_repeated_short_arrival_misses() {
    use vegart_cache::{HiCache, HiCacheConfig};
    use vegart_core::{ReqId, TokenId};
    use std::{cell::Cell, hint::black_box};

    let cache = HiCache::new(HiCacheConfig::default()).unwrap();
    for (count, tokens) in [(1, 449), (4, 2049), (4, 8192)] {
        let q = CommandQueue::new();
        let mut receivers = Vec::new();
        for i in 0..count {
            let (reply, rx) = oneshot::channel();
            receivers.push(rx);
            let req = InferenceRequest {
                req_id: ReqId(i), prompt_tokens: vec![TokenId::new(77); tokens],
                image_spans: vec![], image_embeds: vec![], message_boundaries: vec![],
                sampling: Default::default(), eos_token_ids: vec![], grammar: None,
                has_images: false, starts_in_thinking: false, cancel_flag: Arc::new(AtomicBool::new(false)),
                event_tx: mpsc::unbounded_channel().0,
            };
            q.push(EngineCommand::Submit { req: Box::new(req), reply, enqueued_at: Instant::now() });
        }
        let checked = Cell::new(0);
        assert!(q.short_waiting(128, Some(&cache), Some(64), &checked).is_none());
        assert_eq!(checked.get(), (1 << count) - 1);
        for round in 0..6 {
            for memoized in [round % 2 == 1, round % 2 == 0] {
                // Both paths have already excluded an indexed checkpoint. Repeating the
                // RAM probe represents the work of the older code at subsequent boundaries.
                let repeated = Cell::new(0);
                let mask = if memoized { &checked } else { &repeated };
                let begin = Instant::now();
                for _ in 0..2000 {
                    assert!(black_box(q.short_waiting(128, Some(&cache), None, mask)).is_none());
                }
                println!("MISS_COST {count} {tokens} {round} {memoized} {}", begin.elapsed().as_nanos()/2000);
            }
        }
        drop(receivers);
    }
}

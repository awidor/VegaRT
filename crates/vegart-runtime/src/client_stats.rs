//! Optional in-memory aggregates. Only the server knows how peers are grouped.
use crate::{FinishReason, SequenceEvent};
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const TTFT_MS: [u64; 8] = [50, 250, 500, 1000, 2500, 5000, 10000, 30000];

#[derive(Default, Debug, Clone, serde::Serialize)]
pub struct Totals {
    pub requests: u64,
    pub http_errors: u64,
    pub sequences: u64,
    pub completed: u64,
    pub length_stops: u64,
    pub cancelled: u64,
    pub generation_errors: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub prefix_hits: u64,
    pub completion_tokens: u64,
    pub generation_us: u64,
    pub first_token_us: u64,
    pub first_token_buckets: [u64; TTFT_MS.len() + 1],
}

#[derive(Default, Debug)]
pub struct Group(Mutex<Totals>);

tokio::task_local! {
    pub static CURRENT: Arc<Group>;
}

impl Group {
    pub fn snapshot(&self) -> Totals {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn response(&self, failed: bool) {
        let mut t = self.0.lock().unwrap_or_else(|e| e.into_inner());
        t.requests += 1;
        t.http_errors += u64::from(failed);
    }
}

// Created at submission, moved with the stream so an SSE task need not
// inherit the request task-local. Never hold a lock while awaiting events.
#[derive(Debug)]
pub(crate) struct Observation {
    group: Arc<Group>,
    start: Instant,
    first_us: Option<u64>,
    terminal: bool,
}

impl Observation {
    pub(crate) fn begin() -> Option<Self> {
        CURRENT.try_with(|group| Self {
            group: group.clone(), start: Instant::now(), first_us: None, terminal: false,
        }).ok()
    }

    pub(crate) fn observe(&mut self, event: &SequenceEvent) {
        if self.terminal {
            return;
        }
        if matches!(event, SequenceEvent::Token(_)) {
            if self.first_us.is_none() {
                self.first_us = Some(self.start.elapsed().as_micros() as u64);
            }
            return;
        }
        self.finish(Some(event));
    }

    fn finish(&mut self, event: Option<&SequenceEvent>) {
        self.terminal = true;
        let mut t = self.group.0.lock().unwrap_or_else(|e| e.into_inner());
        t.sequences += 1;
        t.generation_us += self.start.elapsed().as_micros() as u64;
        if let Some(us) = self.first_us {
            t.first_token_us += us;
            t.first_token_buckets[TTFT_MS.partition_point(|ms| ms * 1000 < us)] += 1;
        }
        match event {
            Some(SequenceEvent::Finished { reason, prompt_tokens, cached_prefix_tokens,
                                           completion_tokens, .. }) => {
                if *reason == FinishReason::Cancelled {
                    t.cancelled += 1;
                } else {
                    t.completed += 1;
                    t.length_stops += u64::from(*reason == FinishReason::Length);
                }
                t.prompt_tokens += *prompt_tokens as u64;
                t.cached_tokens += *cached_prefix_tokens as u64;
                t.prefix_hits += u64::from(*cached_prefix_tokens > 0);
                t.completion_tokens += *completion_tokens as u64;
            }
            Some(SequenceEvent::Error(_)) => t.generation_errors += 1,
            _ => t.cancelled += 1,
        }
    }
}

impl Drop for Observation {
    fn drop(&mut self) {
        if !self.terminal {
            self.finish(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn streamed_outcomes_stay_scoped_and_count_once() {
        let group = Arc::new(Group::default());
        let mut obs = CURRENT.scope(group.clone(), async { Observation::begin().unwrap() }).await;
        assert!(Observation::begin().is_none());
        let task = tokio::spawn(async move {
            obs.first_us = Some(250000);
            obs.observe(&SequenceEvent::Error("unpublished".into()));
            obs.observe(&SequenceEvent::Error("never stored".into()));
        });
        task.await.unwrap();
        CURRENT.scope(group.clone(), async { drop(Observation::begin()); }).await;
        let t = group.snapshot();
        assert_eq!((t.sequences, t.cancelled, t.generation_errors), (2, 1, 1));
        assert_eq!(t.first_token_buckets[1], 1);
        assert_eq!(t.first_token_buckets.iter().sum::<u64>(), 1);
    }
}

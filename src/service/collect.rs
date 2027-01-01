//! Streaming response for `Collect`: replays stored results in order and commits consumption.

use crate::engine::{self, Engine, WorkGuard};
use crate::pb;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;
use tokio_stream::Stream;
use tonic::Status;
use super::shutdown_status;

/// Response stream of `Collect`. Results stay in the collection and are cloned out one frame at
/// a time on demand, so dropping the stream (client cancel or disconnect) at any point leaves the
/// full ordered result set replayable by a later `Collect`. Waiting for the seal/terminal results
/// and backpressure are asynchronous and never occupy a blocking-pool thread.
pub(super) struct CollectStream {
    engine: Arc<Engine>,
    slot: Arc<engine::CollectionSlot>,
    expected: u32,
    /// Accepted ids selected when this Collect starts delivering; each frame is replayed in
    /// order and the final one commits consumption to the collection.
    order: Vec<String>,
    next: usize,
    /// Notification future registered before each state check, so a state change between the
    /// check and the wait cannot be missed.
    notified: Option<Pin<Box<tokio::sync::futures::OwnedNotified>>>,
    /// Sleep until the shutdown drain deadline once graceful shutdown has begun.
    shutdown_sleep: Option<Pin<Box<tokio::time::Sleep>>>,
    /// Set once this stream committed consumption or terminated its Collect attempt.
    finished: bool,
    /// Drain guard held while this Collect is active.
    work: Option<WorkGuard>,
}

impl CollectStream {
    pub(super) fn new(engine: Arc<Engine>, slot: Arc<engine::CollectionSlot>, expected: u32) -> Self {
        Self {
            work: Some(engine.begin_work()),
            engine,
            slot,
            expected,
            order: Vec::new(),
            next: 0,
            notified: None,
            shutdown_sleep: None,
            finished: false,
        }
    }
}

impl Stream for CollectStream {
    type Item = Result<pb::InferResponse, Status>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let me = self.get_mut();
        loop {
            if me.finished {
                return Poll::Ready(None);
            }
            if me.engine.shutdown_expired() {
                let mut c = engine::lock(&me.slot.inner);
                c.collecting = false;
                c.collect_expected = None;
                c.last_active = Instant::now();
                me.finished = true;
                me.work = None;
                return Poll::Ready(Some(Err(shutdown_status())));
            }
            if !me.order.is_empty() {
                let (resp, last, consumed_bytes) = {
                    let mut c = engine::lock(&me.slot.inner);
                    let next = me.next;
                    let last = next + 1 == me.order.len();
                    let rid = &me.order[next];
                    let mut resp = if last { c.results.remove(rid) } else { c.results.get(rid).cloned() };
                    if last && resp.is_some() {
                        // Commit only when the final frame is polled out; earlier frames remain
                        // replayable if this stream is dropped first.
                        c.consumed = true;
                        c.collecting = false;
                        c.collect_expected = None;
                        c.last_active = Instant::now();
                        let bytes = std::mem::take(&mut c.total_bytes);
                        c.results.clear();
                        (resp.take(), true, bytes)
                    } else {
                        if resp.is_none() {
                            c.collecting = false;
                            c.collect_expected = None;
                            c.last_active = Instant::now();
                            me.finished = true;
                            me.work = None;
                        }
                        (resp, false, 0)
                    }
                };
                let Some(resp) = resp else {
                    return Poll::Ready(None);
                };
                me.next += 1;
                if last {
                    me.finished = true;
                    me.work = None;
                }
                if consumed_bytes > 0 {
                    me.engine.collection_bytes.fetch_sub(consumed_bytes, Ordering::SeqCst);
                }
                return Poll::Ready(Some(Ok(resp)));
            }
            if me.notified.is_none() {
                let mut notified = Box::pin(me.slot.notify.clone().notified_owned());
                // Register before inspecting the collection so no notification is missed.
                notified.as_mut().enable();
                me.notified = Some(notified);
            }
            let deadline = me.engine.shutdown_deadline();
            let expected = me.expected;
            enum Step {
                Snapshot(Vec<String>),
                End,
                AbortShutdown,
                Wait,
            }
            let step = {
                let mut c = engine::lock(&me.slot.inner);
                let now = Instant::now();
                if deadline.is_some_and(|d| now >= d) {
                    c.collecting = false;
                    c.collect_expected = None;
                    c.last_active = now;
                    Step::AbortShutdown
                } else {
                    if c.sealed.is_none() && c.accepted.len() as u32 >= expected {
                        c.sealed = Some(expected);
                    }
                    match c.sealed {
                        Some(sealed) if sealed != expected => {
                            c.collecting = false;
                            c.collect_expected = None;
                            c.last_active = now;
                            Step::End
                        }
                        Some(_) if c.pending == 0 && c.results.len() >= expected as usize => {
                            // Pin the exact ordered batch once. Later errors or re-queued work
                            // cannot change frames already delivered by a retried Collect.
                            Step::Snapshot(c.accepted.iter().take(expected as usize).cloned().collect())
                        }
                        _ => Step::Wait,
                    }
                }
            };
            match step {
                Step::Snapshot(snapshot) => {
                    me.order = snapshot;
                    me.next = 0;
                    me.notified = None;
                    me.shutdown_sleep = None;
                    continue;
                }
                Step::End => {
                    me.finished = true;
                    me.work = None;
                    return Poll::Ready(None);
                }
                Step::AbortShutdown => {
                    me.finished = true;
                    me.work = None;
                    return Poll::Ready(Some(Err(shutdown_status())));
                }
                Step::Wait => {}
            }
            if let Some(d) = deadline {
                let target = tokio::time::Instant::from_std(d);
                let recreate = me.shutdown_sleep.as_ref().is_none_or(|sleep| sleep.deadline() != target);
                if recreate {
                    me.shutdown_sleep = Some(Box::pin(tokio::time::sleep_until(target)));
                }
            } else {
                me.shutdown_sleep = None;
            }
            let notified_ready = match me.notified.as_mut() {
                Some(notified) => notified.as_mut().poll(cx).is_ready(),
                None => false,
            };
            if notified_ready {
                me.notified = None;
                continue;
            }
            if let Some(sleep) = me.shutdown_sleep.as_mut() {
                if sleep.as_mut().poll(cx).is_ready() {
                    me.shutdown_sleep = None;
                    continue;
                }
            }
            return Poll::Pending;
        }
    }
}

impl Drop for CollectStream {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let mut c = engine::lock(&self.slot.inner);
        // Release only this stream's own active Collect claim. The sealed value, accepted order,
        // pending count and stored results stay intact so a later Collect can replay them.
        if c.collecting && c.collect_expected == Some(self.expected) {
            c.collecting = false;
            c.collect_expected = None;
            c.last_active = Instant::now();
        }
    }
}

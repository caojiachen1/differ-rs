//! Optional aggregate wall times. No paths, pixels or features are retained.
use std::{cell::Cell, time::Instant};
#[derive(Clone, Copy, Default)]
pub(super) struct Stats {
    pub read: u64,
    pub jpeg: u64,
    pub jpeg_sync: u64,
    pub slot: u64,
    pub inflate: u64,
    pub filter: u64,
    pub resize: u64,
    pub other: u64,
    pub send: u64,
}
thread_local! {
    static ACTIVE: Cell<bool> = const {Cell::new(false)};
    static TIMES: Cell<Stats> = Cell::default();
}
pub(super) fn start(enabled: bool) {
    ACTIVE.set(enabled);
    TIMES.set(Stats::default());
}
pub(super) fn finish() -> Stats {
    ACTIVE.set(false);
    TIMES.take()
}
pub(super) fn now() -> Option<Instant> {
    ACTIVE.get().then(Instant::now)
}
pub(super) fn add(t: Option<Instant>, field: impl FnOnce(&mut Stats) -> &mut u64) {
    if let Some(t) = t {
        let mut times = TIMES.get();
        *field(&mut times) += t.elapsed().as_nanos() as u64;
        TIMES.set(times);
    }
}
impl Stats {
    pub fn merge(&mut self, other: Self) {
        self.read += other.read;
        self.jpeg += other.jpeg;
        self.jpeg_sync += other.jpeg_sync;
        self.slot += other.slot;
        self.inflate += other.inflate;
        self.filter += other.filter;
        self.resize += other.resize;
        self.other += other.other;
        self.send += other.send;
    }
    pub fn report(&self) {
        let ms = |v: u64| v / 1_000_000;
        eprintln!(
            "profile worker_ms read={} jpeg={} jpeg_sync={} slot_wait={} inflate={} filter={} cpu_resize={} other_decode={} send={}",
            ms(self.read),ms(self.jpeg),ms(self.jpeg_sync),ms(self.slot),ms(self.inflate),
            ms(self.filter),ms(self.resize),ms(self.other),ms(self.send)
        );
    }
}

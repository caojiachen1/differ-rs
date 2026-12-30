//! Interpolate between confirmed counts on the UI thread. A stalled worker
//! leaves the display at the last published count, with no further redraws.
use super::{Duration, Instant, ProgressInfo};

pub struct LiveProgress {
    pub info: ProgressInfo,
    pub shown: usize,
    from: usize,
    received: Instant,
    span: Duration,
}

impl LiveProgress {
    pub fn next(previous: Option<&Self>, info: ProgressInfo, now: Instant) -> Self {
        // Cache lookups and the two libraries in a comparison are separate
        // phases. Never interpolate from the previous library's count.
        let prior = previous.filter(|p| {
            p.info.total == info.total
                && p.info.cache_hits == info.cache_hits
                && p.info.processed <= info.processed
                && p.info.elapsed_secs <= info.elapsed_secs
                && p.info.cache_misses > 0
                && info.cache_misses > 0
        });
        let (from, span) = if let Some(p) = prior {
            let span = now
                .duration_since(p.received)
                .clamp(Duration::from_millis(16), Duration::from_millis(50));
            (p.value(now), span)
        } else {
            (info.processed, Duration::ZERO)
        };
        Self {
            info,
            shown: from,
            from,
            received: now,
            span,
        }
    }

    fn value(&self, now: Instant) -> usize {
        let age = now.duration_since(self.received);
        if age >= self.span {
            return self.info.processed;
        }
        let fraction = age.as_secs_f64() / self.span.as_secs_f64();
        self.from + ((self.info.processed - self.from) as f64 * fraction) as usize
    }

    pub fn advance(&mut self, now: Instant) -> bool {
        self.shown = self.value(now);
        self.shown < self.info.processed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(n: usize) -> ProgressInfo {
        ProgressInfo {
            total: 1024,
            processed: n,
            cache_hits: 0,
            cache_misses: n,
            elapsed_secs: n as f64 / 2000.,
            images_per_second: 2000.,
            message: String::new(),
        }
    }

    #[test]
    fn advances_between_samples_and_stops_at_confirmed_count() {
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let a = LiveProgress::next(None, sample(24), t);
        assert_eq!(a.shown, 24);
        let mut b = LiveProgress::next(Some(&a), sample(104), at(40));
        assert!(b.advance(at(60)));
        assert_eq!(b.shown, 64);
        let mut c = LiveProgress::next(Some(&b), sample(144), at(65));
        assert_eq!(c.shown, 74);
        assert!(c.advance(at(75)));
        assert!((75..144).contains(&c.shown));
        assert!(!c.advance(at(1000)));
        assert_eq!(c.shown, 144);
    }

    #[test]
    fn cached_rows_and_new_phases_display_immediately() {
        let t = Instant::now();
        let first = LiveProgress::next(None, sample(1024), t);
        let mut cache = sample(0);
        cache.cache_hits = 750;
        cache.processed = 750;
        let cache = LiveProgress::next(Some(&first), cache, t);
        assert_eq!(cache.shown, 750);
        let mut next = LiveProgress::next(Some(&cache), sample(24), t);
        assert!(!next.advance(t));
        assert_eq!(next.shown, 24);
    }
}

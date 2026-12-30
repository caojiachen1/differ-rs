//! Opt-in window benchmark. Only the benchmark driver passes generated fixture paths.
use super::*;

// Use the current viewport and the same drag geometry as pointer events.
fn drag_to_end(panel: Panel, list: &UniformListScrollHandle, cx: &mut Context<Differ>) {
    let handle = list.0.borrow().base_handle.clone();
    let bounds = handle.bounds();
    if let Some(drag) = scrollbar::Drag::begin(panel, &handle, bounds.top() + px(5.)) {
        drag.move_to(bounds.bottom() - px(1.));
        cx.notify();
    }
}

fn at_end(list: &UniformListScrollHandle) -> bool {
    let handle = &list.0.borrow().base_handle;
    handle.max_offset().height > px(0.)
        && (handle.offset().y + handle.max_offset().height).abs() < px(1.)
}
pub struct Probe {
    started: Instant,
    last: Instant,
    frames: Vec<f64>,
    stage: u8,
    first: bool,
    target: String,
    decoded: usize,
    pub hot: Vec<f64>,
    pub progress_samples: usize,
    progress_counts: Vec<(Instant, usize)>,
    test_cancel: bool,
}
impl Probe {
    pub fn new(started: Instant) -> Option<Self> {
        let mut args = std::env::args().skip(2);
        if args.next().as_deref() != Some("--bench-ui") {
            return None;
        }
        let target = args.next()?;
        Some(Self {
            started,
            last: started,
            frames: vec![],
            first: true,
            stage: 0,
            target,
            decoded: 0,
            hot: vec![],
            progress_samples: 0,
            progress_counts: Vec::new(),
            test_cancel: args.next().as_deref() == Some("--cancel"),
        })
    }
    pub fn progress_frame(&mut self, now: Instant, shown: usize) {
        if self.stage == 3
            && shown > 0
            && self
                .progress_counts
                .last()
                .is_none_or(|&(_, old)| old != shown)
        {
            self.progress_counts.push((now, shown));
        }
    }
    pub fn record(&self, message: String) {
        println!(
            "{:.2} ms    {message}",
            self.started.elapsed().as_secs_f64() * 1000.
        )
    }
}

impl Differ {
    pub fn tick(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        let Some(mut p) = self.probe.take() else {
            return;
        };
        let now = Instant::now();
        if p.first {
            p.record("first_frame_callback".into());
            p.first = false;
        }
        if p.started.elapsed() > Duration::from_secs(60) || self.error {
            p.record(format!("FAILED {}", self.status));
            cx.quit();
            return;
        }
        match p.stage {
            0 if self.photos.decoded >= 20 => {
                p.record(format!("first_thumbnails={}", self.photos.decoded));
                p.stage = 1;
            }
            1 if !self.blocked() => {
                drag_to_end(Panel::Library, &self.grid, cx);
                p.stage = 11;
            }
            11 => {
                p.record(format!("library_drag={}", at_end(&self.grid)));
                p.stage = 2;
                p.decoded = self.photos.decoded;
                self.grid.scroll_to_item_strict(1, ScrollStrategy::Top);
            }
            2 => {
                p.frames.push((now - p.last).as_secs_f64() * 1000.);
                let n = p.frames.len();
                if n < 240 {
                    self.grid.scroll_to_item_strict(n + 1, ScrollStrategy::Top);
                } else {
                    p.frames.sort_by(f64::total_cmp);
                    p.record(format!("scroll_frames={n} thumbnails={} mean_ms={:.3} p50_ms={:.3} p95_ms={:.3} max_ms={:.3} scrollable={}",self.photos.decoded-p.decoded,p.frames.iter().sum::<f64>()/n as f64,p.frames[n/2],p.frames[n*95/100],p.frames[n-1],self.grid.is_scrollable()));
                    self.grid.scroll_to_item_strict(0, ScrollStrategy::Top);
                    p.stage = if p.test_cancel { 9 } else { 3 };
                    self.submit(Job::Extract, cx);
                }
            }
            9 if self.progress.as_ref().is_some_and(|live| live.shown >= 240) => {
                p.stage = 10;
                w.on_next_frame(|window, app| {
                    window.dispatch_keystroke(Keystroke::parse("escape").unwrap(), app);
                });
            }
            10 if !self.blocked() => {
                let saved = self.stats.as_ref().map_or(0, |stats| stats.cached_count);
                if !self.status.starts_with("已取消")
                    || !(240..self.catalog.photos.len()).contains(&saved)
                {
                    p.record("FAILED cancellation".into());
                    cx.quit();
                    return;
                }
                p.record(format!("cancelled_cached={saved}"));
                p.stage = 3;
                p.progress_samples = 0;
                self.submit(Job::Extract, cx);
            }
            3 if !self.blocked() => {
                if p.hot.is_empty() {
                    let mut gaps = p
                        .progress_counts
                        .windows(2)
                        .map(|pair| (pair[1].0 - pair[0].0).as_secs_f64() * 1000.)
                        .collect::<Vec<_>>();
                    gaps.sort_by(f64::total_cmp);
                    let p95 = gaps.get(gaps.len() * 95 / 100).copied().unwrap_or_default();
                    p.record(format!(
                        "progress_samples={} progress_frames={} p95_gap_ms={p95:.2}",
                        p.progress_samples,
                        p.progress_counts.len()
                    ));
                }
                self.select(Position(Panel::Library, p.hot.len()), true, cx);
                if p.hot.len() >= 19 {
                    p.stage = 4;
                }
            }
            4 if !self.blocked() => {
                p.hot.sort_by(f64::total_cmp);
                if p.hot.len() != 20 || self.results.len() < 15 {
                    p.record("FAILED snapshot".into());
                    cx.quit();
                    return;
                }
                p.record(format!(
                    "snapshot_p50_ms={:.3} snapshot_p95_ms={:.3}",
                    p.hot[10], p.hot[18]
                ));
                p.stage = 12;
                cx.notify();
            }
            12 => {
                drag_to_end(Panel::Results, &self.matches, cx);
                p.stage = 13;
            }
            13 => {
                let grid_top = self.grid.0.borrow().base_handle.offset().y == px(0.);
                let ok = at_end(&self.matches) && grid_top;
                p.record(format!("results_drag={ok}"));
                self.target = p.target.clone();
                self.submit(Job::Compare(self.target.clone()), cx);
                p.stage = 5;
            }
            5 if !self.blocked() => {
                let valid = self.results.len() == 32
                    && self.results.iter().all(|p| p.score.unwrap_or(0.) > 0.999);
                p.record(format!("compare_exact={valid}"));
                self.search(cx);
                p.stage = 6;
            }
            6 if !self.blocked() => {
                let valid = self.results.iter().any(|r| r.score.unwrap_or(0.) > 0.999);
                p.record(format!("cross_search_exact={valid}"));
                self.search(cx);
                p.stage = 7;
            }
            7 if !self.blocked() => {
                p.record(format!("cross_snapshot={}", p.hot.len() == 21));
                self.submit(Job::Load("rust-cuda", None), cx);
                p.stage = 8;
            }
            8 if !self.blocked() => {
                p.record(format!("backend={} finished", self.backend));
                cx.quit();
                return;
            }
            _ => {}
        }
        p.last = now;
        self.probe = Some(p);
        cx.on_next_frame(w, Self::tick);
        if self.probe.as_ref().is_some_and(|p| p.stage == 2) {
            cx.notify();
        }
    }
}

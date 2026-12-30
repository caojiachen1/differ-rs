#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]
mod engine;
mod input;
mod photos;
mod probe;
mod progress;
mod scrollbar;
mod ui;

use cache_service::Precision;
use differ::{
    services::{Cancellation, cache_service, image_service},
    state::{CacheStats, ProgressInfo},
};
use engine::{Job, Output, Request};
use gpui::{prelude::*, *};
use input::Filter;
use photos::Photos;
use std::{
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

#[derive(Clone)]
struct Photo {
    path: Arc<str>,
    name: SharedString,
    score: Option<f32>,
}
struct Catalog {
    photos: Vec<Photo>,
    names: Vec<String>,
}
#[derive(Clone, Copy, PartialEq)]
enum Panel {
    Library,
    Results,
    Source,
}
#[derive(Clone, Copy)]
struct Position(Panel, usize);
#[derive(Clone, Copy, PartialEq)]
enum Pick {
    Library,
    Target,
    Weights,
}
#[derive(Clone, Copy, PartialEq)]
enum Busy {
    Loading,
    Extract,
    Search,
    Compare,
    Clear,
    Cache,
}

struct Differ {
    focus: FocusHandle,
    filter: Entity<Filter>,
    query: String,
    folder: String,
    target: String,
    recursive: bool,
    catalog: Catalog,
    shown: Vec<usize>,
    results: engine::Matches,
    source: Option<Photo>,
    photos: Photos,
    grid: UniformListScrollHandle,
    matches: UniformListScrollHandle,
    threshold: i32,
    dragging: bool,
    scroll_drag: Option<scrollbar::Drag>,
    slider: Bounds<Pixels>,
    backend: &'static str,
    selected: &'static str,
    weights: Option<String>,
    requests: mpsc::Sender<Request>,
    scanning: bool,
    cancellation: Option<Cancellation>,
    busy: Option<Busy>,
    delayed: bool,
    sequence: u64,
    progress: Option<progress::LiveProgress>,
    progress_frame: Option<Instant>,
    stats: Option<CacheStats>,
    status: String,
    error: bool,
    settings: bool,
    confirming: bool,
    cache_choice: Precision,
    menu: Option<(Point<Pixels>, Position)>,
    preview: Option<Position>,
    searched: bool,
    probe: Option<probe::Probe>,
}

impl Differ {
    fn new(window: &mut Window, cx: &mut Context<Self>, started: Instant) -> Self {
        let (photos, decoded) = Photos::new();
        let (requests, events) = engine::start();
        let filter = cx.new(Filter::new);
        cx.observe(&filter, |s, f, cx| {
            let query = f.read(cx).text.to_lowercase();
            if query != s.query {
                s.query = query;
                s.shown = s
                    .catalog
                    .names
                    .iter()
                    .enumerate()
                    .filter_map(|(i, n)| n.contains(&s.query).then_some(i))
                    .collect();
                s.grid.scroll_to_item(0, ScrollStrategy::Top);
                s.menu = None;
            }
            cx.notify();
        })
        .detach();
        cx.spawn(async move |this, cx| {
            while let Ok(event) = events.recv().await {
                if this.update(cx, |s, cx| s.event(event, cx)).is_err() {
                    break;
                }
            }
        })
        .detach();
        cx.spawn(async move |this, cx| {
            while let Ok(first) = decoded.recv().await {
                // Coalesce uploads into one invalidation instead of one repaint per image.
                cx.background_executor()
                    .timer(Duration::from_millis(3))
                    .await;
                if this
                    .update(cx, |s, cx| {
                        let mut changed = s.photos.accept(first, cx);
                        for _ in 0..47 {
                            let Ok(next) = decoded.try_recv() else { break };
                            changed |= s.photos.accept(next, cx);
                        }
                        if changed {
                            cx.notify()
                        }
                    })
                    .is_err()
                {
                    break;
                }
            }
        })
        .detach();
        let focus = cx.focus_handle();
        focus.focus(window);
        let mut s = Self {
            focus,
            filter,
            query: String::new(),
            folder: String::new(),
            target: String::new(),
            recursive: true,
            catalog: Catalog {
                photos: vec![],
                names: vec![],
            },
            shown: vec![],
            results: Default::default(),
            source: None,
            photos,
            grid: UniformListScrollHandle::new(),
            matches: UniformListScrollHandle::new(),
            threshold: 90,
            dragging: false,
            scroll_drag: None,
            slider: Bounds::default(),
            backend: "",
            selected: "rust-cuda",
            weights: None,
            requests,
            scanning: false,
            cancellation: None,
            busy: None,
            delayed: false,
            sequence: 0,
            progress: None,
            progress_frame: None,
            stats: None,
            status: String::new(),
            error: false,
            settings: false,
            confirming: false,
            cache_choice: Precision::default(),
            menu: None,
            preview: None,
            searched: false,
            probe: probe::Probe::new(started),
        };
        if s.probe.is_some() {
            cx.on_next_frame(window, Self::tick);
        }
        s.submit(Job::Auto, cx);
        if let Some(folder) = std::env::args().nth(1) {
            s.scan(folder, cx);
        }
        s
    }

    fn blocked(&self) -> bool {
        self.busy.is_some() || self.scanning
    }
    fn cancel(&mut self, cx: &mut Context<Self>) {
        if let Some(cancel) = &self.cancellation {
            cancel.cancel();
            self.progress = None;
            self.report("正在取消…");
            cx.notify();
        }
    }
    fn report(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.error = false
    }
    fn fail(&mut self, msg: String) {
        self.status = msg;
        self.error = true
    }
    fn reset_results(&mut self) {
        self.results.clear();
        self.searched = false;
        self.source = None;
        self.menu = None;
    }
    fn scan(&mut self, folder: String, cx: &mut Context<Self>) {
        self.scan_with_recursion(folder, self.recursive, cx)
    }
    fn scan_with_recursion(&mut self, folder: String, recursive: bool, cx: &mut Context<Self>) {
        if folder.is_empty() || self.scanning || !matches!(self.busy, None | Some(Busy::Loading)) {
            return;
        }
        self.scanning = true;
        self.report("正在扫描文件夹…");
        self.dismiss(cx);
        let cancel = Cancellation::default();
        self.cancellation = Some(cancel.clone());
        let task = cx.background_executor().spawn(async move {
            let started = Instant::now();
            let entries = image_service::scan_cancellable(&folder, recursive, &cancel, |_| {})?;
            let stats = cache_service::get_cache_stats(&folder).ok();
            let mut catalog = Catalog {
                photos: Vec::with_capacity(entries.len()),
                names: Vec::with_capacity(entries.len()),
            };
            for e in entries {
                cancel.check()?;
                catalog.names.push(e.file_name.to_lowercase());
                catalog.photos.push(Photo {
                    path: e.path.into(),
                    name: e.file_name.into(),
                    score: None,
                });
            }
            let shown = (0..catalog.photos.len()).collect::<Vec<_>>();
            Ok::<_, String>((folder, catalog, shown, stats, started.elapsed()))
        });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |s, cx| {
                s.scanning = false;
                if s.cancellation.take().is_some_and(|c| c.requested()) {
                    s.report("已取消扫描");
                    cx.notify();
                    return;
                }
                match result {
                    Ok((folder, catalog, shown, stats, elapsed)) => {
                        s.recursive = recursive;
                        s.reset_results();
                        s.target.clear();
                        s.cache_choice = stats.as_ref().map(|st| st.precision).unwrap_or_default();
                        s.stats = stats;
                        s.folder = folder;
                        s.photos.reset(cx);
                        s.catalog = catalog;
                        s.shown = shown;
                        s.filter.update(cx, |f, cx| f.clear(cx));
                        s.query.clear();
                        s.grid.scroll_to_item(0, ScrollStrategy::Top);
                        s.report(format!(
                            "已扫描 {} 张图片    {:.1} ms",
                            s.shown.len(),
                            elapsed.as_secs_f64() * 1000.
                        ));
                        let _ = s.requests.send(s.request(Job::Refresh));
                        if let Some(p) = &mut s.probe {
                            p.record(format!(
                                "scan_count={} scan_ms={:.2}",
                                s.shown.len(),
                                elapsed.as_secs_f64() * 1000.
                            ));
                        }
                    }
                    Err(e) => s.fail(e),
                }
                cx.notify()
            });
        })
        .detach();
        cx.notify()
    }
    fn request(&self, job: Job) -> Request {
        let folder = if matches!(job, Job::Search(_)) && !self.target.is_empty() {
            &self.target
        } else {
            &self.folder
        };
        Request {
            cancel: Cancellation::default(),
            folder: folder.clone(),
            library: self.folder.clone(),
            recursive: self.recursive,
            threshold: self.threshold as f32 / 100.,
            job,
        }
    }
    fn submit(&mut self, job: Job, cx: &mut Context<Self>) {
        if self.blocked() {
            return;
        }
        let (busy, msg) = match &job {
            Job::Auto | Job::Load(..) => (Busy::Loading, "加载模型…"),
            Job::Extract => (Busy::Extract, "正在提取特征…"),
            Job::Search(_) => (Busy::Search, "正在查找相似图片…"),
            Job::Compare(_) => (Busy::Compare, "正在比较文件夹…"),
            Job::Clear => (Busy::Clear, "清除特征缓存…"),
            Job::ApplyCache(_) => (Busy::Cache, "正在转换并压实缓存…"),
            Job::CompactCache => (Busy::Cache, "正在清理失效记录并压实缓存…"),
            Job::Refresh => return,
        };
        if busy != Busy::Loading && self.folder.is_empty() {
            return;
        }
        if busy == Busy::Loading {
            self.results.clear();
            self.searched = false;
        }
        let request = self.request(job);
        let cancellation = matches!(busy, Busy::Extract | Busy::Search | Busy::Compare)
            .then(|| request.cancel.clone());
        if self.requests.send(request).is_err() {
            self.fail("推理线程已退出，请重启应用".into());
            return;
        }
        self.busy = Some(busy);
        self.cancellation = cancellation;
        self.report(msg);
        self.delayed = false;
        self.sequence += 1;
        let seq = self.sequence;
        if matches!(busy, Busy::Search | Busy::Compare) {
            cx.spawn(async move |this, cx| {
                cx.background_executor().timer(Duration::from_secs(1)).await;
                let _ = this.update(cx, |s, cx| {
                    if s.sequence == seq && s.busy.is_some() {
                        s.delayed = true;
                        cx.notify()
                    }
                });
            })
            .detach();
        }
        cx.notify()
    }
    fn event(&mut self, event: engine::Event, cx: &mut Context<Self>) {
        match event {
            engine::Event::Progress(info) => {
                if self
                    .cancellation
                    .as_ref()
                    .is_some_and(Cancellation::requested)
                {
                    return;
                }
                self.progress = Some(progress::LiveProgress::next(
                    self.progress.as_ref(),
                    info,
                    Instant::now(),
                ));
                if let Some(probe) = &mut self.probe
                    && self.busy == Some(Busy::Extract)
                {
                    probe.progress_samples += 1;
                }
                // The queued frame will pick up the latest count.
                if self.progress_frame.is_some() {
                    return;
                }
            }
            engine::Event::Finished(result, elapsed, stats) => {
                let busy = self.busy.take();
                self.progress = None;
                self.delayed = false;
                if stats.is_some() && (busy != Some(Busy::Search) || self.target.is_empty()) {
                    self.cache_choice = stats.as_ref().map(|st| st.precision).unwrap_or_default();
                    self.stats = stats;
                }
                let ms = elapsed.as_secs_f64() * 1000.;
                // Model loading can overlap a library scan. Only the owner
                // of this request can retire its cancellation flag.
                if matches!(busy, Some(Busy::Extract | Busy::Search | Busy::Compare))
                    && self.cancellation.take().is_some_and(|c| c.requested())
                {
                    self.report(match busy {
                        Some(Busy::Extract) => "已取消提取，重新提取时会复用已缓存的特征",
                        Some(Busy::Compare) => "已取消文件夹比较",
                        _ => "已取消搜索",
                    });
                    cx.notify();
                    return;
                }
                match result {
                    Err(e) => self.fail(e),
                    Ok(Output::Model(kind)) => {
                        self.backend = kind;
                        self.selected = kind;
                        if !self.scanning && !self.error {
                            self.report(format!("{kind} 已就绪    {ms:.0} ms"));
                        }
                    }
                    Ok(Output::Indexed {
                        hits,
                        fresh,
                        skipped,
                    }) => {
                        let mut text = format!("索引完成    新提取 {fresh}    缓存命中 {hits}");
                        if skipped > 0 {
                            text.push_str(&format!("    跳过 {skipped}"));
                        }
                        if fresh > 0 && !elapsed.is_zero() {
                            let rate = fresh as f64 / elapsed.as_secs_f64();
                            text.push_str(&format!("    全程平均 {rate:.0} 张/秒"));
                        }
                        self.report(format!("{text}    {ms:.1} ms"));
                    }
                    Ok(Output::Done(msg)) => {
                        if matches!(busy, Some(Busy::Clear | Busy::Cache)) {
                            self.reset_results();
                        }
                        self.report(format!("{msg}    {ms:.1} ms"));
                    }
                    Ok(Output::Results(results, hot)) => {
                        if hot && let Some(p) = &mut self.probe {
                            p.hot.push(ms);
                        }
                        if matches!(self.preview, Some(Position(Panel::Results, _))) {
                            self.dismiss(cx);
                        }
                        self.menu = None;
                        self.searched = true;
                        self.results = results;
                        self.matches.scroll_to_item(0, ScrollStrategy::Top);
                        let label = if hot {
                            "内存检索"
                        } else if busy == Some(Busy::Compare) {
                            "文件夹比较"
                        } else {
                            "相似检索"
                        };
                        self.report(format!(
                            "{label}    {} 个匹配    {ms:.2} ms",
                            self.results.len()
                        ));
                    }
                }
                if let Some(p) = &mut self.probe {
                    p.record(self.status.clone())
                }
            }
        }
        cx.notify()
    }

    fn pick(&mut self, kind: Pick, cx: &mut Context<Self>) {
        if self.blocked() && !(kind == Pick::Library && self.busy == Some(Busy::Loading)) {
            return;
        }
        let file = kind == Pick::Weights;
        let picker = cx.prompt_for_paths(PathPromptOptions {
            files: file,
            directories: !file,
            multiple: false,
            prompt: None,
        });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = picker.await else {
                return;
            };
            let Some(path) = paths.first() else {
                return;
            };
            let path = path.to_string_lossy().to_string();
            let _ = this.update(cx, |s, cx| {
                match kind {
                    Pick::Library => s.scan(path, cx),
                    Pick::Weights => s.weights = Some(path),
                    Pick::Target => {
                        s.target = path;
                        s.results.clear();
                        s.searched = false;
                    }
                }
                cx.notify()
            });
        })
        .detach()
    }
    fn photo(&self, p: Position) -> Option<Photo> {
        match p.0 {
            Panel::Library => self.catalog.photos.get(*self.shown.get(p.1)?).cloned(),
            Panel::Results => self.results.get(p.1),
            Panel::Source => self.source.clone(),
        }
    }
    fn count(&self, p: Panel) -> usize {
        match p {
            Panel::Library => self.shown.len(),
            Panel::Results => self.results.len(),
            Panel::Source => usize::from(self.source.is_some()),
        }
    }
    fn select(&mut self, pos: Position, search: bool, cx: &mut Context<Self>) {
        if self.blocked() {
            return;
        }
        let Some(photo) = self.photo(pos) else {
            return;
        };
        self.reset_results();
        self.source = Some(photo);
        if search {
            self.search(cx);
        }
    }
    fn search(&mut self, cx: &mut Context<Self>) {
        if let Some(p) = &self.source {
            self.submit(Job::Search(p.path.to_string()), cx);
        }
    }
    fn view(&mut self, pos: Position, cx: &mut Context<Self>) {
        if let Some(p) = self.photo(pos) {
            self.menu = None;
            self.preview = Some(pos);
            self.photos.enlarge(p.path, cx);
        }
    }
    fn step(&mut self, delta: isize, cx: &mut Context<Self>) {
        if let Some(Position(panel, i)) = self.preview {
            let n = self.count(panel);
            if n > 1 {
                self.view(
                    Position(panel, (i as isize + delta).rem_euclid(n as isize) as usize),
                    cx,
                );
            }
        }
    }
    fn dismiss(&mut self, cx: &mut Context<Self>) {
        self.menu = None;
        self.preview = None;
        self.settings = false;
        self.confirming = false;
        self.photos.close_preview(cx);
    }
    fn key(&mut self, e: &KeyDownEvent, w: &mut Window, cx: &mut Context<Self>) {
        let k = &e.keystroke;
        match k.key.as_str() {
            "escape"
                if self.cancellation.is_some()
                    && !self.settings
                    && self.preview.is_none()
                    && self.menu.is_none() =>
            {
                self.cancel(cx);
            }
            "escape" => {
                self.dismiss(cx);
                self.focus.focus(w);
            }
            "left" if self.preview.is_some() => self.step(-1, cx),
            "right" if self.preview.is_some() => self.step(1, cx),
            _ if self.settings || self.preview.is_some() => return,
            "o" if k.modifiers.control => self.pick(Pick::Library, cx),
            "f" if k.modifiers.control => self.filter.read(cx).focus.focus(w),
            "f5" if !self.folder.is_empty() => self.scan(self.folder.clone(), cx),
            "enter" if self.filter.read(cx).focus.is_focused(w) => self.focus.focus(w),
            "enter" => self.search(cx),
            _ => return,
        }
        cx.notify()
    }
}

fn main() {
    let started = Instant::now();
    env_logger::init();
    Application::new().run(move |cx| {
        cx.on_window_closed(|cx| {
            if cx.windows().is_empty() {
                cx.quit()
            }
        })
        .detach();
        let bounds = Bounds::centered(None, size(px(1360.), px(860.)), cx);
        cx.open_window(
            WindowOptions {
                window_bounds: Some(WindowBounds::Maximized(bounds)),
                window_min_size: Some(size(px(980.), px(640.))),
                titlebar: Some(TitlebarOptions {
                    title: Some("Differ".into()),
                    ..Default::default()
                }),
                ..Default::default()
            },
            move |w, cx| cx.new(|cx| Differ::new(w, cx, started)),
        )
        .expect("无法创建 GPUI 窗口");
        cx.activate(true)
    });
}

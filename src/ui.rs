use super::*;

const BG: u32 = 0x202020;
const PANE: u32 = 0x252525;
const TILE: u32 = 0x353535;
const LINE: u32 = 0x494949;
const INK: u32 = 0xf2f2f2;
const SUB: u32 = 0xbbbbbb;
const ACCENT: u32 = 0xffffff;

fn row() -> Div {
    div().flex().items_center().gap_2()
}
fn col() -> Div {
    div().flex().flex_col()
}
fn muted(label: impl Into<SharedString>) -> Div {
    div()
        .text_color(rgb(SUB))
        .text_size(px(12.))
        .truncate()
        .child(label.into())
}
fn heading(label: impl Into<SharedString>) -> Div {
    div()
        .text_size(px(16.))
        .font_weight(FontWeight::SEMIBOLD)
        .child(label.into())
}
fn gap() -> Div {
    div().flex_1()
}
fn glyph(code: &'static str) -> Div {
    div()
        .font_family("Segoe Fluent Icons")
        .text_size(px(16.))
        .child(code)
}
fn count(n: usize) -> Div {
    div()
        .rounded_md()
        .px_2()
        .py_0p5()
        .bg(rgb(TILE))
        .text_color(rgb(SUB))
        .text_size(px(12.))
        .child(n.to_string())
}
fn divider() -> Div {
    div().h_px().w_full().bg(rgb(LINE))
}
fn button(
    id: &'static str,
    icon: &'static str,
    label: &'static str,
    active: bool,
    enabled: bool,
    cx: &mut Context<Differ>,
    f: impl Fn(&mut Differ, &mut Context<Differ>) + 'static,
) -> Stateful<Div> {
    row()
        .id(id)
        .flex_none()
        .justify_center()
        .rounded_md()
        .h(px(34.))
        .px_3()
        .bg(rgb(if active { ACCENT } else { TILE }))
        .text_color(rgb(if active { 0x101010 } else { INK }))
        .when(!icon.is_empty(), |d| d.child(glyph(icon)))
        .when(!label.is_empty(), |d| d.child(label))
        .when(!enabled, |d| d.opacity(0.4))
        .when(enabled, |d| {
            d.cursor_pointer()
                .hover(move |s| s.bg(rgb(if active { 0xdedede } else { 0x454545 })))
                .on_click(cx.listener(move |s, _, w, cx| {
                    cx.stop_propagation();
                    s.focus.focus(w);
                    f(s, cx);
                    cx.notify()
                }))
        })
}
fn layer() -> Div {
    div()
        .absolute()
        .inset_0()
        .flex()
        .items_center()
        .justify_center()
        .occlude()
}
fn badge(text: String) -> Div {
    div()
        .px_2()
        .py_1()
        .rounded_md()
        .bg(rgba(0x111111ec))
        .text_color(rgb(ACCENT))
        .text_size(px(12.))
        .child(text)
}

impl Differ {
    fn bar(&self, cx: &mut Context<Self>) -> Div {
        let ready = !self.blocked();
        row()
            .px_5()
            .h(px(64.))
            .flex_none()
            .bg(rgb(BG))
            .border_b_1()
            .border_color(rgb(LINE))
            .child(
                row()
                    .gap_2()
                    .mr_4()
                    .child(
                        div()
                            .bg(rgb(ACCENT))
                            .rounded_lg()
                            .size(px(30.))
                            .flex()
                            .items_center()
                            .justify_center()
                            .text_color(rgb(0x101010))
                            .child(glyph("\u{e8b9}")),
                    )
                    .child(
                        div()
                            .font_family("Segoe UI")
                            .font_weight(FontWeight::BOLD)
                            .text_size(px(21.))
                            .child("Differ"),
                    ),
            )
            .child(button(
                "open",
                "\u{e8da}",
                "打开文件夹",
                true,
                ready || (!self.scanning && self.busy == Some(Busy::Loading)),
                cx,
                |s, cx| s.pick(Pick::Library, cx),
            ))
            .child(
                button(
                    "sub",
                    if self.recursive {
                        "\u{e73a}"
                    } else {
                        "\u{e739}"
                    },
                    "包含子目录",
                    false,
                    ready,
                    cx,
                    |s, cx| {
                        if s.folder.is_empty() {
                            s.recursive = !s.recursive;
                        } else {
                            s.scan_with_recursion(s.folder.clone(), !s.recursive, cx)
                        }
                    },
                )
                .when(self.recursive, |d| d.text_color(rgb(ACCENT))),
            )
            .child(
                div()
                    .mx_2()
                    .flex_1()
                    .min_w_0()
                    .truncate()
                    .text_color(rgb(SUB))
                    .child(self.folder.clone()),
            )
            .child(if let Some(cancel) = &self.cancellation {
                button(
                    "cancel-task",
                    "\u{e711}",
                    if cancel.requested() {
                        "正在取消…"
                    } else {
                        "取消  Esc"
                    },
                    true,
                    !cancel.requested(),
                    cx,
                    Self::cancel,
                )
            } else {
                button(
                    "extract",
                    "\u{e950}",
                    "提取特征",
                    false,
                    ready && !self.folder.is_empty() && !self.backend.is_empty(),
                    cx,
                    |s, cx| s.submit(Job::Extract, cx),
                )
            })
            .child(button(
                "settings",
                "\u{e713}",
                "设置",
                false,
                true,
                cx,
                |s, _| {
                    s.cache_choice = s.stats.as_ref().map(|st| st.precision).unwrap_or_default();
                    s.settings = true;
                    s.confirming = false;
                },
            ))
    }
    fn empty(&self, cx: &mut Context<Self>) -> Div {
        let start = self.folder.is_empty();
        let title = if self.scanning
            && self
                .cancellation
                .as_ref()
                .is_some_and(Cancellation::requested)
        {
            "正在取消…"
        } else if self.scanning {
            "正在扫描文件夹…"
        } else if start {
            "打开文件夹，开始找相似图片"
        } else if self.query.is_empty() {
            "这里没有支持的图片"
        } else {
            "没有匹配的文件名"
        };
        col()
            .size_full()
            .items_center()
            .justify_center()
            .gap_3()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_center()
                    .rounded_xl()
                    .size(px(72.))
                    .bg(rgb(0x363636))
                    .text_color(rgb(ACCENT))
                    .child(glyph("\u{eb9f}").text_size(px(34.))),
            )
            .child(heading(title).text_size(px(20.)))
            .child(muted("JPG   /   PNG   /   WebP   /   BMP   /   GIF"))
            .when(start && !self.scanning, |d| {
                d.child(
                    button(
                        "first",
                        "",
                        "选择文件夹    Ctrl+O",
                        true,
                        true,
                        cx,
                        |s, cx| s.pick(Pick::Library, cx),
                    )
                    .mt_3(),
                )
            })
    }
    fn card(&mut self, pos: Position, side: f32, cx: &mut Context<Self>) -> Stateful<Div> {
        let photo = self.photo(pos).unwrap();
        let selected = self.source.as_ref().is_some_and(|p| p.path == photo.path);
        let thumb = self.photos.get(&photo.path, false);
        let failed = self.photos.failed(&photo.path);
        let id = match pos.0 {
            Panel::Library => "photo",
            Panel::Results => "match",
            Panel::Source => "ref",
        };
        col()
            .id((id, pos.1))
            .flex_none()
            .w(px(side))
            .gap_1()
            .cursor_pointer()
            .overflow_hidden()
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(move |s, e: &MouseDownEvent, w, cx| {
                    s.focus.focus(w);
                    s.menu = Some((e.position, pos));
                    cx.notify();
                }),
            )
            .on_click(cx.listener(move |s, e: &ClickEvent, w, cx| {
                s.focus.focus(w);
                if e.click_count() >= 2 {
                    s.view(pos, cx)
                } else if pos.0 == Panel::Library
                    && !s.blocked()
                    && s.source.as_ref().map(|p| &p.path) != s.photo(pos).as_ref().map(|p| &p.path)
                {
                    s.select(pos, false, cx);
                }
                cx.notify()
            }))
            .child(
                div()
                    .relative()
                    .size(px(side))
                    .flex_none()
                    .p(px(2.))
                    .overflow_hidden()
                    .bg(rgb(0))
                    .flex()
                    .justify_center()
                    .items_center()
                    .when_some(thumb, |d, t| {
                        d.child(img(t).size_full().object_fit(ObjectFit::ScaleDown))
                    })
                    .when(failed, |d| d.child(muted("解码失败")))
                    .child(
                        div()
                            .absolute()
                            .inset_0()
                            .border_2()
                            .border_color(if selected {
                                rgb(ACCENT).into()
                            } else {
                                transparent_black()
                            })
                            .hover(|d| d.border_color(rgb(ACCENT))),
                    ),
            )
            .child(
                row()
                    .w_full()
                    .child(
                        muted(photo.name)
                            .flex_1()
                            .min_w_0()
                            .text_color(rgb(if selected { ACCENT } else { SUB })),
                    )
                    .when_some(photo.score, |d, v| {
                        d.child(
                            div()
                                .flex_none()
                                .text_size(px(12.))
                                .font_weight(FontWeight::SEMIBOLD)
                                .child(format!("{:.1}%", (v * 100.).clamp(0., 100.))),
                        )
                    }),
            )
    }

    fn list(&self, panel: Panel, width: f32, cx: &mut Context<Self>) -> impl IntoElement {
        let left = panel == Panel::Library;
        let width = width - scrollbar::GUTTER;
        let cols = if left {
            (width / 164.).floor().max(2.) as usize
        } else {
            2
        };
        let card = ((width - 12. * (cols - 1) as f32) / cols as f32).floor();
        let n = self.count(panel);
        let rows = n.div_ceil(cols);
        let scroll = if left { &self.grid } else { &self.matches };
        let list = uniform_list(
            if left { "library" } else { "results" },
            rows,
            cx.processor(move |s, range: std::ops::Range<usize>, _, cx| {
                let end = range.end * cols;
                let items = range
                    .map(|r| {
                        let cards = (r * cols..((r + 1) * cols).min(n))
                            .map(|i| s.card(Position(panel, i), card, cx))
                            .collect::<Vec<_>>();
                        row()
                            .h(px(card + 39.))
                            .gap(px(12.))
                            .items_start()
                            .children(cards)
                    })
                    .collect::<Vec<_>>();
                for i in end..(end + cols * 2).min(n) {
                    if let Some(path) = s.photo(Position(panel, i)).map(|p| p.path) {
                        s.photos.get(&path, true);
                    }
                }
                items
            }),
        )
        .track_scroll(scroll.clone())
        .size_full();
        div()
            .relative()
            .size_full()
            .child(list)
            .child(self.scrollbar(panel, scroll, cx))
    }
    fn library(&self, width: f32, w: &Window, cx: &mut Context<Self>) -> Div {
        let focused = self.filter.read(cx).focus.is_focused(w);
        col()
            .flex_1()
            .min_w_0()
            .h_full()
            .px_5()
            .child(
                row()
                    .flex_none()
                    .h(px(66.))
                    .child(heading("图片库"))
                    .child(count(self.shown.len()))
                    .child(gap())
                    .child(
                        row()
                            .px_3()
                            .w(px(258.))
                            .h(px(34.))
                            .rounded_md()
                            .border_1()
                            .border_color(rgb(if focused { ACCENT } else { LINE }))
                            .bg(rgb(PANE))
                            .child(glyph("\u{e721}").text_color(rgb(SUB)))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .child(self.filter.clone()),
                            )
                            .when(!self.query.is_empty(), |d| {
                                d.child(
                                    div()
                                        .id("clear-filter")
                                        .cursor_pointer()
                                        .child(glyph("\u{e711}"))
                                        .on_click(cx.listener(|s, _, _, cx| {
                                            s.filter.update(cx, |f, cx| f.clear(cx))
                                        })),
                                )
                            }),
                    )
                    .child(button(
                        "refresh",
                        "\u{e72c}",
                        "",
                        false,
                        !self.folder.is_empty() && !self.blocked(),
                        cx,
                        |s, cx| s.scan(s.folder.clone(), cx),
                    )),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .relative()
                    .overflow_hidden()
                    .when(self.shown.is_empty(), |d| d.child(self.empty(cx)))
                    .when(!self.shown.is_empty(), |d| {
                        d.child(self.list(Panel::Library, width - 40., cx))
                    })
                    .when(
                        self.busy == Some(Busy::Extract) || self.scanning && !self.shown.is_empty(),
                        |d| d.child(layer().bg(rgba(0x20202099)).child(self.progress_badge())),
                    ),
            )
    }
    fn slide(&mut self, x: Pixels) {
        let v = (x - self.slider.left()) / self.slider.size.width;
        let threshold = 50 + (v.clamp(0., 1.) * 50.).round() as i32;
        if self.threshold != threshold && !self.blocked() {
            self.threshold = threshold;
            self.results.clear();
            self.searched = false;
        }
    }
    fn controls(&self, cx: &mut Context<Self>) -> Div {
        let this = cx.entity();
        let ready = !self.blocked() && !self.folder.is_empty();
        let target = if self.target.is_empty() {
            "当前图片库"
        } else {
            &self.target
        };
        let ratio = (self.threshold - 50) as f32 / 50.;
        col()
            .gap_3()
            .flex_none()
            .child(
                row()
                    .child(muted("检索范围"))
                    .child(div().flex_1().truncate().child(target.to_string()))
                    .when(!self.target.is_empty(), |d| {
                        d.child(button("same", "\u{e711}", "", false, ready, cx, |s, _| {
                            s.target.clear();
                            s.results.clear();
                            s.searched = false;
                        }))
                    })
                    .child(button(
                        "target",
                        "\u{e8da}",
                        "",
                        false,
                        ready,
                        cx,
                        |s, cx| s.pick(Pick::Target, cx),
                    )),
            )
            .child(
                row()
                    .child(muted("相似度"))
                    .child(
                        div()
                            .flex_1()
                            .h(px(22.))
                            .flex()
                            .items_center()
                            .relative()
                            .cursor_pointer()
                            .px_2()
                            .on_mouse_down(
                                MouseButton::Left,
                                cx.listener(|s, e: &MouseDownEvent, _, cx| {
                                    s.dragging = true;
                                    s.slide(e.position.x);
                                    cx.notify()
                                }),
                            )
                            .child(
                                div()
                                    .relative()
                                    .w_full()
                                    .h(px(4.))
                                    .rounded_full()
                                    .bg(rgb(LINE))
                                    .child(
                                        div()
                                            .h_full()
                                            .rounded_full()
                                            .w(relative(ratio))
                                            .bg(rgb(ACCENT)),
                                    )
                                    .child(
                                        div()
                                            .absolute()
                                            .top(px(-5.))
                                            .left(relative(ratio))
                                            .ml(px(-7.))
                                            .size(px(14.))
                                            .rounded_full()
                                            .bg(rgb(ACCENT)),
                                    )
                                    .child(
                                        canvas(
                                            |_, _, _| (),
                                            move |b, _, _, cx| this.update(cx, |s, _| s.slider = b),
                                        )
                                        .absolute()
                                        .inset_0(),
                                    ),
                            ),
                    )
                    .child(
                        div()
                            .w(px(44.))
                            .text_right()
                            .text_color(rgb(ACCENT))
                            .font_weight(FontWeight::BOLD)
                            .child(format!("{}%", self.threshold)),
                    ),
            )
            .child(
                row()
                    .child(
                        button(
                            "search",
                            "\u{e721}",
                            "搜索相似",
                            true,
                            ready && self.source.is_some() && !self.backend.is_empty(),
                            cx,
                            Self::search,
                        )
                        .flex_1(),
                    )
                    .child(
                        button(
                            "compare",
                            "\u{e8ab}",
                            "比较两库",
                            false,
                            ready && !self.target.is_empty() && !self.backend.is_empty(),
                            cx,
                            |s, cx| s.submit(Job::Compare(s.target.clone()), cx),
                        )
                        .flex_1(),
                    ),
            )
    }
    fn inspector(&mut self, width: f32, cx: &mut Context<Self>) -> Div {
        let reference = self.source.clone();
        col()
            .flex_none()
            .w(px(width))
            .h_full()
            .px_5()
            .bg(rgb(PANE))
            .border_l_1()
            .border_color(rgb(LINE))
            .child(
                row()
                    .flex_none()
                    .h(px(66.))
                    .child(heading("相似搜索"))
                    .child(gap())
                    .child(button(
                        "reset",
                        "\u{e894}",
                        "清空",
                        false,
                        !self.blocked() && (reference.is_some() || self.searched),
                        cx,
                        |s, _| s.reset_results(),
                    )),
            )
            .child(
                row()
                    .mb_4()
                    .flex_none()
                    .h(px(96.))
                    .rounded_lg()
                    .bg(rgb(BG))
                    .p_3()
                    .gap_3()
                    .when(reference.is_none(), |d| {
                        d.child(
                            div()
                                .size(px(64.))
                                .rounded_md()
                                .flex()
                                .items_center()
                                .justify_center()
                                .bg(rgb(TILE))
                                .child(glyph("\u{eb9f}").text_color(rgb(SUB)).text_size(px(24.))),
                        )
                        .child(
                            col()
                                .gap_1()
                                .child("选择一张参考图")
                                .child(muted("单击选中，双击预览")),
                        )
                    })
                    .when_some(reference, |d, r| {
                        let t = self.photos.get(&r.path, false);
                        d.child(
                            div()
                                .id("source")
                                .size(px(72.))
                                .flex_none()
                                .bg(rgb(0))
                                .overflow_hidden()
                                .cursor_pointer()
                                .when_some(t, |d, t| {
                                    d.child(img(t).size_full().object_fit(ObjectFit::ScaleDown))
                                })
                                .on_click(cx.listener(|s, _, _, cx| {
                                    s.view(Position(Panel::Source, 0), cx);
                                    cx.notify()
                                })),
                        )
                        .child(
                            col()
                                .min_w_0()
                                .flex_1()
                                .gap_1()
                                .child(muted("参考图").text_color(rgb(ACCENT)))
                                .child(div().truncate().child(r.name))
                                .child(muted(r.path.to_string())),
                        )
                    }),
            )
            .child(self.controls(cx))
            .child(divider().mt_5())
            .child(
                row()
                    .flex_none()
                    .h(px(52.))
                    .child(heading("匹配结果"))
                    .child(count(self.results.len()))
                    .child(gap())
                    .child(muted("相似度降序")),
            )
            .child(
                div()
                    .flex_1()
                    .min_h_0()
                    .relative()
                    .overflow_hidden()
                    .when(!self.results.is_empty(), |d| {
                        d.child(self.list(Panel::Results, width - 41., cx))
                    })
                    .when(self.results.is_empty(), |d| {
                        d.child(
                            col()
                                .size_full()
                                .justify_center()
                                .items_center()
                                .gap_2()
                                .text_color(rgb(SUB))
                                .child(glyph("\u{e721}").text_size(px(26.)))
                                .child(muted(if self.searched {
                                    "没有匹配项，试试降低相似度"
                                } else {
                                    "右键图片可直接搜索相似图"
                                })),
                        )
                    })
                    .when(self.delayed, |d| {
                        d.child(layer().bg(rgba(0x202020cc)).child(self.progress_badge()))
                    }),
            )
    }

    // On high refresh rate displays, coalesce updates until the next
    // render slot. No timer or repaint loop when the worker stops.
    fn next_progress_frame(&mut self, w: &mut Window, cx: &mut Context<Self>) {
        if self.progress.is_some()
            && self
                .progress_frame
                .is_some_and(|t| t.elapsed() < Duration::from_millis(15))
        {
            cx.on_next_frame(w, Self::next_progress_frame);
            return;
        }
        self.progress_frame = None;
        if self.progress.is_some() {
            cx.notify();
        }
    }

    fn progress_badge(&self) -> Div {
        let Some(p) = &self.progress else {
            return badge(self.status.clone());
        };
        let ratio = p.shown as f32 / p.info.total.max(1) as f32;
        col()
            .gap_2()
            .p_3()
            .rounded_lg()
            .bg(rgba(0x111111ee))
            .text_size(px(12.))
            .text_color(rgb(INK))
            .child(self.progress_text())
            .child(
                div().w_full().h(px(3.)).rounded_full().bg(rgb(LINE)).child(
                    div()
                        .h_full()
                        .w(relative(ratio.clamp(0., 1.)))
                        .rounded_full()
                        .bg(rgb(ACCENT)),
                ),
            )
    }

    fn progress_text(&self) -> String {
        if let Some(live) = &self.progress {
            let p = &live.info;
            if p.cache_misses == 0 {
                return format!("正在检查缓存    命中 {} / {}", p.cache_hits, p.total);
            }
            format!(
                "提取特征    {} / {}    近期 {:.0} 张/秒    缓存命中 {}",
                live.shown, p.total, p.images_per_second, p.cache_hits
            )
        } else {
            self.status.clone()
        }
    }
    fn footer(&self) -> Div {
        let backend = if self.backend.is_empty() {
            if self.busy == Some(Busy::Loading) {
                "加载中"
            } else {
                "未加载"
            }
        } else {
            self.backend
        };
        row()
            .flex_none()
            .px_5()
            .gap_4()
            .h(px(36.))
            .border_t_1()
            .border_color(rgb(LINE))
            .bg(rgb(PANE))
            .child(
                row()
                    .child(
                        div()
                            .size(px(7.))
                            .rounded_full()
                            .bg(rgb(if self.backend.is_empty() { SUB } else { ACCENT })),
                    )
                    .child(format!("DINOv3   /   {backend}")),
            )
            .child(
                muted(if self.error {
                    format!("⚠  {}", self.status)
                } else {
                    self.progress_text()
                })
                .flex_1()
                .min_w_0()
                .when(self.error, |d| d.text_color(rgb(ACCENT))),
            )
            .when_some(self.stats.as_ref(), |d, stats| {
                d.child(muted(format!(
                    "特征缓存    {}    {} 张    {:.1} MiB",
                    if stats.legacy {
                        "旧版"
                    } else {
                        stats.precision.label()
                    },
                    stats.cached_count,
                    stats.cache_size_bytes as f64 / 1048576.
                )))
            })
    }
    fn options(&self, cx: &mut Context<Self>) -> Div {
        let enabled = !self.blocked();
        let can_edit = enabled && !self.folder.is_empty();
        let stats = self.stats.as_ref();
        let current = stats.map(|st| st.precision).unwrap_or_default();
        let legacy = stats.is_some_and(|st| st.legacy);
        let has_cache = stats.is_some_and(|st| st.is_valid);
        let selected = self.cache_choice;
        let mut modes = row();
        for (id, name, mode) in [
            ("cache32", "FP32  无损", Precision::Fp32),
            ("cache16", "FP16  均衡", Precision::Fp16),
            ("cache8", "INT8  最小", Precision::Int8),
        ] {
            modes = modes.child(button(
                id,
                "",
                name,
                selected == mode,
                can_edit,
                cx,
                move |s, _| {
                    s.cache_choice = mode;
                    s.confirming = false;
                },
            ));
        }
        let hint = if selected > current && has_cache {
            "提高精度后，低精度记录需要重新提取。原图不受影响。"
        } else {
            match selected {
                Precision::Fp32 => "逐位保留原始特征，搜索精度不变。",
                Precision::Fp16 => "有损存储，相近结果的排序可能变化。恢复原精度需重新提取。",
                Precision::Int8 => "有损量化，可能影响排序和阈值筛选。恢复原精度需重新提取。",
            }
        };
        let mut kinds = row();
        for (key, label) in [("rust-cuda", "Rust · CUDA")] {
            kinds = kinds.child(button(
                key,
                "",
                label,
                self.selected == key,
                enabled,
                cx,
                move |s, _| {
                    s.selected = key;
                    s.weights = None;
                },
            ));
        }
        layer().bg(rgba(0x000000bd)).child(
            col()
                .w(px(592.))
                .rounded_xl()
                .border_1()
                .border_color(rgb(LINE))
                .bg(rgb(PANE))
                .shadow_lg()
                .p_5()
                .gap_2()
                .child(row().child(heading("设置")).child(gap()).child(button(
                    "close",
                    "\u{e711}",
                    "",
                    false,
                    true,
                    cx,
                    Self::dismiss,
                )))
                .child(divider())
                .child("推理后端")
                .child(kinds)
                .child(
                    row()
                        .child(
                            muted(
                                self.weights.clone().unwrap_or_else(|| {
                                    "自动查找本地 dinov3_vits16.bin 权重".into()
                                }),
                            )
                            .flex_1()
                            .min_w_0(),
                        )
                        .when(self.weights.is_some(), |d| {
                            d.child(button("auto", "", "默认", false, enabled, cx, |s, _| {
                                s.weights = None
                            }))
                        })
                        .child(button(
                            "weights",
                            "\u{e8da}",
                            "选择权重",
                            false,
                            enabled,
                            cx,
                            |s, cx| s.pick(Pick::Weights, cx),
                        )),
                )
                .child(
                    row()
                        .child(button(
                            "load",
                            "",
                            "加载模型",
                            true,
                            enabled,
                            cx,
                            |s, cx| s.submit(Job::Load(s.selected, s.weights.clone()), cx),
                        ))
                        .child(muted(format!(
                            "当前后端    {}",
                            if self.backend.is_empty() {
                                "未加载"
                            } else {
                                self.backend
                            }
                        ))),
                )
                .child(divider())
                .child(row().child("当前图片库的特征缓存").child(gap()).when_some(
                    stats.filter(|st| st.is_valid),
                    |d, st| {
                        d.child(muted(format!(
                            "{}    {} 张    {:.2} MiB    空闲 {:.2} MiB",
                            if legacy {
                                "旧版 FP32"
                            } else {
                                current.label()
                            },
                            st.cached_count,
                            st.cache_size_bytes as f64 / 1048576.,
                            st.free_bytes as f64 / 1048576.
                        )))
                    },
                ))
                .child(muted(if self.folder.is_empty() {
                    "请先打开文件夹".to_string()
                } else {
                    self.folder.clone()
                }))
                .child(modes)
                .child(muted(hint))
                .when(legacy, |d| {
                    d.child(muted(
                        "应用后升级为新版格式。旧版 Differ 无法读取新版缓存。",
                    ))
                })
                .when_some(stats.filter(|st| st.pending > 0), |d, st| {
                    d.child(muted(format!(
                        "{} 张待更新，点击主界面的「提取特征」即可重新生成。",
                        st.pending
                    )))
                })
                .child(
                    row()
                        .child(button(
                            "apply-cache",
                            "",
                            "应用并压缩",
                            true,
                            can_edit,
                            cx,
                            move |s, cx| {
                                s.confirming = false;
                                s.submit(Job::ApplyCache(selected), cx)
                            },
                        ))
                        .child(button(
                            "compact-cache",
                            "",
                            "清理并压实",
                            false,
                            can_edit && has_cache,
                            cx,
                            |s, cx| {
                                s.confirming = false;
                                s.submit(Job::CompactCache, cx)
                            },
                        ))
                        .child(gap())
                        .child(
                            button(
                                "delete",
                                "\u{e74d}",
                                if self.confirming {
                                    "确认清除"
                                } else {
                                    "清除缓存"
                                },
                                false,
                                can_edit && has_cache,
                                cx,
                                |s, cx| {
                                    if s.confirming {
                                        s.confirming = false;
                                        s.submit(Job::Clear, cx)
                                    } else {
                                        s.confirming = true
                                    }
                                },
                            )
                            .text_color(rgb(ACCENT)),
                        )
                        .when(self.confirming, |d| {
                            d.child(button("cancel", "", "取消", false, true, cx, |s, _| {
                                s.confirming = false
                            }))
                        }),
                )
                .child(
                    div()
                        .text_color(rgb(if self.error { ACCENT } else { SUB }))
                        .text_size(px(12.))
                        .child(self.status.clone()),
                ),
        )
    }
    fn context_menu(
        &self,
        at: Point<Pixels>,
        pos: Position,
        w: &Window,
        cx: &mut Context<Self>,
    ) -> Div {
        let sz = w.viewport_size();
        let ready = !self.blocked();
        layer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, _, _, cx| {
                    s.menu = None;
                    cx.notify()
                }),
            )
            .on_mouse_down(
                MouseButton::Right,
                cx.listener(|s, _, _, cx| {
                    s.menu = None;
                    cx.notify()
                }),
            )
            .child(
                col()
                    .absolute()
                    .left(at.x.min(sz.width - px(196.)))
                    .top(at.y.min(sz.height - px(178.)))
                    .w(px(188.))
                    .p_2()
                    .gap_1()
                    .bg(rgb(TILE))
                    .rounded_lg()
                    .border_1()
                    .border_color(rgb(LINE))
                    .shadow_lg()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(
                        button(
                            "direct",
                            "\u{e721}",
                            "搜索相似图片",
                            false,
                            ready && !self.backend.is_empty(),
                            cx,
                            move |s, cx| s.select(pos, true, cx),
                        )
                        .justify_start()
                        .text_color(rgb(ACCENT)),
                    )
                    .child(
                        button(
                            "set",
                            "\u{e73e}",
                            "设为参考图",
                            false,
                            ready,
                            cx,
                            move |s, cx| s.select(pos, false, cx),
                        )
                        .justify_start(),
                    )
                    .child(
                        button(
                            "preview",
                            "\u{e8a7}",
                            "预览",
                            false,
                            true,
                            cx,
                            move |s, cx| s.view(pos, cx),
                        )
                        .justify_start(),
                    )
                    .child(
                        button(
                            "reveal",
                            "\u{e8da}",
                            "打开文件位置",
                            false,
                            true,
                            cx,
                            move |s, cx| {
                                if let Some(p) = s.photo(pos) {
                                    cx.reveal_path(std::path::Path::new(p.path.as_ref()));
                                }
                                s.menu = None;
                            },
                        )
                        .justify_start(),
                    ),
            )
    }
    fn viewer(&mut self, pos: Position, cx: &mut Context<Self>) -> AnyElement {
        let Some(photo) = self.photo(pos) else {
            return div().into_any_element();
        };
        let n = self.count(pos.0);
        let failed = self.photos.preview.as_ref().is_some_and(|p| p.1.is_none());
        let bitmap = self
            .photos
            .preview
            .as_ref()
            .and_then(|p| p.1.clone())
            .or_else(|| self.photos.get(&photo.path, false));
        layer()
            .id("lightbox")
            .bg(rgba(0x080808f9))
            .flex_col()
            .gap_3()
            .p_5()
            .on_click(cx.listener(|s, _, _, cx| {
                s.dismiss(cx);
                cx.notify()
            }))
            .child(
                row()
                    .w_full()
                    .child(muted(format!("{} / {}", pos.1 + 1, n)))
                    .child(gap())
                    .child(div().truncate().child(photo.name))
                    .child(gap())
                    .child(button(
                        "exit",
                        "\u{e711}",
                        "Esc",
                        false,
                        true,
                        cx,
                        Self::dismiss,
                    )),
            )
            .child(
                row()
                    .size_full()
                    .min_h_0()
                    .flex_1()
                    .when(n > 1, |d| {
                        d.child(button("prev", "\u{e76b}", "", false, true, cx, |s, cx| {
                            s.step(-1, cx)
                        }))
                    })
                    .child(
                        div()
                            .h_full()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_center()
                            .justify_center()
                            .when_some(bitmap, |d, b| {
                                d.child(img(b).size_full().object_fit(ObjectFit::Contain))
                            })
                            .when(failed, |d| d.child("无法加载预览")),
                    )
                    .when(n > 1, |d| {
                        d.child(button("next", "\u{e76c}", "", false, true, cx, |s, cx| {
                            s.step(1, cx)
                        }))
                    }),
            )
            .child(muted(photo.path.to_string()))
            .into_any_element()
    }
}

impl Render for Differ {
    fn render(&mut self, w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(p) = &mut self.progress {
            let now = Instant::now();
            if p.advance(now) && self.progress_frame.is_none() {
                self.progress_frame = Some(now);
                cx.on_next_frame(w, Self::next_progress_frame);
            }
            if let Some(probe) = &mut self.probe {
                probe.progress_frame(now, p.shown);
            }
        }
        let width = f32::from(w.viewport_size().width);
        let inspector = (width * 0.31).clamp(358., 510.);

        col()
            .relative()
            .size_full()
            .bg(rgb(BG))
            .text_color(rgb(INK))
            .text_size(px(13.))
            .font_family("Microsoft YaHei UI")
            .track_focus(&self.focus)
            .on_key_down(cx.listener(Self::key))
            .on_mouse_move(cx.listener(|s, e: &MouseMoveEvent, _, cx| {
                if let Some(drag) = &s.scroll_drag {
                    if e.pressed_button == Some(MouseButton::Left) {
                        drag.move_to(e.position.y);
                    } else {
                        s.scroll_drag = None;
                    }
                    cx.notify();
                }
                if s.dragging {
                    if e.pressed_button == Some(MouseButton::Left) {
                        s.slide(e.position.x);
                        cx.notify()
                    } else {
                        s.dragging = false;
                    }
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|s, _, _, cx| {
                    s.dragging = false;
                    if s.scroll_drag.take().is_some() {
                        cx.notify();
                    }
                }),
            )
            .child(self.bar(cx))
            .child(
                div()
                    .flex()
                    .flex_1()
                    .min_h_0()
                    .child(self.library(width - inspector, w, cx))
                    .child(self.inspector(inspector, cx)),
            )
            .child(self.footer())
            .when(self.settings, |d| d.child(self.options(cx)))
            .when_some(self.menu, |d, (pt, pos)| {
                d.child(self.context_menu(pt, pos, w, cx))
            })
            .when_some(self.preview, |d, pos| d.child(self.viewer(pos, cx)))
    }
}

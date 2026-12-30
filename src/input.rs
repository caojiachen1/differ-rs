//! Single-line filename filter with native IME composition.
use gpui::{prelude::*, *};
use std::ops::Range;

pub struct Filter {
    pub focus: FocusHandle,
    pub text: String,
    selection: Range<usize>,
    marked: Option<Range<usize>>,
    bounds: Bounds<Pixels>,
}
fn byte(s: &str, offset: usize) -> usize {
    let mut units = 0;
    for (i, c) in s.char_indices() {
        if units >= offset {
            return i;
        }
        units += c.len_utf16();
    }
    s.len()
}
impl Filter {
    pub fn new(cx: &mut Context<Self>) -> Self {
        Self {
            focus: cx.focus_handle(),
            text: String::new(),
            selection: 0..0,
            marked: None,
            bounds: Bounds::default(),
        }
    }
    pub fn clear(&mut self, cx: &mut Context<Self>) {
        self.text.clear();
        self.marked = None;
        self.selection = 0..0;
        cx.notify();
    }
    fn utf16(&self, r: Range<usize>) -> Range<usize> {
        self.text[..r.start].encode_utf16().count()..self.text[..r.end].encode_utf16().count()
    }
    fn range(&self, r: Range<usize>) -> Range<usize> {
        byte(&self.text, r.start)..byte(&self.text, r.end)
    }
    fn key(&mut self, e: &KeyDownEvent, w: &mut Window, cx: &mut Context<Self>) {
        let k = &e.keystroke;
        let i = self.selection.end;
        let prev = self.text[..i].char_indices().next_back().map_or(0, |v| v.0);
        let next = i + self.text[i..].chars().next().map_or(0, char::len_utf8);
        match k.key.as_str() {
            "a" if k.modifiers.control => self.selection = 0..self.text.len(),
            "v" if k.modifiers.control => {
                if let Some(s) = cx.read_from_clipboard().and_then(|t| t.text()) {
                    self.replace_text_in_range(None, s.trim(), w, cx)
                }
            }
            "c" | "x" if k.modifiers.control => {
                cx.write_to_clipboard(ClipboardItem::new_string(
                    self.text[self.selection.clone()].into(),
                ));
                if k.key == "x" {
                    self.replace_text_in_range(None, "", w, cx)
                }
            }
            "backspace" | "delete" => {
                if self.selection.is_empty() {
                    self.selection = if k.key == "backspace" {
                        prev..i
                    } else {
                        i..next
                    };
                }
                self.replace_text_in_range(None, "", w, cx);
            }
            "left" | "right" | "home" | "end" => {
                let pos = match k.key.as_str() {
                    "home" => 0,
                    "end" => self.text.len(),
                    "left" => prev,
                    _ => next,
                };
                self.selection = pos..pos;
            }
            _ => return,
        }
        cx.stop_propagation();
        cx.notify()
    }
}

impl EntityInputHandler for Filter {
    fn text_for_range(
        &mut self,
        r: Range<usize>,
        actual: &mut Option<Range<usize>>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<String> {
        let r = self.range(r);
        *actual = Some(self.utf16(r.clone()));
        Some(self.text[r].to_owned())
    }
    fn selected_text_range(
        &mut self,
        _: bool,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<UTF16Selection> {
        Some(UTF16Selection {
            range: self.utf16(self.selection.clone()),
            reversed: false,
        })
    }
    fn marked_text_range(&self, _: &mut Window, _: &mut Context<Self>) -> Option<Range<usize>> {
        self.marked.clone().map(|r| self.utf16(r))
    }
    fn unmark_text(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        self.marked = None;
        cx.notify()
    }
    fn replace_text_in_range(
        &mut self,
        r: Option<Range<usize>>,
        s: &str,
        _: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let r = r
            .map(|r| self.range(r))
            .or(self.marked.take())
            .unwrap_or(self.selection.clone());
        let end = r.start + s.len();
        self.text.replace_range(r, s);
        self.selection = end..end;
        cx.notify()
    }
    fn replace_and_mark_text_in_range(
        &mut self,
        r: Option<Range<usize>>,
        s: &str,
        sel: Option<Range<usize>>,
        w: &mut Window,
        cx: &mut Context<Self>,
    ) {
        self.replace_text_in_range(r, s, w, cx);
        let start = self.selection.end - s.len();
        self.marked = (!s.is_empty()).then_some(start..self.selection.end);
        if let Some(sel) = sel {
            self.selection = start + byte(s, sel.start)..start + byte(s, sel.end);
        }
    }
    fn bounds_for_range(
        &mut self,
        _: Range<usize>,
        _: Bounds<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<Bounds<Pixels>> {
        Some(self.bounds)
    }
    fn character_index_for_point(
        &mut self,
        _: Point<Pixels>,
        _: &mut Window,
        _: &mut Context<Self>,
    ) -> Option<usize> {
        Some(self.utf16(self.selection.clone()).end)
    }
}
impl Render for Filter {
    fn render(&mut self, w: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let this = cx.entity();
        let focused = self.focus.is_focused(w);
        let focus = self.focus.clone();
        let pos = self.selection.end;
        let text = self.text.clone();
        let selected = self.selection.clone();
        div()
            .w_full()
            .h(px(24.))
            .track_focus(&self.focus)
            .cursor_text()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, e: &MouseDownEvent, w, cx| {
                    s.focus.focus(w);
                    let len = s.text.len();
                    s.selection = if e.click_count > 1 { 0..len } else { len..len };
                    cx.notify()
                }),
            )
            .on_key_down(cx.listener(Self::key))
            .child(
                canvas(
                    |_, _, _| (),
                    move |bounds, _, w, cx| {
                        let empty = text.is_empty();
                        let display: SharedString = if empty {
                            "按文件名筛选    Ctrl+F".into()
                        } else {
                            text.into()
                        };
                        let style = w.text_style();
                        let run = TextRun {
                            len: display.len(),
                            font: style.font(),
                            color: rgb(if empty { 0xaaaaaa } else { 0xf2f2f2 }).into(),
                            background_color: None,
                            underline: None,
                            strikethrough: None,
                        };
                        let line = w.text_system().shape_line(display, px(13.), &[run], None);
                        let x = line.x_for_index(pos);
                        let origin = point(
                            bounds.left() - (x - bounds.size.width + px(3.)).max(px(0.)),
                            bounds.top(),
                        );
                        let caret = Bounds::new(
                            point(origin.x + x, bounds.top() + px(3.)),
                            size(px(1.5), px(18.)),
                        );
                        this.update(cx, |s, _| s.bounds = caret);
                        w.handle_input(&focus, ElementInputHandler::new(bounds, this), cx);
                        if focused {
                            if selected.is_empty() {
                                w.paint_quad(fill(caret, rgb(0xffffff)));
                            } else {
                                w.paint_quad(fill(
                                    Bounds::from_corners(
                                        point(
                                            origin.x + line.x_for_index(selected.start),
                                            bounds.top(),
                                        ),
                                        point(origin.x + x, bounds.bottom()),
                                    ),
                                    rgb(0x545454),
                                ));
                            }
                        }
                        let _ = line.paint(origin, px(24.), w, cx);
                    },
                )
                .size_full(),
            )
    }
}
#[cfg(test)]
mod tests {
    use super::byte;
    #[test]
    fn ime_offsets() {
        assert_eq!(byte("相片🌱1", 4), 10);
        assert_eq!(byte("相片🌱1", 5), 11);
    }
}

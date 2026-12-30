//! The uniform list owns wheel scrolling and virtualization. Read its actual
//! layout at paint time so the thumb follows wheel, keyboard and resize events.
use super::*;

pub const GUTTER: f32 = 18.;

struct Thumb {
    top: Pixels,
    height: Pixels,
    travel: Pixels,
}

impl Thumb {
    fn new(view: Pixels, max: Pixels, offset: Pixels) -> Option<Self> {
        if max <= px(0.) || view <= px(1.) {
            return None;
        }
        let height = (view * (view / (view + max)))
            .max(px(32.).min(view * 0.5))
            .min(view - px(1.));
        let travel = view - height;
        Some(Self {
            top: travel * (-offset / max).clamp(0., 1.),
            height,
            travel,
        })
    }

    fn read(handle: &ScrollHandle) -> Option<Self> {
        Self::new(
            handle.bounds().size.height,
            handle.max_offset().height,
            handle.offset().y,
        )
    }

    fn grab(&self, y: Pixels) -> Pixels {
        let delta = y - self.top;
        if delta >= px(0.) && delta <= self.height {
            delta
        } else {
            self.height * 0.5
        }
    }
}

pub struct Drag {
    panel: Panel,
    handle: ScrollHandle,
    grab: Pixels,
}

impl Drag {
    pub fn begin(panel: Panel, handle: &ScrollHandle, y: Pixels) -> Option<Self> {
        let thumb = Thumb::read(handle)?;
        let drag = Self {
            panel,
            handle: handle.clone(),
            grab: thumb.grab(y - handle.bounds().top()),
        };
        drag.move_to(y);
        Some(drag)
    }

    pub fn move_to(&self, y: Pixels) {
        let Some(thumb) = Thumb::read(&self.handle) else {
            return;
        };
        let top = y - self.handle.bounds().top() - self.grab;
        let ratio = (top / thumb.travel).clamp(0., 1.);
        self.handle.set_offset(point(
            self.handle.offset().x,
            -self.handle.max_offset().height * ratio,
        ));
    }
}

impl Differ {
    pub fn scrollbar(
        &self,
        panel: Panel,
        list: &UniformListScrollHandle,
        cx: &mut Context<Self>,
    ) -> Div {
        let handle = list.0.borrow().base_handle.clone();
        let paint = handle.clone();
        let active = self.scroll_drag.as_ref().is_some_and(|d| d.panel == panel);
        div()
            .absolute()
            .right_0()
            .top_0()
            .bottom_0()
            .w(px(14.))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |s, e: &MouseDownEvent, _, cx| {
                    let Some(drag) = Drag::begin(panel, &handle, e.position.y) else {
                        return;
                    };
                    s.scroll_drag = Some(drag);
                    cx.stop_propagation();
                    cx.notify();
                }),
            )
            .child(
                canvas(
                    |_, _, _| (),
                    move |b, _, w, _| {
                        let Some(thumb) = Thumb::read(&paint) else {
                            return;
                        };
                        let x = b.left() + px(4.);
                        let track = Bounds::new(point(x, b.top()), size(px(6.), b.size.height));
                        let handle =
                            Bounds::new(point(x, b.top() + thumb.top), size(px(6.), thumb.height));
                        w.paint_quad(fill(track, rgb(0x3d3d3d)).corner_radii(px(3.)));
                        w.paint_quad(
                            fill(handle, rgb(if active { 0xffffff } else { 0xa6a6a6 }))
                                .corner_radii(px(3.)),
                        );
                    },
                )
                .size_full(),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::Thumb;
    use gpui::px;
    #[test]
    fn thumb_fits_track_and_preserves_grab() {
        assert!(Thumb::new(px(800.), px(0.), px(0.)).is_none());
        let mid = Thumb::new(px(300.), px(900.), px(-450.)).unwrap();
        assert_eq!(mid.height, px(75.));
        assert_eq!(mid.top, px(112.5));
        assert_eq!(mid.grab(px(120.)), px(7.5));
        assert_eq!(mid.grab(px(250.)), px(37.5));
        let end = Thumb::new(px(800.), px(1e7), px(-1e7)).unwrap();
        assert_eq!(end.height, px(32.));
        assert_eq!(end.top + end.height, px(800.));
    }
}

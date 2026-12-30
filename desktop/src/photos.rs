//! Shared thumbnail atlas inputs. Newer viewports supersede old work.
use core_engine::services::image_service::decode_for_display;
use gpui::{App, RenderImage};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Condvar, Mutex},
};

type Bitmap = Arc<RenderImage>;
const LIMIT: usize = 512;
const EDGE: u32 = 224;
#[derive(Clone)]
struct Work {
    path: Arc<str>,
    epoch: u64,
    preview: bool,
}
pub struct Decoded(Work, Option<Bitmap>);
#[derive(Default)]
struct Queue {
    tasks: VecDeque<Work>,
    closed: bool,
}
type Scheduler = Arc<(Mutex<Queue>, Condvar)>;

pub struct Photos {
    epoch: u64,
    clock: u64,
    scheduler: Scheduler,
    cache: HashMap<Arc<str>, (u64, Option<Bitmap>)>,
    pending: HashMap<Arc<str>, u64>,
    pub preview: Option<(Arc<str>, Option<Bitmap>)>,
    wanted: Option<Arc<str>>,
    pub decoded: usize,
}

fn decode(path: &str, edge: u32) -> Option<Bitmap> {
    let mut pixels = decode_for_display(path, edge).ok()?;
    for p in pixels.pixels_mut() {
        p.0.swap(0, 2);
    }
    Some(Arc::new(RenderImage::new([image::Frame::new(pixels)])))
}

impl Photos {
    pub fn new() -> (Self, async_channel::Receiver<Decoded>) {
        let scheduler: Scheduler = Arc::default();
        let (tx, rx) = async_channel::bounded(48);
        let n = std::thread::available_parallelism().map_or(4, |n| (n.get() / 2).clamp(2, 8));
        for _ in 0..n {
            let queue = scheduler.clone();
            let tx = tx.clone();
            std::thread::spawn(move || {
                loop {
                    let task = {
                        let (lock, ready) = &*queue;
                        let mut q = lock.lock().unwrap();
                        while !q.closed && q.tasks.is_empty() {
                            q = ready.wait(q).unwrap();
                        }
                        if q.closed {
                            return;
                        }
                        q.tasks.pop_front().unwrap()
                    };
                    let bitmap = decode(&task.path, if task.preview { 4096 } else { EDGE });
                    if tx.send_blocking(Decoded(task, bitmap)).is_err() {
                        return;
                    }
                }
            });
        }
        (
            Self {
                epoch: 0,
                clock: 0,
                scheduler,
                cache: HashMap::new(),
                pending: HashMap::new(),
                preview: None,
                wanted: None,
                decoded: 0,
            },
            rx,
        )
    }

    pub fn reset(&mut self, cx: &mut App) {
        self.epoch += 1;
        self.scheduler.0.lock().unwrap().tasks.clear();
        self.pending.clear();
        self.close_preview(cx);
        for (_, (_, bitmap)) in self.cache.drain() {
            if let Some(img) = bitmap {
                cx.drop_image(img, None);
            }
        }
    }

    pub fn close_preview(&mut self, cx: &mut App) {
        self.wanted = None;
        if let Some((_, Some(img))) = self.preview.take() {
            cx.drop_image(img, None);
        }
    }

    pub fn enlarge(&mut self, path: Arc<str>, cx: &mut App) {
        self.close_preview(cx);
        self.wanted = Some(path.clone());
        let mut q = self.scheduler.0.lock().unwrap();
        q.tasks.retain(|w| !w.preview);
        q.tasks.push_front(Work {
            path,
            epoch: self.epoch,
            preview: true,
        });
        self.scheduler.1.notify_one();
    }

    pub fn get(&mut self, path: &Arc<str>, prefetch: bool) -> Option<Bitmap> {
        self.clock += 1;
        if let Some((stamp, bitmap)) = self.cache.get_mut(path) {
            *stamp = self.clock;
            return bitmap.clone();
        }
        if self.pending.contains_key(path) {
            return None;
        }
        let mut q = self.scheduler.0.lock().unwrap();
        if q.tasks.len() >= 256 {
            if prefetch {
                return None;
            }
            if let Some(old) = q.tasks.pop_back() {
                self.pending.remove(&old.path);
            }
        }
        self.pending.insert(path.clone(), self.epoch);
        let work = Work {
            path: path.clone(),
            epoch: self.epoch,
            preview: false,
        };
        if prefetch {
            q.tasks.push_back(work);
        } else {
            let idx = usize::from(q.tasks.front().is_some_and(|w| w.preview));
            q.tasks.insert(idx, work);
        }
        self.scheduler.1.notify_one();
        None
    }

    pub fn accept(&mut self, Decoded(work, image): Decoded, cx: &mut App) -> bool {
        if work.epoch != self.epoch {
            return false;
        }
        if work.preview {
            if self.wanted.as_ref() != Some(&work.path) {
                return false;
            }
            if let Some((_, Some(old))) = self.preview.replace((work.path, image)) {
                cx.drop_image(old, None);
            }
            return true;
        }
        self.pending.remove(&work.path);
        if self.cache.len() >= LIMIT {
            // Evict in batches to amortize ordering and release the corresponding GPU atlas tiles.
            let mut stamps: Vec<_> = self.cache.values().map(|v| v.0).collect();
            let cutoff = *stamps.select_nth_unstable(63).1;
            self.cache.retain(|_, (stamp, bitmap)| {
                if *stamp > cutoff {
                    return true;
                }
                if let Some(img) = bitmap.take() {
                    cx.drop_image(img, None);
                }
                false
            });
        }
        self.clock += 1;
        self.decoded += usize::from(image.is_some());
        self.cache.insert(work.path, (self.clock, image));
        true
    }
    pub fn failed(&self, path: &str) -> bool {
        self.cache.get(path).is_some_and(|v| v.1.is_none())
    }
}

impl Drop for Photos {
    fn drop(&mut self) {
        self.scheduler.0.lock().unwrap().closed = true;
        self.scheduler.1.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::decode;
    #[test]
    fn sniff_format_and_preserve_bgra_alpha() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("image.jpg");
        let img = image::RgbaImage::from_pixel(48, 24, image::Rgba([140u8, 50, 30, 128]));
        img.save_with_format(&p, image::ImageFormat::Png).unwrap();
        let bitmap = decode(p.to_str().unwrap(), 224).unwrap();
        let data = bitmap.as_bytes(0).unwrap();
        assert_eq!(&data[..4], &[30, 50, 140, 128]);
        assert_eq!(data.len(), 48 * 24 * 4);
    }
    #[test]
    fn broken_file_does_not_break_queue() {
        let tmp = tempfile::tempdir().unwrap();
        let p = tmp.path().join("image.jpg");
        std::fs::write(&p, b"broken").unwrap();
        assert!(decode(p.to_str().unwrap(), 224).is_none());
    }
}

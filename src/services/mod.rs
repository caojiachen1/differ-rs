//! Backend services for the differ application.

pub mod image_service;
pub mod cache_service;
pub mod similarity_service;

use std::sync::{Arc, atomic::{AtomicBool, Ordering}};

/// One flag per operation. A later request never resets an earlier flag.
#[derive(Clone, Default)]
pub struct Cancellation(Arc<AtomicBool>);

impl Cancellation {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Relaxed);
    }

    pub fn requested(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    pub fn check(&self) -> Result<(), String> {
        if self.requested() { Err("已取消".into()) } else { Ok(()) }
    }
}

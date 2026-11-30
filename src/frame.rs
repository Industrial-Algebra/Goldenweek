// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Presentation-frame lifecycle for Goldenweek.
//!
//! A [`Frame`] grants exclusive access to one swapchain image between
//! acquisition and presentation. Backends store the acquired-image state in an
//! opaque [`FrameInner`] behind the handle.

use std::ffi::c_void;

/// Handle to an acquired presentation frame.
///
/// Created by a backend's frame acquisition (e.g.
/// `vulkan::VulkanBackend::acquire_frame`). Record draw calls into it, then
/// display it via the backend's present operation, which consumes the frame.
///
/// A frame holds exclusive access to one swapchain image for the duration of
/// its lifetime. Dropping a frame without presenting it returns the image to
/// the swapchain (it is simply not displayed).
///
/// # Drop behaviour
///
/// Present consumes the frame by value; the backend implementation nulls out
/// the raw handle so the subsequent `Drop` is a no-op. For an unpresented
/// frame, `Drop` releases the acquired-image state.
pub struct Frame {
    pub(crate) raw: *mut c_void,
    pub(crate) drop_fn: fn(*mut c_void),
}

impl std::fmt::Debug for Frame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Frame").field("raw", &self.raw).finish()
    }
}

// Safety: a frame owns exclusive access to a swapchain image. While it is
// alive no other frame references the same image, and draw/present operate
// through the backend's command stream. Send is sound because the backend
// serialises command recording; Sync is intentionally NOT implemented — two
// threads must not record into the same frame concurrently.
unsafe impl Send for Frame {}

impl Drop for Frame {
    fn drop(&mut self) {
        (self.drop_fn)(self.raw);
    }
}

/// Backend-supplied state carried by an acquired [`Frame`].
///
/// Backend-agnostic box: each backend adds its variant behind the same
/// gate as its module, and [`Frame::raw`] holds a `Box<FrameInner>`.
/// `pub(crate)` — never crosses the crate boundary.
#[cfg(any(
    all(feature = "vulkan", not(target_os = "macos")),
    all(feature = "metal", target_os = "macos")
))]
pub(crate) enum FrameInner {
    /// A swapchain image was acquired; `index` identifies it.
    #[cfg(all(feature = "vulkan", not(target_os = "macos")))]
    Acquired {
        /// Swapchain image index.
        index: u32,
    },
    /// A `CAMetalDrawable` and its `MTLCommandBuffer` were acquired.
    ///
    /// `drawable` is +1 owned by the frame (released at present or drop —
    /// an abandoned drawable is simply never shown; Metal recycles it).
    /// `cmd` is +1 owned by the frame until the first flush: `read_pixels`
    /// commits+waits+releases it and nulls the field; `present` then
    /// skips the commit. A frame handed to `present` with `cmd` non-null
    /// is the normal un-read path.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal {
        /// The `CAMetalDrawable` (objc; +1 owned).
        drawable: *mut std::ffi::c_void,
        /// The frame's `MTLCommandBuffer` (objc; +1 owned, or null once
        /// flushed by `read_pixels`).
        cmd: *mut std::ffi::c_void,
    },
}

#[cfg(any(
    all(feature = "vulkan", not(target_os = "macos")),
    all(feature = "metal", target_os = "macos")
))]
impl Frame {
    /// Wrap backend state into a frame handle.
    pub(crate) fn from_inner(inner: FrameInner) -> Self {
        Self {
            raw: Box::into_raw(Box::new(inner)) as *mut std::ffi::c_void,
            drop_fn: drop_frame_inner,
        }
    }

    /// Peek at the acquired swapchain image index without consuming it.
    ///
    /// Useful for logging, multi-image strategies, or addressing the image
    /// in custom readback paths (`read_pixels` itself takes the frame, so
    /// ordinary verification does not need this). Returns `None` if the
    /// frame was already presented (handle null).
    #[cfg(all(feature = "vulkan", not(target_os = "macos")))]
    #[must_use]
    pub fn peek_index(&self) -> Option<u32> {
        if self.raw.is_null() {
            return None;
        }
        // Safety: `raw` points at a live `FrameInner` produced by
        // `from_inner`; reading without taking is safe while the frame lives.
        let inner = unsafe { &*(self.raw as *const FrameInner) };
        match *inner {
            FrameInner::Acquired { index } => Some(index),
        }
    }

    /// Take the acquired image index, nulling the handle so the frame's
    /// subsequent `Drop` is a no-op.
    ///
    /// Returns `None` if the frame was already presented (handle null).
    #[cfg(all(feature = "vulkan", not(target_os = "macos")))]
    pub(crate) fn take_index(&mut self) -> Option<u32> {
        if self.raw.is_null() {
            return None;
        }
        // Safety: `raw` was produced by `Box::into_raw(Box::new(FrameInner))`
        // in `from_inner` and has not been taken (non-null).
        let inner = unsafe { Box::from_raw(self.raw as *mut FrameInner) };
        self.raw = std::ptr::null_mut();
        match *inner {
            FrameInner::Acquired { index } => Some(index),
        }
    }

    /// Borrow the Metal frame's state without consuming it (readback path).
    ///
    /// `None` if the frame was already presented (handle null).
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn peek_metal(&self) -> Option<(*mut std::ffi::c_void, *mut std::ffi::c_void)> {
        if self.raw.is_null() {
            return None;
        }
        // Safety: `raw` is a live `Box<FrameInner>` for the frame's lifetime.
        let inner = unsafe { &*(self.raw as *const FrameInner) };
        match *inner {
            FrameInner::Metal { drawable, cmd } => Some((drawable, cmd)),
        }
    }

    /// Mutably borrow the Metal frame's state (readback's flush sets
    /// `cmd` to null in place; no take).
    ///
    /// `None` if the frame was already presented (handle null).
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn with_metal<R>(
        &self,
        f: impl FnOnce(&mut *mut std::ffi::c_void, &mut *mut std::ffi::c_void) -> R,
    ) -> Option<R> {
        if self.raw.is_null() {
            return None;
        }
        // Safety: `raw` is a live `Box<FrameInner>` for the frame's lifetime;
        // the frame is borrowed exclusively for the closure's duration and
        // the backend serialises every access through `&Frame`/`&mut Frame`.
        let inner = unsafe { &mut *(self.raw as *mut FrameInner) };
        match inner {
            FrameInner::Metal { drawable, cmd } => Some(f(drawable, cmd)),
        }
    }

    /// Take the Metal frame's `(drawable, cmd)`, nulling the handle so the
    /// frame's subsequent `Drop` is a no-op. The +1s transfer to the caller.
    ///
    /// `None` if the frame was already presented (handle null).
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn take_metal(&mut self) -> Option<(*mut std::ffi::c_void, *mut std::ffi::c_void)> {
        if self.raw.is_null() {
            return None;
        }
        // Safety: `raw` was produced by `Box::into_raw(Box::new(FrameInner))`
        // in `from_inner` and has not been taken (non-null).
        let inner = unsafe { Box::from_raw(self.raw as *mut FrameInner) };
        self.raw = std::ptr::null_mut();
        match *inner {
            FrameInner::Metal { drawable, cmd } => Some((drawable, cmd)),
        }
    }
}

/// Drop function stored in [`Frame`] — drops the `Box<FrameInner>`.
///
/// A Metal frame dropped unpresented releases both of its +1s (the
/// drawable is never shown — Metal recycles it; the command buffer is
/// discarded uncommitted).
#[cfg(any(
    all(feature = "vulkan", not(target_os = "macos")),
    all(feature = "metal", target_os = "macos")
))]
fn drop_frame_inner(raw: *mut std::ffi::c_void) {
    if !raw.is_null() {
        // Safety: `raw` was produced by `Box::into_raw` in `from_inner`.
        unsafe {
            let inner = Box::from_raw(raw as *mut FrameInner);
            #[cfg(all(feature = "metal", target_os = "macos"))]
            // On macOS + `metal` the `Metal` variant is the only one
            // compiled, so the `if let` is irrefutable there by design.
            #[allow(irrefutable_let_patterns)]
            if let FrameInner::Metal { drawable, cmd } = *inner {
                // Release the frame's +1s; `release_objc` is a no-op on
                // null (cmd may already be flushed).
                crate::metal::release_objc(drawable);
                crate::metal::release_objc(cmd);
            }
            drop(inner);
        }
    }
}

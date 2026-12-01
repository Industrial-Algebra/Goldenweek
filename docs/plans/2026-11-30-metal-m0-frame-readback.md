# M0 — MetalBackend: device borrow, CAMetalLayer surface, frame, readback (generation contract)

**Date:** 2026-11-30 · **Branch:** `feature/metal-m0-frame` · **Status:** **dispatched, verified, reviewed** (PR #22) — a RECORD, not a live template

> **This contract is a record of what was dispatched and how it was
> corrected.** The verbatim `src/metal.rs` block below is synchronised to
> the merged source (review r2 P2: a stale block still carried the
> cached-extent readback and would have reintroduced the r1 P1 SIGABRT if
> copied). For new work, read `src/metal.rs` itself — the code is the
> truth; this file is the decision history (D1–D6) and the probed facts.
**Written from:** Hantaro (M5 Max) per `2026-11-29-metal-arc-handoff.md`.
**Coordination:** touches `src/metal.rs` (new), `src/frame.rs`, `src/lib.rs`,
`Cargo.toml`, `.github/workflows/ci.yml`, `README.md`, `CHANGELOG.md`. Does
**not** touch `src/vulkan.rs` (Rindler session's file). Every `frame.rs` /
`lib.rs` change is additive and compiles unchanged under `--features vulkan`
on Linux.

**Unit:** M0 — the Metal frame loop + the ADR 0002 readback primitive.
**Depends on:** zunesha **0.3.0 as published on crates.io** — verified
2026-11-30 to expose `metal::MetalDevice` (`init`, `raw_device`,
`command_queue` all resolve and run on the M5). Does NOT need
`MetalDevice::owns_buffer` (confirmed absent from 0.3.0; that is M4′ —
Zunesha PR #24, which needs a zunesha release first).
**Followed by:** M1′ (pipeline compile + validation), M2′ (draw matrix,
depth, blend), M3′ (textures), M4′ (instanced + import), M5′ (macOS
clippy/doc/fmt jobs, book pages).

## What M0 proves

A `MetalBackend` over the borrowed Zunesha `MetalDevice` acquires a drawable
from a caller-owned `CAMetalLayer`, clears it, and reads the clear colour
back — the Metal half of ADR 0002's verification primitive. Nothing is drawn
yet (M1′/M2′); the other trait methods return `NoBackend` so the trait is
total and a backend-less build is unchanged.

## Probed facts (Hantaro, 2026-11-30 — do not re-derive; trust these)

Established by a standalone objc FFI probe on the M5 before this contract.
Every one of these was observed, not inferred:

1. **Headless `CAMetalLayer` works.** `[CAMetalLayer layer]` + `setDevice:`
   + `setPixelFormat:` + `setFramebufferOnly:NO` + `setDrawableSize:` — no
   view, no window — yields `nextDrawable`, renders, commits, and
   `present`s without error.
2. **`MTLPixelFormatBGRA8Unorm == 80`.** (`RGBA8Unorm == 70`.) **Not 115** —
   115 is an XR (extended-range 64-bit) format; reading it as BGRA8 yields
   garbage bytes that masquerade as an ABI bug. With 80, a
   `(0.1, 0.1, 0.1, 1.0)` clear reads back **exactly `[26, 26, 26, 255]`**
   (B, G, R, A) — byte-identical to the Vulkan side's ADR 0002 reference.
3. **`MTLClearColor` is four `f64`.** `msg_send!` with a `#[repr(C)]`
   `struct { r: f64, g: f64, b: f64, a: f64 }` is correct (ARM64
   homogeneous-double aggregate). `[f32; 4]` yields a silent **black**
   clear with no error. Verified against a direct `extern "C"`
   `objc_msgSend` with Metal's exact prototype — identical bytes.
4. **Readback path:** `MTLBlitCommandEncoder copyFromTexture:…toBuffer:` into
   a Shared (`options: 0`) `MTLBuffer`, then `contents()`.
   `destinationBytesPerRow` **must be ≥ 256** — Metal asserts
   `bytes_per_row >= used_bytes_per_row` otherwise (observed). Row stride is
   therefore `round_up(width * 4, 256)`; `read_pixels` de-strides to tightly
   packed `w*h*4`.
5. **Struct ABI for blits:** `MTLOrigin` / `MTLSize` are `#[repr(C)]`
   structs of 3 × `u64` passed by value. `CGSize` is two `f64`.
6. **Drawable textures are `MTLStorageModePrivate`** (plain textures are
   Shared). The blit handles this; no CPU mapping of the drawable exists.
   Drawable texture `usage` is `23` (render + shader + pixelFormatView) —
   the blit is legal.
7. **Zunesha ADR 0004 §4:** the `MTLCommandQueue` is documented thread-safe;
   `MetalDevice::command_queue()` hands out the raw queue. No queue lock.

## Design decisions (settled — do not re-litigate)

**D1 — The frame owns the drawable AND the command buffer.**
`FrameInner::Metal { drawable, cmd }`. Both are +1 (retained past the
acquire pool), both released exactly once (present's happy path, or the
frame's drop on an abandoned frame). *Rejected:* a backend-side
`HashMap<drawable, cmd>` keyed by pointer — a leak magnet (abandoned frames
never remove their entry) and a back-reference the opaque `Frame` cannot
carry. Carrying `cmd` in the frame is the zero-map design and is the seam
M1′–M4′ need: `draw` takes the frame's `cmd` to encode into.

**D2 — No `FrameState` mutex.** The handoff asks for the frame lifecycle
"designed, not copied". Metal's answer: `MTLCommandQueue` is thread-safe
(ADR 0004 §4) so there is no queue lock; the **`&mut Frame` is the
exclusivity proof** (the trait's documented contract). `present` does
`commit → waitUntilCompleted → present` — the trait's "blocks until it is
safe to begin the next frame" — so the next acquire is always safe. No
invented lock. (The Vulkan side's `RenderState`/`RenderPhase` machine exists
because Vulkan's queue is externally synchronised and its fence/semaphore
pairing is fallible; neither is true here.) **Do NOT lean on a drawable
pool bound:** measured on the M5, a headless layer hands out 10+
unpresented drawables before `nextDrawable` returns nil — the "pool of 3"
is not a limit on this OS (review r1 P2 corrected the first test that
assumed it). The frame contract is purely ownership: +1s released at
present or drop.

**D3 — `read_pixels` flushes once, marks the frame flushed.** First call:
`commit + waitUntilCompleted` the frame's cmd, **release** the cmd, set
`FrameInner::Metal { cmd: null }`. Subsequent calls see null → straight to
the blit (a second, transient command buffer). `present` sees null cmd →
skips commit/wait, just `present`s the drawable. Repeatable, no double
commit, no double release.

**D4 — `init_metal`, not an `init` overload.** Rust has no overloads; the
existing `init` is vulkan-gated and documented as "the Vulkan render
backend". A distinct name keeps both docs truthful on both platforms.

**D5 — The macOS CI job lands in M0, not M5′.** `read_pixels` is M0's gate
and only Hantaro can run it; a contract whose acceptance test cannot run in
CI is not a contract. M5′ keeps clippy/doc/fmt on macOS.

**D6 — `read_pixels` takes its dimensions from the drawable's texture,
never from the backend's configured extent.** (Review r1 P1.) A
`CAMetalLayer` is a shared, mutable object: the caller, or a second backend
over the same layer, can resize it after construction. The cached extent
is what this backend *asked for*; `texture.width/height` is the only truth
at blit time. A stale extent encoded an out-of-bounds copy (SIGABRT under
`MTL_DEBUG_LAYER=1`). Regression: `readback_follows_layer_resized_after_construction`.

## Files

- `Cargo.toml` — EDIT (exact below).
- `src/metal.rs` — CREATE (verbatim below).
- `src/lib.rs` — EDIT (additive; exact below).
- `src/frame.rs` — EDIT (additive; exact below).
- `.github/workflows/ci.yml` — EDIT (exact below).
- `README.md` — EDIT (exact below).
- `CHANGELOG.md` — EDIT (exact below).
- `src/vulkan.rs`, `src/error.rs`, `docs/`, `examples/` — OUT OF BOUNDS.
  No new crates beyond `objc`. Apache-2.0 SPDX header on `src/metal.rs`.

## Cargo.toml (exact)

Replace the `metal = []` line with:

```toml
metal = ["dep:objc", "dep:zunesha", "zunesha/metal"]
```

Replace the `[target.'cfg(any(target_os = "linux", target_os = "windows"))'.dependencies]`
block's contents so that BOTH target blocks read:

```toml
[target.'cfg(target_os = "macos")'.dependencies]
objc = { version = "0.2", optional = true }
zunesha = { version = "0.3", optional = true }

[target.'cfg(any(target_os = "linux", target_os = "windows"))'.dependencies]
ash = { version = "0.38", optional = true }
zunesha = { version = "0.3", optional = true }
```

(Keep the comments above each block; update the Metal comment to say the
backend has landed.) Rationale: `--features metal` must *resolve* on Linux
CI; zunesha's `metal` module is itself `cfg(all(metal, macos))`, so nothing
Metal is compiled there — the feature merely resolves.

## src/lib.rs (exact edits)

**(a)** Directly under the existing `#[cfg(all(feature = "vulkan", not(target_os = "macos")))] pub mod vulkan;`:

```rust
#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;
```

**(b)** Directly under the existing vulkan `pub fn init<'a>(…)` function:

```rust
/// Construct the Metal render backend over a borrowed Zunesha device and an
/// external `CAMetalLayer` surface.
///
/// The Metal twin of the [`init`](crate::init) above (distinct name: Rust
/// has no overloads). The device is borrowed (shared with Borsalino); the
/// surface is caller-owned and must have been created on the same
/// `MTLDevice` as `device.raw_device()` — validated by the constructor,
/// which refuses with [`GraphicsError::InitFailed`] on mismatch.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn init_metal<'a>(
    device: &'a zunesha::metal::MetalDevice,
    surface: SurfaceHandle,
) -> Result<metal::MetalBackend<'a>> {
    metal::MetalBackend::new(device, surface)
}
```

**(c)** In the crate docs "Backends" table, replace the `metal` row's two
status cells so the row reads (keep the column count; accept rustfmt's wrap):

```
//! | `metal`  | macOS          | 🚧 frame loop + readback (M0); pipelines/draw land M1′–M2′  |
```

**(d)** In the "Status" paragraph, replace `Pre-release. The trait surface is stabilising; backends land in v0.2.` with:

```
//! Pre-release. The trait surface is stabilising. The Vulkan backend is
//! complete; the Metal backend is landing in milestones (M0: frame loop +
//! readback).
```

**(e)** `NoBackendStub` — **no change in M0.** The trait's
`import_zunesha_buffer` is vulkan-gated; its Metal twin is a trait-surface
change that ships in M4′ with `owns_buffer`. (Recorded for M4′: the stub's
Metal import returns `ImportRejected { message, buffer }` exactly like the
vulkan one.)

## src/frame.rs (exact — full final content of everything after the `Frame` type's `Drop` impl)

Replace everything from `/// Backend-supplied state carried by an acquired [`Frame`].`
to end-of-file with:

```rust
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
    pub(crate) fn peek_metal(&self) -> Option<(std::ffi::c_void, std::ffi::c_void)> {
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
    pub(crate) fn take_metal(&mut self) -> Option<(std::ffi::c_void, std::ffi::c_void)> {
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
```

> **Why the cfg is `not(target_os = "macos")` on the vulkan arms, not bare
> `feature = "vulkan"`:** it must mirror `pub mod vulkan`'s gate exactly.
> On macOS with `--features vulkan` the module is not compiled and neither
> is the variant — the `match` stays irrefutable on every config:
> Linux+vulkan → `Acquired` only; macOS+metal → `Metal` only; Linux
> CI `vulkan,metal` → `Acquired` only (`Metal` needs macOS); default →
> neither, the whole block is absent. `vulkan.rs` sees precisely its
> original `FrameInner` and compiles untouched.

> **`peek_metal` returns `(drawable, cmd)` by value; the pointers are
> copies, not ownership.** It exists so `read_pixels` can read the
> drawable pointer for the blit without a mutable borrow.

## src/metal.rs (verbatim — full final content)

```rust
// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

// objc 0.2's `sel_impl!` macro (expanded by every `msg_send!`) still
// references the legacy `cfg(cargo-clippy)` value, which the modern
// check-cfg lint flags. The reference originates upstream, not here.
// (Same absorption as Zunesha `src/metal.rs`.)
#![allow(unexpected_cfgs)]

//! Metal render backend (macOS, `metal` feature) — M0: the frame loop and
//! the ADR 0002 readback primitive.
//!
//! Built over the Zunesha `MetalDevice` substrate (Zunesha ADR 0004): the
//! device and its `MTLCommandQueue` are **borrowed**, never owned — the
//! same device Borsalino computes on. Goldenweek adds only what rendering
//! needs: a `CAMetalLayer` surface it does not own, one command buffer +
//! render encoder per frame, and the blit-based readback every example
//! self-verifies with.
//!
//! ## objc discipline (mirrors Borsalino `src/metal.rs` + Zunesha ADR 0004 §5)
//!
//! - Every objc-minting path runs inside `objc::rc::autoreleasepool`.
//! - Release only `new`/`copy`/`retain` products, exactly once. Autoreleased
//!   (+0) returns (`commandBuffer`, encoders, `nextDrawable`) are never
//!   released — EXCEPT `nextDrawable`'s result and the frame's command
//!   buffer, which must outlive their pool: each gets one `retain` (+1)
//!   and the frame releases it exactly once at present or drop.
//! - `contents()` is a borrowed pointer, never an objc object.
//! - Failure paths release what they own.
//!
//! ## Frame discipline (the handoff's "design, don't copy" item)
//!
//! Zunesha ADR 0004 §4: `MTLCommandQueue` is documented thread-safe, so
//! there is **no queue lock** (the Vulkan backend's `QUEUE_LOCK`/caller-
//! locks machinery exists because Vulkan queues are externally
//! synchronised — not true here). Exclusivity is the **`&mut Frame`**: the
//! trait's own contract, and the only proof needed. `present` runs `commit
//! → waitUntilCompleted → present`, so when it returns the next acquire is
//! safe — the trait's "blocks until it is safe to begin the next frame",
//! with no invented lock.
//!
//! There is NO drawable-count bound to lean on: measured on the M5
//! (macOS, 2026-11-30), a headless layer hands out 10+ unpresented
//! drawables before `nextDrawable` returns nil (the "pool of 3" often
//! cited is not a limit on this OS). The frame contract is therefore purely
//! ownership: a `Frame` owns its +1s and releases them at present or drop
//! (`dropped_frame_releases_its_plus_ones` observes the release directly —
//! an earlier test that inferred it from pool exhaustion was blind to a
//! leak, review r1 P2).
//!
//! ## What M0 does NOT do
//!
//! No pipelines, no draws, no textures, no import — those trait methods
//! return [`GraphicsError::NoBackend`] until M1′–M4′.

use crate::frame::FrameInner;
use crate::{Frame, GraphicsError, Result, SurfaceHandle};
use std::ffi::c_void;

use objc::runtime::Object;
use objc::{class, msg_send, sel, sel_impl};

// ── Framework links ───────────────────────────────────────────────

#[link(name = "Metal", kind = "framework")]
#[link(name = "QuartzCore", kind = "framework")]
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

// ── objc helpers (Borsalino's shapes) ─────────────────────────────

/// Cast a raw objc object pointer for `msg_send!`.
unsafe fn obj(ptr: *mut c_void) -> *const Object {
    ptr as *const Object
}

/// Release an objc object's +1 (no-op on null). `pub(crate)` so
/// `frame::drop_frame_inner` can release a Metal frame's +1s.
pub(crate) fn release_objc(ptr: *mut c_void) {
    if !ptr.is_null() {
        // Safety: the caller holds +1 on a live objc object (or null).
        unsafe {
            let _: () = msg_send![obj(ptr), release];
        }
    }
}

/// Read an `NSString` into a Rust `String` ("(null)" for null).
unsafe fn nsstring_read(ns: *mut c_void) -> String {
    let utf8: *const std::os::raw::c_char = unsafe { msg_send![obj(ns), UTF8String] };
    if utf8.is_null() {
        return "(null)".into();
    }
    unsafe { std::ffi::CStr::from_ptr(utf8) }
        .to_string_lossy()
        .into_owned()
}

/// Read an `NSError*` out-param into its `localizedDescription`.
unsafe fn nserror_read(err: *mut c_void) -> String {
    if err.is_null() {
        return "(no error object)".into();
    }
    let d: *mut c_void = unsafe { msg_send![obj(err), localizedDescription] };
    unsafe { nsstring_read(d) }
}

// ── Metal struct ABI (by-value on ARM64 — must be #[repr(C)]) ─────

/// `MTLClearColor` — FOUR `f64`, NOT `f32` (a `[f32; 4]` clear is silently
/// black; probed on M5, 2026-11-30).
#[repr(C)]
#[derive(Clone, Copy)]
struct ClearColor {
    r: f64,
    g: f64,
    b: f64,
    a: f64,
}

/// `MTLOrigin`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Origin {
    x: u64,
    y: u64,
    z: u64,
}

/// `MTLSize`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Size {
    w: u64,
    h: u64,
    d: u64,
}

/// `CGSize` — two `f64` (QuartzCore).
#[repr(C)]
#[derive(Clone, Copy)]
struct CGSize {
    w: f64,
    h: f64,
}

/// `MTLPixelFormatBGRA8Unorm`. **80** — not 115 (an XR format; see the
/// module docs). Matches the Vulkan side's `B8G8R8A8` readback order, so
/// ADR 0002's channel-order-symmetric assertions hold unchanged.
const PIXEL_FORMAT_BGRA8_UNORM: u64 = 80;
/// `MTLLoadActionClear`.
const LOAD_ACTION_CLEAR: u64 = 2;
/// `MTLStoreActionStore`.
const STORE_ACTION_STORE: u64 = 1;
/// `MTLStorageModeShared` — buffer `options` value.
const STORAGE_MODE_SHARED: u64 = 0;
/// `MTLCommandBufferStatusCompleted`.
const CMD_STATUS_COMPLETED: u64 = 4;
/// Metal's minimum blit row pitch (bytes). `copyFromTexture:…toBuffer:`
/// asserts `bytes_per_row >= used_bytes_per_row`; the drawable is Private
/// so this is the only readback door.
const MIN_BYTES_PER_ROW: u64 = 256;
/// The default drawable extent (the Vulkan side's default is 256×256 too).
const DEFAULT_EXTENT: u64 = 256;
/// The frame clear — ADR 0002's reference background, identical on Vulkan.
const CLEAR_COLOR: ClearColor = ClearColor {
    r: 0.1,
    g: 0.1,
    b: 0.1,
    a: 1.0,
};

/// Round `n` up to a multiple of `align` (`align > 0`).
const fn round_up(n: u64, align: u64) -> u64 {
    n.div_ceil(align) * align
}

// ── The backend ───────────────────────────────────────────────────

/// The Metal render backend over a borrowed Zunesha device.
///
/// Construct with [`crate::init_metal`] (or [`MetalBackend::new`]). The
/// `SurfaceHandle::MetalLayer` must be a `CAMetalLayer*` created on the
/// same `MTLDevice` as `device.raw_device()`; the constructor validates the
/// match and configures the layer (pixel format BGRA8, `framebufferOnly =
/// NO` so readback is legal, drawable size). See the module docs for the
/// frame discipline — there is deliberately no lock beyond the `&mut
/// Frame`.
pub struct MetalBackend<'a> {
    /// The borrowed Zunesha device — never owned, never released.
    ///
    /// Load-bearing even though unread after construction: it pins the
    /// borrow (`'a`), so the raw device/queue pointers above cannot
    /// outlive it.
    #[allow(dead_code)]
    device: &'a zunesha::metal::MetalDevice,
    /// The raw `MTLDevice` (a borrowed pointer; validity = `device`'s).
    raw_device: *mut c_void,
    /// The raw `MTLCommandQueue` (borrowed from Zunesha; never released).
    queue: *mut c_void,
    /// The caller's `CAMetalLayer` (borrowed; never retained, never
    /// released — the [`SurfaceHandle`] safety contract: it outlives the
    /// backend).
    layer: *mut c_void,
    /// Drawable extent (width, height) configured on the layer.
    extent: (u64, u64),
}

impl<'a> MetalBackend<'a> {
    /// Construct the backend over a borrowed Zunesha device and an external
    /// `CAMetalLayer` surface.
    ///
    /// Validates the layer's `device` is `device.raw_device()` (refuses with
    /// [`GraphicsError::InitFailed`] otherwise — a layer on a different
    /// `MTLDevice` cannot be rendered to from this one), then configures the
    /// layer for BGRA8 readback. A bare layer (`drawableSize` 0×0) gets the
    /// default 256×256 extent; otherwise its current size is kept.
    pub fn new(
        device: &'a zunesha::metal::MetalDevice,
        surface: SurfaceHandle,
    ) -> Result<MetalBackend<'a>> {
        Self::with_extent(device, surface, None)
    }

    /// [`MetalBackend::new`] with an explicit drawable extent.
    ///
    /// `Some((w, h))` with a zero dimension is refused with
    /// [`GraphicsError::InitFailed`].
    pub fn with_extent(
        device: &'a zunesha::metal::MetalDevice,
        surface: SurfaceHandle,
        extent: Option<(u64, u64)>,
    ) -> Result<MetalBackend<'a>> {
        // On macOS targets the only [`SurfaceHandle`] variant is `MetalLayer`,
        // so this binding is irrefutable.
        let SurfaceHandle::MetalLayer(layer) = surface;
        if layer.is_null() {
            return Err(GraphicsError::InitFailed(
                "SurfaceHandle::MetalLayer is null".into(),
            ));
        }
        let raw_device = device.raw_device();
        if raw_device.is_null() {
            return Err(GraphicsError::InitFailed(
                "Zunesha MetalDevice has a null raw_device".into(),
            ));
        }
        let queue = device.command_queue();
        if queue.is_null() {
            return Err(GraphicsError::InitFailed(
                "Zunesha MetalDevice has a null command_queue".into(),
            ));
        }
        objc::rc::autoreleasepool(|| unsafe {
            // Validate the layer is on OUR device (Metal resources are
            // per-device; a layer on another MTLDevice cannot take this
            // device's drawables).
            let layer_device: *mut c_void = msg_send![obj(layer), device];
            if !std::ptr::eq(layer_device, raw_device) {
                return Err(GraphicsError::InitFailed(
                    "SurfaceHandle::MetalLayer was created on a different MTLDevice than the backend's".into(),
                ));
            }
            // Configure for readback: BGRA8 (matches the Vulkan readback
            // channel order — ADR 0002), framebufferOnly NO (otherwise the
            // drawable's texture may not be blitted).
            let _: () = msg_send![obj(layer), setPixelFormat: PIXEL_FORMAT_BGRA8_UNORM];
            let _: () = msg_send![obj(layer), setFramebufferOnly: false];
            let extent = match extent {
                Some((w, h)) => {
                    if w == 0 || h == 0 {
                        return Err(GraphicsError::InitFailed(
                            "drawable extent must be non-zero".into(),
                        ));
                    }
                    let sz = CGSize {
                        w: w as f64,
                        h: h as f64,
                    };
                    let _: () = msg_send![obj(layer), setDrawableSize: sz];
                    (w, h)
                }
                None => {
                    let sz: CGSize = msg_send![obj(layer), drawableSize];
                    let (w, h) = (sz.w as u64, sz.h as u64);
                    if w == 0 || h == 0 {
                        // A bare layer has drawableSize 0×0; give it the
                        // default rather than fail (the Vulkan side defaults
                        // to 256×256 under undefined caps).
                        let d = CGSize {
                            w: DEFAULT_EXTENT as f64,
                            h: DEFAULT_EXTENT as f64,
                        };
                        let _: () = msg_send![obj(layer), setDrawableSize: d];
                        (DEFAULT_EXTENT, DEFAULT_EXTENT)
                    } else {
                        (w, h)
                    }
                }
            };
            Ok(Self {
                device,
                raw_device,
                queue,
                layer,
                extent,
            })
        })
    }

    /// The drawable extent (width, height).
    #[must_use]
    pub fn extent(&self) -> (u64, u64) {
        self.extent
    }

    /// The raw `MTLCommandQueue` (Zunesha's; borrowed — never release it).
    /// Exposed for the same consumer reasons as `MetalDevice::command_queue`.
    #[must_use]
    pub fn command_queue(&self) -> *mut c_void {
        self.queue
    }

    /// The blit row pitch for a readback row of `width` pixels.
    const fn bytes_per_row(width: u64) -> u64 {
        round_up(width * 4, MIN_BYTES_PER_ROW)
    }

    /// Commit + wait the frame's command buffer, release it, and null the
    /// frame's `cmd` — the one-time flush (D3). Idempotent: a null `cmd`
    /// means already flushed; nothing happens.
    fn flush_frame(&self, frame: &Frame) -> Result<()> {
        let Some(cmd) = frame.peek_metal().map(|(_, c)| c) else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no drawable (already presented?)".into(),
            });
        };
        if cmd.is_null() {
            return Ok(()); // already flushed
        }
        let status = unsafe {
            objc::rc::autoreleasepool(|| {
                let _: () = msg_send![obj(cmd), commit];
                let _: () = msg_send![obj(cmd), waitUntilCompleted];
                let status: u64 = msg_send![obj(cmd), status];
                release_objc(cmd);
                status
            })
        };
        // Null the frame's copy FIRST (whatever the status, the cmd is
        // spent and released — a retry must not double-release), then
        // report.
        frame.with_metal(|_, c| {
            *c = std::ptr::null_mut();
        });
        if status != CMD_STATUS_COMPLETED {
            return Err(GraphicsError::Internal(format!(
                "frame command buffer did not complete (status {status})"
            )));
        }
        Ok(())
    }
}

// A `Result<MetalBackend, _>` is compared in tests (and consumers will
// want it); the borrowed `MetalDevice` is not `Debug`, so print the
// backend's own handles instead.
impl std::fmt::Debug for MetalBackend<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetalBackend")
            .field("raw_device", &self.raw_device)
            .field("queue", &self.queue)
            .field("layer", &self.layer)
            .field("extent", &self.extent)
            .finish_non_exhaustive()
    }
}

// Safety: the backend borrows a `Send + Sync` Zunesha `MetalDevice`, holds
// only objc object pointers (thread-safe per Metal's documentation for
// device/queue/layer), and the layer outlives the backend per the
// SurfaceHandle contract. Frame exclusivity is the `&mut Frame`, not a lock.
unsafe impl Send for MetalBackend<'_> {}
unsafe impl Sync for MetalBackend<'_> {}

impl crate::GraphicsBackend for MetalBackend<'_> {
    fn compile_render_pipeline(
        &self,
        _vertex_entry: &str,
        _vertex_source: &str,
        _fragment_entry: &str,
        _fragment_source: &str,
        _config: &crate::PipelineConfig,
    ) -> Result<crate::RenderPipeline> {
        Err(GraphicsError::NoBackend) // M1′
    }

    fn create_buffer<T: bytemuck::Pod>(&self, _data: &[T]) -> Result<crate::GpuBuffer> {
        Err(GraphicsError::NoBackend) // M1′
    }

    fn create_texture(
        &self,
        _desc: &crate::TextureDesc,
        _data: &[u8],
        _filter: crate::FilterMode,
    ) -> Result<crate::Texture> {
        Err(GraphicsError::NoBackend) // M3′
    }

    fn draw_textured(
        &self,
        _frame: &mut Frame,
        _pipeline: &crate::RenderPipeline,
        _vertices: &crate::GpuBuffer,
        _vertex_count: u32,
        _texture: &crate::Texture,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend) // M3′
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_instanced(
        &self,
        _frame: &mut Frame,
        _pipeline: &crate::RenderPipeline,
        _vertices: &crate::GpuBuffer,
        _instances: &crate::GpuBuffer,
        _vertex_count: u32,
        _instance_count: u32,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend) // M4′
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_instanced_textured(
        &self,
        _frame: &mut Frame,
        _pipeline: &crate::RenderPipeline,
        _vertices: &crate::GpuBuffer,
        _instances: &crate::GpuBuffer,
        _vertex_count: u32,
        _instance_count: u32,
        _texture: &crate::Texture,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend) // M4′
    }

    fn draw(
        &self,
        _frame: &mut Frame,
        _pipeline: &crate::RenderPipeline,
        _vertices: &crate::GpuBuffer,
        _vertex_count: u32,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend) // M2′
    }

    /// Acquire the next frame: a drawable (+1), a command buffer (+1), a
    /// render pass that clears to the ADR 0002 reference colour, and the
    /// encoder ended so the frame is immediately flushable.
    fn acquire_frame(&self) -> Result<Frame> {
        objc::rc::autoreleasepool(|| unsafe {
            // `nextDrawable` returns an autoreleased (+0) object in modern
            // Metal; retain it so the frame owns it past this pool.
            let drawable: *mut c_void = msg_send![obj(self.layer), nextDrawable];
            if drawable.is_null() {
                return Err(GraphicsError::AcquireFailed {
                    message: "nextDrawable returned nil (layer has no drawable available)".into(),
                });
            }
            let _: () = msg_send![obj(drawable), retain];
            let texture: *mut c_void = msg_send![obj(drawable), texture];
            if texture.is_null() {
                release_objc(drawable);
                return Err(GraphicsError::AcquireFailed {
                    message: "CAMetalDrawable.texture is nil".into(),
                });
            }

            // The frame's command buffer: autoreleased (+0) — retained +1
            // because it must outlive this pool.
            let cmd: *mut c_void = msg_send![obj(self.queue), commandBuffer];
            if cmd.is_null() {
                release_objc(drawable);
                return Err(GraphicsError::AcquireFailed {
                    message: "commandBuffer returned nil".into(),
                });
            }
            let _: () = msg_send![obj(cmd), retain];

            // The render pass: one colour attachment, clear, store. The
            // descriptor and encoder are autoreleased (+0) — never released.
            let rpd: *mut c_void = msg_send![class!(MTLRenderPassDescriptor), renderPassDescriptor];
            let attachments: *mut c_void = msg_send![obj(rpd), colorAttachments];
            let attachment: *mut c_void =
                msg_send![obj(attachments), objectAtIndexedSubscript: 0u64];
            let _: () = msg_send![obj(attachment), setTexture: texture];
            let _: () = msg_send![obj(attachment), setLoadAction: LOAD_ACTION_CLEAR];
            let _: () = msg_send![obj(attachment), setStoreAction: STORE_ACTION_STORE];
            let _: () = msg_send![obj(attachment), setClearColor: CLEAR_COLOR];
            let encoder: *mut c_void = msg_send![obj(cmd), renderCommandEncoderWithDescriptor: rpd];
            if encoder.is_null() {
                release_objc(cmd);
                release_objc(drawable);
                return Err(GraphicsError::AcquireFailed {
                    message: "renderCommandEncoderWithDescriptor returned nil".into(),
                });
            }
            let _: () = msg_send![obj(encoder), endEncoding];

            // The frame owns both +1s (released by `present`, or by its
            // drop if abandoned).
            Ok(Frame::from_inner(FrameInner::Metal { drawable, cmd }))
        })
    }

    /// Commit (if not yet flushed by `read_pixels`), wait for completion
    /// — the trait's "safe to acquire the next frame" — then present.
    /// Consumes the frame; both +1s are released here.
    fn present(&self, mut frame: Frame) -> Result<()> {
        let (drawable, cmd) = frame
            .take_metal()
            .ok_or_else(|| GraphicsError::PresentFailed {
                message: "frame has no drawable (already presented?)".into(),
            })?;
        objc::rc::autoreleasepool(|| unsafe {
            let mut failed: Option<GraphicsError> = None;
            if !cmd.is_null() {
                let _: () = msg_send![obj(cmd), commit];
                let _: () = msg_send![obj(cmd), waitUntilCompleted];
                let status: u64 = msg_send![obj(cmd), status];
                if status != CMD_STATUS_COMPLETED {
                    let err: *mut c_void = msg_send![obj(cmd), error];
                    failed = Some(GraphicsError::PresentFailed {
                        message: format!(
                            "command buffer did not complete (status {status}): {}",
                            nserror_read(err)
                        ),
                    });
                }
            }
            // Present only on success; always release both +1s.
            if failed.is_none() {
                let _: () = msg_send![obj(drawable), present];
            }
            release_objc(cmd);
            release_objc(drawable);
            match failed {
                Some(e) => Err(e),
                None => Ok(()),
            }
        })
    }
}

impl MetalBackend<'_> {
    /// Read the frame's drawable back, de-strided to tightly packed
    /// `w*h*4` bytes, row-major, BGRA (matching the Vulkan readback's
    /// channel order — ADR 0002's assertions are channel-order-symmetric).
    ///
    /// Call between acquire and present. Flushes the frame's recording
    /// (commit + wait, once — see D3), then runs a **second**, transient
    /// command buffer for the blit so the frame's own state is not
    /// disturbed. Repeatable on the same un-presented frame: the first
    /// call flushes; later calls go straight to the blit.
    pub fn read_pixels(&self, frame: &Frame) -> Result<Vec<u8>> {
        self.flush_frame(frame)?;
        let Some((drawable, _)) = frame.peek_metal() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no drawable (already presented?)".into(),
            });
        };
        // The drawable's texture is the ONLY truth about the frame's size.
        // `self.extent` is what this backend asked the layer for at
        // construction; a shared layer can have been resized since (review
        // r1 P1 — a stale extent made the blit encode an out-of-bounds copy).
        let (w, h) = unsafe {
            let texture: *mut c_void = msg_send![obj(drawable), texture];
            let w: u64 = msg_send![obj(texture), width];
            let h: u64 = msg_send![obj(texture), height];
            (w, h)
        };
        if w == 0 || h == 0 {
            return Err(GraphicsError::Internal(
                "drawable texture reports a zero extent".into(),
            ));
        }
        let row = Self::bytes_per_row(w) as usize;
        let len = row
            .checked_mul(h as usize)
            .ok_or_else(|| GraphicsError::Internal("readback size overflows".into()))?;
        unsafe {
            objc::rc::autoreleasepool(|| -> Result<Vec<u8>> {
                let staging: *mut c_void = msg_send![
                    obj(self.raw_device),
                    newBufferWithLength: len as u64
                    options: STORAGE_MODE_SHARED
                ];
                if staging.is_null() {
                    return Err(GraphicsError::BufferCreationFailed {
                        message: format!("failed to allocate a {len}-byte readback buffer"),
                    });
                }
                let texture: *mut c_void = msg_send![obj(drawable), texture];
                let cmd: *mut c_void = msg_send![obj(self.queue), commandBuffer];
                if cmd.is_null() {
                    release_objc(staging);
                    return Err(GraphicsError::Internal(
                        "readback commandBuffer returned nil".into(),
                    ));
                }
                let blit: *mut c_void = msg_send![obj(cmd), blitCommandEncoder];
                if blit.is_null() {
                    release_objc(staging);
                    return Err(GraphicsError::Internal(
                        "readback blitCommandEncoder returned nil".into(),
                    ));
                }
                let _: () = msg_send![
                    obj(blit),
                    copyFromTexture: texture
                    sourceSlice: 0u64
                    sourceLevel: 0u64
                    sourceOrigin: Origin { x: 0, y: 0, z: 0 }
                    sourceSize: Size { w, h, d: 1 }
                    toBuffer: staging
                    destinationOffset: 0u64
                    destinationBytesPerRow: row as u64
                    destinationBytesPerImage: len as u64
                ];
                let _: () = msg_send![obj(blit), endEncoding];
                let _: () = msg_send![obj(cmd), commit];
                let _: () = msg_send![obj(cmd), waitUntilCompleted];
                let status: u64 = msg_send![obj(cmd), status];
                if status != CMD_STATUS_COMPLETED {
                    let err: *mut c_void = msg_send![obj(cmd), error];
                    let e = GraphicsError::Internal(format!(
                        "readback command buffer did not complete (status {status}): {}",
                        nserror_read(err)
                    ));
                    release_objc(staging);
                    return Err(e);
                }
                // Copy out, de-striding. `contents()` is a borrowed
                // pointer — never released. The blit wrote `len` bytes
                // (`h` rows of `row`), so the read below is in bounds.
                let contents: *mut c_void = msg_send![obj(staging), contents];
                let src = std::slice::from_raw_parts(contents as *const u8, len);
                let mut out = Vec::with_capacity((w * h * 4) as usize);
                for y in 0..h as usize {
                    let s = y * row;
                    out.extend_from_slice(&src[s..s + (w * 4) as usize]);
                }
                release_objc(staging);
                Ok(out)
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // `acquire_frame`/`present` live on the trait; `MetalDevice::init_with`
    // lives on zunesha's `Device` trait.
    use crate::GraphicsBackend;
    use serial_test::serial;
    use zunesha::Device as _;

    /// The test rig: a Zunesha Metal device + a headless `CAMetalLayer`
    /// (no window — the Metal headless story, ADR 0002). Field order is
    /// drop order: the layer is released before the device.
    struct Rig {
        device: zunesha::metal::MetalDevice,
        layer: *mut c_void,
    }

    impl Rig {
        /// Acquire a device for tests: skip politely on machines without
        /// one, but FAIL hard when `GOLDENWEEK_REQUIRE_METAL` is set — the
        /// macOS CI job sets it, so that job can never pass without
        /// touching a real device (Zunesha's `ZUNESHA_REQUIRE_METAL`
        /// pattern, ported). `GOLDENWEEK_TEST_DEVICE` pins a device-name
        /// substring (ADR 0002); the M5 is "Apple".
        fn new() -> Option<Self> {
            let mut request = zunesha::InitRequest::prefer_graphics();
            if let Ok(hint) = std::env::var("GOLDENWEEK_TEST_DEVICE") {
                request = request.with_device_hint(hint);
            }
            let device = match zunesha::metal::MetalDevice::init_with(request) {
                Ok(d) => d,
                Err(e) => {
                    assert!(
                        !std::env::var("GOLDENWEEK_REQUIRE_METAL").is_ok(),
                        "GOLDENWEEK_REQUIRE_METAL is set but Metal init failed: {e}"
                    );
                    eprintln!("skipping: no Metal device ({e})");
                    return None;
                }
            };
            // +1 from the `layer` class-factory method — the rig owns it.
            let layer: *mut c_void = unsafe {
                objc::rc::autoreleasepool(|| {
                    let l: *mut c_void = msg_send![class!(CAMetalLayer), layer];
                    let _: () = msg_send![obj(l), setDevice: device.raw_device()];
                    l
                })
            };
            Some(Self { device, layer })
        }

        fn surface(&self) -> SurfaceHandle {
            SurfaceHandle::MetalLayer(self.layer)
        }

        /// Build a backend borrowing this rig's device at 64×64.
        fn backend(&self) -> MetalBackend<'_> {
            MetalBackend::with_extent(&self.device, self.surface(), Some((64, 64)))
                .expect("MetalBackend::with_extent")
        }
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            release_objc(self.layer);
        }
    }

    /// Two acquire→present cycles succeed on one backend (the loop is
    /// reusable; `present`'s wait makes the second acquire safe).
    #[test]
    #[serial]
    fn acquire_present_roundtrip_and_reuse() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        assert_eq!(backend.extent(), (64, 64));
        let frame = backend.acquire_frame().expect("acquire_frame");
        backend.present(frame).expect("present");
        let frame = backend.acquire_frame().expect("second acquire_frame");
        backend.present(frame).expect("second present");
    }

    /// ADR 0002's Metal reference: the clear reads back as ~26 per channel
    /// (BGRA; channel-order-symmetric — the same 24–28 window as Vulkan).
    #[test]
    #[serial]
    fn clear_reads_back_as_adr_0002_reference() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let frame = backend.acquire_frame().expect("acquire_frame");
        let px = backend.read_pixels(&frame).expect("read_pixels");
        assert_eq!(px.len(), 64 * 64 * 4, "tightly packed w*h*4");
        for (i, p) in px.chunks_exact(4).enumerate() {
            let [b, g, r, a] = [p[0], p[1], p[2], p[3]];
            assert!(
                (24..=28).contains(&b)
                    && (24..=28).contains(&g)
                    && (24..=28).contains(&r)
                    && a == 255,
                "pixel {i} is {p:?}, expected ~[26,26,26,255] BGRA"
            );
        }
        backend.present(frame).expect("present after readback");
    }

    /// Repeat readback on one un-presented frame is stable (the first
    /// call flushes; the second goes straight to the blit — no double
    /// commit, no double release).
    #[test]
    #[serial]
    fn readback_reads_twice_stably() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let frame = backend.acquire_frame().expect("acquire_frame");
        let a = backend.read_pixels(&frame).expect("first read_pixels");
        let b = backend.read_pixels(&frame).expect("second read_pixels");
        assert_eq!(a, b, "repeat readback on an un-presented frame is stable");
        backend.present(frame).expect("present after two readbacks");
    }

    /// An abandoned frame (dropped, never presented) releases BOTH of its
    /// +1s. (Review r1 P2: the original test inferred this from a "pool of
    /// 3" — but Metal recycles drawables by layer policy, not by our
    /// retain count, so a leak left that test green. This test observes the
    /// release directly.)
    ///
    /// The frame's +1 is the ONLY reference on these objects (the factories
    /// return them autoreleased and the acquire pool has drained), so a
    /// plain drop would deallocate them and `retainCount` would be a
    /// use-after-free. The test therefore takes its OWN +1 on each first,
    /// so the objects outlive the frame's drop. The assertion is a
    /// DELTA — `retainCount` falls by exactly one on each — never an
    /// absolute value: another owner (a future OS retaining the drawable
    /// internally, say) would shift the absolutes while the frame's own
    /// release stays exactly one (review r2 P3).
    #[test]
    #[serial]
    fn dropped_frame_releases_its_plus_ones() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let frame = backend.acquire_frame().expect("acquire_frame");
        let (drawable, cmd) = frame.peek_metal().expect("frame state");
        let before = unsafe {
            // Test-side +1 on each, so the objects outlive the frame's drop.
            let _: () = msg_send![obj(drawable), retain];
            let _: () = msg_send![obj(cmd), retain];
            let d: u64 = msg_send![obj(drawable), retainCount];
            let c: u64 = msg_send![obj(cmd), retainCount];
            (d, c)
        };
        assert!(
            before.0 >= 2 && before.1 >= 2,
            "frame +1 and test +1 on each: {before:?}"
        );
        drop(frame);
        // `release` is synchronous; our test-side +1 keeps both alive, so
        // reading retainCount is valid — it must be exactly one less.
        let after = unsafe {
            let d: u64 = msg_send![obj(drawable), retainCount];
            let c: u64 = msg_send![obj(cmd), retainCount];
            (d, c)
        };
        assert_eq!(
            (before.0 - after.0, before.1 - after.1),
            (1, 1),
            "drop must release exactly one reference on each (drawable, cmd): before {before:?} after {after:?}"
        );
        // Release the test-side +1s (the frame's are gone; these are ours).
        release_objc(cmd);
        release_objc(drawable);
        // And the loop is still usable afterwards.
        let f = backend.acquire_frame().expect("acquire after drop");
        backend.present(f).expect("present");
    }

    /// A null layer handle is refused at construction (never dereferenced).
    #[test]
    #[serial]
    fn null_surface_refused() {
        let Some(rig) = Rig::new() else { return };
        match MetalBackend::new(&rig.device, SurfaceHandle::MetalLayer(std::ptr::null_mut())) {
            Err(GraphicsError::InitFailed(_)) => {}
            other => panic!("expected InitFailed for a null layer, got {other:?}"),
        }
    }

    /// Zero extent is refused at construction.
    #[test]
    #[serial]
    fn zero_extent_refused() {
        let Some(rig) = Rig::new() else { return };
        match MetalBackend::with_extent(&rig.device, rig.surface(), Some((0, 64))) {
            Err(GraphicsError::InitFailed(_)) => {}
            other => panic!("expected InitFailed for a zero extent, got {other:?}"),
        }
    }

    /// The readback is de-strided: a 100-wide frame (400 used bytes per
    /// row, pitched to 512) produces `100*8*4` bytes, not `512*8*4`.
    ///
    /// (The plan's text says "row pitch 256" / `bytes_per_row(100) == 256`;
    /// that is arithmetically impossible — 100 px × 4 B = 400 B does not fit
    /// in a 256-byte row, and Metal asserts `bytes_per_row >=
    /// used_bytes_per_row`. 512 is the correct 256-multiple pitch for that
    /// width, so the premise and the "not the pitch" product are asserted
    /// against it.)
    #[test]
    #[serial]
    fn readback_is_destrided() {
        let Some(rig) = Rig::new() else { return };
        let backend =
            MetalBackend::with_extent(&rig.device, rig.surface(), Some((100, 8))).expect("100x8");
        assert_eq!(backend.extent(), (100, 8));
        assert_eq!(MetalBackend::bytes_per_row(100), 512, "pitch premise");
        let frame = backend.acquire_frame().expect("acquire 100x8");
        let px = backend.read_pixels(&frame).expect("read 100x8");
        assert_eq!(px.len(), 100 * 8 * 4, "de-strided, not the 512-byte pitch");
        backend.present(frame).expect("present 100x8");
    }

    /// The readback dimensions come from the DRAWABLE's texture, never the
    /// backend's configured extent — a `CAMetalLayer` is a shared, mutable
    /// object the caller (or a second backend over the same layer) may
    /// resize at any time. (Review r1 P1: with a stale 128×128 cached extent
    /// over a layer since resized to 64×64, the blit encoded a 128×128 copy
    /// of a 64×64 texture — a GPU out-of-bounds operation, SIGABRT under
    /// `MTL_DEBUG_LAYER=1`.) This is the reviewer's reproduction, kept as
    /// the regression guard.
    #[test]
    #[serial]
    fn readback_follows_layer_resized_after_construction() {
        let Some(rig) = Rig::new() else { return };
        let first = MetalBackend::with_extent(&rig.device, rig.surface(), Some((128, 128)))
            .expect("128 backend");
        // A second backend over the SAME layer resizes it underneath `first`.
        let _second = MetalBackend::with_extent(&rig.device, rig.surface(), Some((64, 64)))
            .expect("64 backend");
        assert_eq!(
            first.extent(),
            (128, 128),
            "configured extent is stale by design"
        );
        let frame = first.acquire_frame().expect("acquire via first");
        let px = first.read_pixels(&frame).expect("read via first");
        assert_eq!(
            px.len(),
            64 * 64 * 4,
            "readback follows the drawable, not the cached extent"
        );
        first.present(frame).expect("present");
    }

    // ---- Device-free unit tests (run on every CI runner) ----

    #[test]
    fn bytes_per_row_rounds_up_to_256() {
        assert_eq!(MetalBackend::bytes_per_row(64), 256);
        assert_eq!(MetalBackend::bytes_per_row(100), 512);
        assert_eq!(MetalBackend::bytes_per_row(65), 512);
        assert_eq!(MetalBackend::bytes_per_row(1), 256);
    }

    #[test]
    fn clear_color_is_four_f64() {
        // The M5 probe: `[f32; 4]` is a silent black clear. Pin the type.
        assert_eq!(std::mem::size_of::<ClearColor>(), 32);
        assert_eq!(CLEAR_COLOR.a, 1.0);
    }

    #[test]
    fn pixel_format_constant_is_bgra8() {
        // The M5 probe: 115 is an XR format whose BGRA8 readback is garbage.
        assert_eq!(PIXEL_FORMAT_BGRA8_UNORM, 80);
    }
}
```

## .github/workflows/ci.yml (exact — add as a new top-level job after `test`)

```yaml
  test-macos:
    name: Test (macOS Apple Silicon, self-hosted)
    runs-on: [self-hosted, macOS, ARM64]
    timeout-minutes: 45
    # Public repo + self-hosted runner: same-repo heads only (agent
    # branches), never fork PRs. Mirrors Zunesha's macOS job (Holmberg
    # docs/ci-runners.md).
    if: |
      github.event.action != 'labeled' &&
      (github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository)
    env:
      # The dedicated hardware job must never pass without touching a real
      # Metal device: device-init failures hard-fail instead of skipping.
      GOLDENWEEK_REQUIRE_METAL: "1"
    steps:
      - uses: actions/checkout@v4
      - name: Fleet PATH (nix profiles)
        run: |
          echo "$HOME/.nix-profile/bin:/run/current-system/sw/bin" >> "$GITHUB_PATH"
          echo "CARGO_TARGET_AARCH64_APPLE_DARWIN_LINKER=/usr/bin/cc" >> "$GITHUB_ENV"
      - uses: dtolnay/rust-toolchain@nightly
      - uses: Swatinem/rust-cache@v2
      - name: Run tests (metal)
        run: cargo test --features metal
```

## README.md (exact edits)

- Line 41: replace the `metal` row's status cell `*(reserved)* — lands post-v0.1, substrate-first` with `🚧 M0 landed — frame loop + verified readback; pipelines/draw M1′–M2′`.
- Line 114: replace the Status cell `🚧 pending Zunesha-Metal (substrate-first)` with `🚧 M0: frame loop + verified readback; pipelines/draw pending (M1′–M2′)`.

## CHANGELOG.md (exact — insert under `## [Unreleased]`, above any existing entries)

```markdown
### Added — Metal backend, M0 (frame loop + readback)

- **`metal::MetalBackend`** over the borrowed Zunesha `MetalDevice` — the
  macOS half of `GraphicsBackend`, substrate-first per the ROADMAP's v0.1
  refusal reversal. M0 lands the frame loop and ADR 0002's readback
  primitive: `acquire_frame` (drawable + command buffer + render pass
  cleared to the reference colour), `present` (commit, wait, present),
  `read_pixels` (blit to a Shared buffer with 256-byte rows, de-strided
  to `w*h*4`, BGRA — the Vulkan readback's channel order). Pipelines,
  draws, textures and import return `NoBackend` until M1′–M4′.
- `init_metal` — the Metal twin of `init` (distinct name: no overloads).
- `Frame`'s box plumbing is backend-neutral; `FrameInner` gains a
  Metal variant behind `metal` + macOS (no change to the Vulkan path).
- **CI: macOS Apple Silicon self-hosted job** (`GOLDENWEEK_REQUIRE_METAL=1`)
  — the readback tests run on real hardware, never pass without a device.
- Probed on Hantaro (M5 Max): `MTLPixelFormatBGRA8Unorm` is 80 (not 115 —
  an XR format); `MTLClearColor` is four `f64`; blit rows pitch to 256.
```

## Tests (TDD — RED first, all GPU tests `#[serial]`, rig-pinned)

Exactly the eleven tests in the verbatim source (8 GPU, 3 device-free).
Observable assertions:

1. `acquire_present_roundtrip_and_reuse` — `extent() == (64, 64)`; two
   acquire→present cycles both `Ok`.
2. `clear_reads_back_as_adr_0002_reference` — `len == 64*64*4`; **every**
   pixel in `[24..=28]` BGR with A `== 255`; present after readback `Ok`.
3. `readback_reads_twice_stably` — two reads byte-equal; present `Ok`.
4. `dropped_frame_releases_its_plus_ones` — the test takes its OWN +1 on
   the frame's drawable and cmd (the frame's +1 is otherwise the sole
   reference — a plain drop deallocates them), then drops the frame:
   `retainCount` must fall by exactly one on each (a delta — `before − after
   == (1,1)`; absolutes are not asserted, review r2 P3). Proven sensitive: under a leak
   mutation it reads `(2,2) → (2,2)` and fails. Then one more acquire→present
   succeeds. (Replaces r0's pool-exhaustion test, which was blind to a leak.)
5. `readback_follows_layer_resized_after_construction` — two backends over
   one layer, 128×128 then 64×64; reading through the first yields
   `64*64*4` bytes, not an abort. (Review r1 P1; SIGABRT on the old code.)
6. `null_surface_refused` — `Err(InitFailed(_))`.
7. `zero_extent_refused` — `Err(InitFailed(_))`.
8. `readback_is_destrided` — `bytes_per_row(100) == 512` (premise; **corrected in verify — the plan first said 256, an arithmetic error: 100 px × 4 B = 400 B cannot fit a 256-byte row**) and
   `len == 100*8*4`, not `512*8*4`.
9. `bytes_per_row_rounds_up_to_256` — 64→256, 100→512, 65→512, 1→256.
10. `clear_color_is_four_f64` — `size_of == 32`, `CLEAR_COLOR.a == 1.0`.
11. `pixel_format_constant_is_bgra8` — `== 80`.

GPU tests self-skip without a device and **fail hard** under
`GOLDENWEEK_REQUIRE_METAL`. No hang is possible: `nextDrawable` on a
headless layer returns within milliseconds on the M5 (probed).

## Constraints

- No new crates beyond `objc` (macOS-only, optional — the same crate
  Borsalino and Zunesha use). `naga` is already a dependency (unused in
  M0; `compile_render_pipeline` is M1′).
- `MTL_SHADER_VALIDATION`: M0 compiles no shaders; M1′'s CI job sets it.
- **The four-config matrix is the gate** (the `frame.rs` cfg is the subtle
  part): default; `--features metal` (macOS: Metal variant only);
  `--features vulkan` (Linux: `Acquired` only); `--features vulkan,metal`
  (Linux CI: `Acquired` only — `Metal` needs macOS).
- Apache-2.0 SPDX header on `src/metal.rs`.
- Tool timeouts are SECONDS (cargo ≤ 600). Pipe long outputs through
  `grep`/`tail`.

## Completion (run all on macOS; pipe outputs)

```bash
cargo fmt --all --check && echo FMT-OK
cargo clippy --all-targets -- -D warnings 2>&1 | tail -5
cargo clippy --all-targets --all-features -- -D warnings 2>&1 | tail -5
cargo test 2>&1 | grep -E 'test result|FAILED|error' | tail -10
cargo test --features metal 2>&1 | grep -E 'test result|FAILED|error' | tail -10
GOLDENWEEK_REQUIRE_METAL=1 cargo test --features metal 2>&1 | grep -E 'test result|FAILED|error|skipping' | tail -12
RUSTDOCFLAGS="-D warnings" cargo doc --all-features --no-deps 2>&1 | tail -3
```

The `GOLDENWEEK_REQUIRE_METAL=1` run MUST show `0 failed` and **no
`skipping` line** (the 8 GPU tests ran). Expected count on the M5: 11
Metal tests + the existing default-feature tests.

## Out of scope (fences)

- Pipelines / `compile_render_pipeline` (M1′), draws (M2′), textures
  (M3′), instanced + `import_zunesha_buffer` (M4′, needs Zunesha #24),
  macOS clippy/doc/fmt CI jobs (M5′).
- Any change to `src/vulkan.rs` or `src/error.rs`.
- Windowing (refused, ADR 0001).
- Device-lost / poison semantics beyond "command buffer status ≠ 4 →
  `PresentFailed`/`Internal`" — the retention registry's Metal design is
  M2′'s paper-first item, as the handoff directs.

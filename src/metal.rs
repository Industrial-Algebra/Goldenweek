// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

// objc 0.2's `sel_impl!` macro (expanded by every `msg_send!`) still
// references the legacy `cfg(cargo-clippy)` value, which the modern
// check-cfg lint flags. The reference originates upstream, not here.
// (Same absorption as Zunesha `src/metal.rs`.)
#![allow(unexpected_cfgs)]

//! Metal render backend (macOS, `metal` feature) — M0: the frame loop and
//! the ADR 0002 readback primitive; M1′: `compile_render_pipeline` over the
//! shared validation module, and `create_buffer`.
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
//!   (+0) returns (`commandBuffer`, encoders, `nextDrawable`, the class
//!   factory descriptors — e.g. `+[MTLVertexDescriptor vertexDescriptor]`)
//!   are never released — EXCEPT `nextDrawable`'s result and the frame's command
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
//! ## What M1′ does NOT do
//!
//! No draws (`draw` and the `draw*` family — M2′: the render encoder, depth,
//! blend), no textures (M3′), no instancing or import (M4′): those trait
//! methods return [`GraphicsError::NoBackend`]. M1′ landed
//! `compile_render_pipeline` and `create_buffer`, and both validate through
//! the shared `crate::reflect` module — the same functions Vulkan calls,
//! so the location/arity/stride rules cannot drift between the backends.

use crate::frame::FrameInner;
use crate::reflect::{validate_vertex_bindings, vertex_stage_input_locations};
use crate::{Frame, GraphicsError, Result, SurfaceHandle};
use std::ffi::{CString, c_void};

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

// ── WGSL → MSL and the descriptor builders (M1′) ──────────────────

/// `VertexFormat` → `MTLVertexFormat` (NS_ENUM values from the headers).
///
/// The only three formats [`crate::VertexFormat`] has; exhaustive by
/// construction, so a new variant cannot silently reuse a wrong constant.
fn to_mtl_vertex_format(f: crate::VertexFormat) -> usize {
    match f {
        crate::VertexFormat::Float32x2 => 29, // MTLVertexFormatFloat2
        crate::VertexFormat::Float32x3 => 30, // MTLVertexFormatFloat3
        crate::VertexFormat::Float32x4 => 31, // MTLVertexFormatFloat4
    }
}

/// `Topology` → `MTLPrimitiveType` — the **draw-time** enum
/// (`drawPrimitives:type:`), consumed by M2′; the pipeline descriptor takes
/// [`to_mtl_topology_class`] instead, which is a different (coarser) enum.
#[allow(dead_code)] // draw-time: M2′'s `drawPrimitives:type:` argument
fn to_mtl_topology(t: crate::Topology) -> usize {
    match t {
        crate::Topology::PointList => 0,     // MTLPrimitiveTypePoint
        crate::Topology::LineList => 1,      // MTLPrimitiveTypeLine
        crate::Topology::LineStrip => 2,     // MTLPrimitiveTypeLineStrip
        crate::Topology::TriangleList => 3,  // MTLPrimitiveTypeTriangle
        crate::Topology::TriangleStrip => 4, // MTLPrimitiveTypeTriangleStrip
    }
}

/// `Topology` → `MTLPrimitiveTopologyClass` — the **pipeline descriptor's**
/// `inputPrimitiveTopology` (`MTLRenderPipeline.h`): a class, not a type
/// (`Unspecified = 0, Point = 1, Line = 2, Triangle = 3`), with no strip
/// variants — a strip is still the class of its primitive.
fn to_mtl_topology_class(t: crate::Topology) -> usize {
    match t {
        crate::Topology::PointList => 1, // MTLPrimitiveTopologyClassPoint
        crate::Topology::LineList | crate::Topology::LineStrip => 2, // MTLPrimitiveTopologyClassLine
        crate::Topology::TriangleList | crate::Topology::TriangleStrip => 3, // …Triangle
    }
}

/// `CullMode` → `MTLCullMode`. Render-**encoder** state (`setCullMode:` on
/// the encoder, `MTLRenderCommandEncoder.h`) — it is not a pipeline
/// descriptor property, so it is applied at draw time (M2′).
#[allow(dead_code)] // render-encoder state: applied by M2′'s draw
fn to_mtl_cull_mode(c: crate::CullMode) -> usize {
    match c {
        crate::CullMode::None => 0,  // MTLCullModeNone
        crate::CullMode::Front => 1, // MTLCullModeFront
        crate::CullMode::Back => 2,  // MTLCullModeBack
    }
}

/// WGSL → MSL via naga, for one stage. The entry point is passed through
/// `PipelineOptions` — that is what makes naga emit `[[vertex]]` /
/// `[[fragment]]` and the `[[attribute(N)]]` mapping (probed: identity).
fn compile_stage_to_msl(
    entry: &str,
    source: &str,
    stage: naga::ShaderStage,
) -> Result<(String, String)> {
    let mut frontend = naga::front::wgsl::Frontend::new();
    let module = frontend
        .parse(source)
        .map_err(|e| GraphicsError::CompileFailed {
            stage: stage_name(stage),
            entry: entry.into(),
            message: e.emit_to_string(source),
        })?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| GraphicsError::CompileFailed {
        stage: stage_name(stage),
        entry: entry.into(),
        message: e.emit_to_string(source),
    })?;
    let options = naga::back::msl::Options {
        lang_version: (3, 1),
        ..Default::default()
    };
    let pipeline_options = naga::back::msl::PipelineOptions {
        entry_point: Some((stage, entry.to_string())),
        ..Default::default()
    };
    let (msl, translation) =
        naga::back::msl::write_string(&module, &info, &options, &pipeline_options).map_err(
            |e| GraphicsError::CompileFailed {
                stage: stage_name(stage),
                entry: entry.into(),
                message: format!("MSL lowering: {e:?}"),
            },
        )?;
    // naga RENAMES entry points whose WGSL name is reserved in MSL — `vertex`
    // becomes `vertex_`, `main` becomes `main_` (probed; review r1 P1). With
    // `PipelineOptions.entry_point` set, naga emits EXACTLY that one entry
    // point, so `entry_point_names` has one element — index 0 — regardless of
    // how many entry points the module declares (probed: a 2-entry module
    // requesting the 2nd gives names = [Ok("second")]; indexing by the
    // module position would miss). The WGSL name stays in diagnostics; only
    // `newFunctionWithName:` uses the translated one.
    let msl_entry = translation
        .entry_point_names
        .first()
        .and_then(|r| r.as_ref().ok())
        .map(std::string::ToString::to_string)
        .ok_or_else(|| GraphicsError::CompileFailed {
            stage: stage_name(stage),
            entry: entry.into(),
            message: "naga did not translate this entry point (missing bindings?)".into(),
        })?;
    Ok((msl, msl_entry))
}

/// Human stage name for error reporting.
fn stage_name(stage: naga::ShaderStage) -> &'static str {
    match stage {
        naga::ShaderStage::Vertex => "vertex",
        naga::ShaderStage::Fragment => "fragment",
        _ => "compute",
    }
}

/// Compile one WGSL stage into an `MTLFunction` (+1), via an `MTLLibrary`.
///
/// The transient `MTLLibrary` (+1) is released as soon as the function
/// exists — the function (also +1) is what the pipeline needs. Both the
/// source (`newLibraryWithSource:`) and the entry name
/// (`newFunctionWithName:`) cross into ObjC as `CString`s: a Rust `&str` is
/// not NUL-terminated and the NSString factory reads until a NUL (probed —
/// the failure mode is a null function for a name the library contains).
unsafe fn compile_function(
    device: *mut c_void,
    entry: &str,
    source: &str,
    stage: naga::ShaderStage,
) -> Result<*mut c_void> {
    let (msl, msl_entry) = compile_stage_to_msl(entry, source, stage)?;
    let source_c = CString::new(msl).map_err(|_| GraphicsError::CompileFailed {
        stage: stage_name(stage),
        entry: entry.into(),
        message: "the emitted MSL contains an interior NUL byte".into(),
    })?;
    // The MSL-facing name (naga's translation of `entry`), NUL-terminated.
    let entry_c = CString::new(msl_entry.as_str()).map_err(|_| GraphicsError::CompileFailed {
        stage: stage_name(stage),
        entry: entry.into(),
        message: "the translated entry point name contains an interior NUL byte".into(),
    })?;
    objc::rc::autoreleasepool(|| unsafe {
        let ns_source: *mut Object =
            msg_send![class!(NSString), stringWithUTF8String: source_c.as_ptr()];
        if ns_source.is_null() {
            return Err(GraphicsError::CompileFailed {
                stage: stage_name(stage),
                entry: entry.into(),
                message: "NSString could not be created from the MSL".into(),
            });
        }
        // A REAL NSError** out-param: a null error pointer on failure is an
        // uncaught ObjC exception (M0's lesson). The error itself is an
        // autoreleased out-param — the pool owns it, so it is read, not
        // released (releasing it would double-free when the pool drains).
        let mut err: *mut Object = std::ptr::null_mut();
        let options: *mut Object = std::ptr::null_mut(); // MTLCompileOptions: defaults
        let library: *mut Object = msg_send![
            obj(device),
            newLibraryWithSource: ns_source
            options: options
            error: &mut err
        ];
        if library.is_null() {
            return Err(GraphicsError::CompileFailed {
                stage: stage_name(stage),
                entry: entry.into(),
                message: nserror_read(err as *mut c_void),
            });
        }
        // The entry name crosses as a CString too, then becomes an NSString
        // for the lookup (a raw `char*` is not an object — passing one to
        // `newFunctionWithName:` is a message to a bogus pointer).
        let ns_entry: *mut Object =
            msg_send![class!(NSString), stringWithUTF8String: entry_c.as_ptr()];
        let function: *mut Object =
            msg_send![obj(library as *mut c_void), newFunctionWithName: ns_entry];
        // The function is +1 and outlives the library it came from.
        release_objc(library as *mut c_void);
        if function.is_null() {
            return Err(GraphicsError::CompileFailed {
                stage: stage_name(stage),
                entry: entry.into(),
                message: format!(
                    "the compiled {} library does not contain an entry point named '{entry}'",
                    stage_name(stage)
                ),
            });
        }
        Ok(function as *mut c_void)
    })
}

/// Build an `MTLVertexDescriptor` for the bindings.
///
/// The return is `+[MTLVertexDescriptor vertexDescriptor]`'s product: a class
/// factory, so **+0** (autoreleased, pool-owned). The pipeline descriptor
/// `copy`s it; it is never released here.
///
/// Binding list index == Metal buffer index; the attribute's WGSL location
/// == its slot in the descriptor's `attributes` array (there is no separate
/// `attributeIndex` property on `MTLVertexAttributeDescriptor` — the array
/// index IS the `[[attribute(N)]]` index, probed identity). Stride and
/// offsets come from the bindings, NEVER from the shader's internal struct
/// (naga pads that; it is not the buffer layout).
unsafe fn build_vertex_descriptor(bindings: &[crate::VertexBindingLayout]) -> *mut c_void {
    // `MTLVertexBufferLayoutDescriptor`/`MTLVertexAttributeDescriptor` have no
    // class factories: the arrays vend (and own) the descriptors, indexed by
    // buffer index / attribute location respectively — locating an element is
    // also how it is created. Nothing here is released; the arrays own them.
    let desc: *mut Object = unsafe { msg_send![class!(MTLVertexDescriptor), vertexDescriptor] };
    let layouts: *mut Object = unsafe { msg_send![desc, layouts] };
    let attrs: *mut Object = unsafe { msg_send![desc, attributes] };
    for (i, binding) in bindings.iter().enumerate() {
        unsafe {
            let layout: *mut Object = msg_send![layouts, objectAtIndexedSubscript: i];
            let () = msg_send![layout, setStride: binding.stride as u64];
            // Per-instance bindings advance once per instance, not per
            // vertex. (MTLVertexStepFunction: Constant=0, PerVertex=1,
            // PerInstance=2.)
            let step: u64 = match binding.rate {
                crate::VertexInputRate::Vertex => 1, // MTLVertexStepFunctionPerVertex
                crate::VertexInputRate::Instance => 2, // MTLVertexStepFunctionPerInstance
            };
            let () = msg_send![layout, setStepFunction: step];
        }
        for attr in &binding.attributes {
            unsafe {
                // The attribute's WGSL location IS its slot in the
                // `attributes` array (`[[attribute(N)]]` ≡ `@location(N)`,
                // probed identity). There is no `attributeIndex` property on
                // `MTLVertexAttributeDescriptor` — the array index carries it.
                let a: *mut Object =
                    msg_send![attrs, objectAtIndexedSubscript: attr.location as usize];
                let () = msg_send![a, setFormat: to_mtl_vertex_format(attr.format)];
                let () = msg_send![a, setOffset: attr.offset as u64];
                let () = msg_send![a, setBufferIndex: i];
            }
        }
    }
    desc as *mut c_void
}

/// Build an `MTLRenderPipelineState` (+1) from the two functions.
///
/// The descriptor is the flat-triangle slice (D4): vertex/fragment
/// functions, the vertex descriptor, `colorAttachments[0]` at BGRA8, and the
/// input topology class. **No depth, no blend, no cull** — depth/blend are
/// rejected before this point (D4) and cull mode is render-encoder state,
/// not a descriptor property (`MTLRenderCommandEncoder.h`).
/// Build the pipeline state from two functions the caller holds +1 on, and
/// CONSUME those +1s: on every return path (success or `PipelineFailed`)
/// both functions have been released exactly once. This is the compile
/// path's ownership contract, factored out so a test can hand it aliases it
/// controls and observe the releases (a `vs`/`fs` leak inside
/// `compile_render_pipeline` has no external observable otherwise — each
/// compile mints a fresh library + functions; found by mutation in M1′
/// in-session verify).
///
/// # Safety
/// `vs`/`fs` are live `MTLFunction` +1s; `device` is a live `MTLDevice`.
unsafe fn state_from_plus_one_functions(
    device: *mut c_void,
    vs: *mut c_void,
    fs: *mut c_void,
    bindings: &[crate::VertexBindingLayout],
    config: &crate::PipelineConfig,
) -> Result<*mut c_void> {
    let state = unsafe { build_pipeline_state(device, vs, fs, bindings, config) };
    release_objc(vs);
    release_objc(fs);
    state
}

unsafe fn build_pipeline_state(
    device: *mut c_void,
    vertex_fn: *mut c_void,
    fragment_fn: *mut c_void,
    bindings: &[crate::VertexBindingLayout],
    config: &crate::PipelineConfig,
) -> Result<*mut c_void> {
    // The descriptor objects are minted inside a pool (module discipline):
    // the +0 vertex descriptor is released at drain, the +1 pipeline
    // descriptor and the returned +1 state are ours either way.
    objc::rc::autoreleasepool(|| unsafe {
        // `MTLRenderPipelineDescriptor` has no class factory (unlike the
        // pass/vertex/buffer descriptors): `+new` is the +1 constructor.
        let desc: *mut Object = msg_send![class!(MTLRenderPipelineDescriptor), new];
        let () = msg_send![desc, setVertexFunction: obj(vertex_fn)];
        let () = msg_send![desc, setFragmentFunction: obj(fragment_fn)];
        let vertex_desc = build_vertex_descriptor(bindings);
        let () = msg_send![desc, setVertexDescriptor: obj(vertex_desc)];
        let attachments: *mut Object = msg_send![desc, colorAttachments];
        let attachment: *mut Object = msg_send![attachments, objectAtIndexedSubscript: 0u64];
        let () = msg_send![attachment, setPixelFormat: PIXEL_FORMAT_BGRA8_UNORM];
        let () = msg_send![desc, setInputPrimitiveTopology: to_mtl_topology_class(config.topology) as u64];

        // A REAL NSError** out-param (null on failure = SIGABRT), read and
        // left to the autorelease pool's owner semantics (never released).
        let mut err: *mut Object = std::ptr::null_mut();
        // The 2-argument form: `MTLDebugDevice` (what `MTL_DEBUG_LAYER=1`
        // installs) does not implement the `options:` overload — probed, it
        // raises `unrecognized selector`. `options: 0` is the default the
        // 3-argument form would pass anyway.
        let state: *mut Object = msg_send![
            obj(device),
            newRenderPipelineStateWithDescriptor: desc
            error: &mut err
        ];
        // Whatever the outcome, the +1 pipeline descriptor is done. The
        // vertex descriptor is NOT released: `+[MTLVertexDescriptor
        // vertexDescriptor]` is a class factory, so it is +0 (autoreleased,
        // pool-owned) — releasing it is an over-release that crashes when
        // the pool drains (probed: SIGSEGV in objc_release at thread exit).
        release_objc(desc as *mut c_void);
        if state.is_null() {
            return Err(GraphicsError::PipelineFailed {
                message: nserror_read(err as *mut c_void),
            });
        }
        Ok(state as *mut c_void)
    })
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
        vertex_entry: &str,
        vertex_source: &str,
        fragment_entry: &str,
        fragment_source: &str,
        config: &crate::PipelineConfig,
    ) -> Result<crate::RenderPipeline> {
        // D4: depth and blend are M2′. REJECT, never silently ignore — a
        // dropped depth test is a correctness bug, not a missing feature
        // (Vulkan's M0-era precedent: refuse, don't ignore).
        if config.depth.is_some() || config.blend.is_some() {
            return Err(GraphicsError::InvalidArgument {
                message: "depth/blend state is M2′ on Metal — not yet supported".into(),
            });
        }
        // D2, in Vulkan's order: the bindings' own rules first (arity,
        // global location uniqueness, stride sanity)…
        validate_vertex_bindings(&config.vertex_bindings)?;
        // …then the EXACT-SET location match (both halves: no shader input
        // without a binding, no binding without a shader input). The rule is
        // OURS, not a spec citation — Metal has no equivalent named
        // requirement, and an `MTLRenderPipelineState` failure is opaque.
        // Checked before any GPU work, so a bad pipeline costs no compile.
        let shader_locations = vertex_stage_input_locations(vertex_entry, vertex_source)?;
        let binding_locations: std::collections::BTreeSet<u32> = config
            .vertex_bindings
            .iter()
            .flat_map(|b| b.attributes.iter().map(|a| a.location))
            .collect();
        if shader_locations != binding_locations {
            return Err(GraphicsError::InvalidArgument {
                message: format!(
                    "vertex shader input locations {shader_locations:?} do not match vertex binding locations {binding_locations:?}"
                ),
            });
        }

        let state = unsafe {
            let vs = compile_function(
                self.raw_device,
                vertex_entry,
                vertex_source,
                naga::ShaderStage::Vertex,
            )?;
            let fs = match compile_function(
                self.raw_device,
                fragment_entry,
                fragment_source,
                naga::ShaderStage::Fragment,
            ) {
                Ok(f) => f,
                Err(e) => {
                    release_objc(vs);
                    return Err(e);
                }
            };
            state_from_plus_one_functions(self.raw_device, vs, fs, &config.vertex_bindings, config)?
        };
        Ok(crate::RenderPipeline {
            raw: state,
            drop_fn: release_objc,
        })
    }

    fn create_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<crate::GpuBuffer> {
        let bytes = bytemuck::cast_slice(data);
        // Metal's validation layer ASSERTS (process SIGABRT) on both
        // out-of-range lengths — a safe API must return an error, not abort
        // (review r1 P1: zero; review r2 P1: above maxBufferLength). Both are
        // rejected before any ObjC allocation call.
        if bytes.is_empty() {
            return Err(GraphicsError::BufferCreationFailed {
                message: "cannot create a GPU buffer from a zero-byte payload".into(),
            });
        }
        // The borrowed device's limit (probed: 86586540032 on the M5 Max). The
        // null-return check below cannot catch a validation-layer assertion.
        let max_len: u64 = unsafe { msg_send![obj(self.raw_device), maxBufferLength] };
        if bytes.len() as u64 > max_len {
            return Err(GraphicsError::BufferCreationFailed {
                message: format!(
                    "payload is {} bytes; this device's maxBufferLength is {max_len}",
                    bytes.len()
                ),
            });
        }
        // options: 0 == MTLStorageModeShared on Apple Silicon (probed: any
        // NON-ZERO length up to maxBufferLength is accepted and `contents` is
        // directly writable; do NOT pad — `newBufferWithLength: 1` really is
        // a 1-byte buffer).
        let buf: *mut Object = unsafe {
            msg_send![obj(self.raw_device), newBufferWithLength: bytes.len() as u64 options: 0u64]
        };
        if buf.is_null() {
            return Err(GraphicsError::BufferCreationFailed {
                message: "newBufferWithLength returned null".into(),
            });
        }
        unsafe {
            let dst: *mut u8 = msg_send![buf, contents];
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        Ok(crate::GpuBuffer {
            raw: buf as *mut c_void,
            len: bytes.len(),
            drop_fn: release_objc,
        })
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

    // ---- M1′: pipeline compile + vertex buffers (Phase B) ----

    /// The M1′ probe's WGSL pair, reused by every pipeline test: one
    /// vertex-rate binding, stride 20, `pos @0 offset 0 Float32x2` and
    /// `col @1 offset 8 Float32x3` — the exact layout
    /// [`triangle_bindings`] declares.
    const TRIANGLE_VS: &str = r#"
struct Vin { @location(0) pos: vec2<f32>, @location(1) col: vec3<f32> }
struct Vout { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32> }
@vertex fn vs_main(v: Vin) -> Vout {
    var o: Vout;
    o.pos = vec4<f32>(v.pos, 0.0, 1.0);
    o.col = v.col;
    return o;
}
"#;
    const TRIANGLE_FS: &str = r#"
struct Fin { @location(0) col: vec3<f32> }
@fragment fn fs_main(f: Fin) -> @location(0) vec4<f32> { return vec4<f32>(f.col, 1.0); }
"#;

    /// The bindings matching [`TRIANGLE_VS`]'s location set `{0, 1}`:
    /// one vertex-rate stream, stride 20 (`vec2` + `vec3`), `pos` at offset
    /// 0, `col` at offset 8.
    fn triangle_bindings() -> Vec<crate::VertexBindingLayout> {
        vec![crate::VertexBindingLayout {
            stride: 20,
            rate: crate::VertexInputRate::Vertex,
            attributes: vec![
                crate::VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: crate::VertexFormat::Float32x2,
                },
                crate::VertexAttribute {
                    location: 1,
                    offset: 8,
                    format: crate::VertexFormat::Float32x3,
                },
            ],
        }]
    }

    fn triangle_config() -> crate::PipelineConfig {
        crate::PipelineConfig {
            vertex_bindings: triangle_bindings(),
            ..Default::default()
        }
    }

    /// Compile a pipeline from the probe pair (panics on error).
    fn compile_triangle<'b>(backend: &MetalBackend<'b>) -> crate::RenderPipeline {
        backend
            .compile_render_pipeline(
                "vs_main",
                TRIANGLE_VS,
                "fs_main",
                TRIANGLE_FS,
                &triangle_config(),
            )
            .expect("matching bindings compile")
    }

    /// Depth state is M2′ — REJECTED, never silently dropped (D4: a dropped
    /// depth test is a correctness bug, not a missing feature).
    #[test]
    #[serial]
    fn compile_render_pipeline_rejects_depth_state() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let config = crate::PipelineConfig {
            depth: Some(crate::DepthState::default()),
            ..triangle_config()
        };
        let err = backend
            .compile_render_pipeline("vs_main", TRIANGLE_VS, "fs_main", TRIANGLE_FS, &config)
            .expect_err("depth is M2′");
        assert!(
            matches!(err, GraphicsError::InvalidArgument { .. }),
            "expected InvalidArgument, got {err:?}"
        );
        assert!(
            err.to_string().contains("M2′"),
            "names the milestone: {err}"
        );
    }

    /// Blend state is M2′ — rejected like depth (D4).
    #[test]
    #[serial]
    fn compile_render_pipeline_rejects_blend_state() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let config = crate::PipelineConfig {
            blend: Some(crate::BlendMode::alpha()),
            ..triangle_config()
        };
        let err = backend
            .compile_render_pipeline("vs_main", TRIANGLE_VS, "fs_main", TRIANGLE_FS, &config)
            .expect_err("blend is M2′");
        assert!(
            matches!(err, GraphicsError::InvalidArgument { .. }),
            "expected InvalidArgument, got {err:?}"
        );
        assert!(
            err.to_string().contains("M2′"),
            "names the milestone: {err}"
        );
    }

    /// The happy path: a WGSL pair + matching bindings produces a real
    /// `MTLRenderPipelineState` (`raw` is +1, owned by the handle).
    #[test]
    #[serial]
    fn compile_render_pipeline_succeeds_for_matching_bindings() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let pipeline = compile_triangle(&backend);
        assert!(!pipeline.raw.is_null(), "MTLRenderPipelineState is +1");
    }

    /// The exact-set rule (D2): bindings `{0}` versus shader `{0, 1}` is a
    /// mismatch — reported with BOTH sets, before any GPU work.
    #[test]
    #[serial]
    fn compile_render_pipeline_rejects_location_mismatch() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let mut binding = triangle_bindings().remove(0);
        binding.attributes.truncate(1); // only @location(0)
        let config = crate::PipelineConfig {
            vertex_bindings: vec![binding],
            ..Default::default()
        };
        let err = backend
            .compile_render_pipeline("vs_main", TRIANGLE_VS, "fs_main", TRIANGLE_FS, &config)
            .expect_err("bindings {0} vs shader {0, 1}");
        assert!(
            matches!(err, GraphicsError::InvalidArgument { .. }),
            "expected InvalidArgument, got {err:?}"
        );
        let message = err.to_string();
        assert!(message.contains("{0, 1}"), "shader set named: {message}");
        assert!(message.contains("{0}"), "binding set named: {message}");
    }

    /// A missing entry point parses fine and yields an EMPTY location set;
    /// the exact-set check (not the parser) is what rejects it.
    #[test]
    #[serial]
    fn compile_render_pipeline_rejects_missing_entry() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let err = backend
            .compile_render_pipeline(
                "nope",
                TRIANGLE_VS,
                "fs_main",
                TRIANGLE_FS,
                &triangle_config(),
            )
            .expect_err("entry 'nope' matches no entry point");
        assert!(
            matches!(err, GraphicsError::InvalidArgument { .. }),
            "the exact-set check reports it, got {err:?}"
        );
    }

    /// Malformed WGSL is a compile fault, not an argument fault.
    #[test]
    #[serial]
    fn compile_render_pipeline_rejects_malformed_wgsl() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let err = backend
            .compile_render_pipeline(
                "vs_main",
                "this is not wgsl",
                "fs_main",
                TRIANGLE_FS,
                &triangle_config(),
            )
            .expect_err("malformed WGSL");
        assert!(
            matches!(err, GraphicsError::CompileFailed { .. }),
            "expected CompileFailed, got {err:?}"
        );
    }

    /// The pipeline state's +1 is released exactly once by the handle's
    /// drop: read `retainCount` through a retained ALIAS, drop the handle,
    /// and assert the DELTA is −1 (M0 review r2's rule — never absolutes).
    #[test]
    #[serial]
    fn compiled_pipeline_releases_its_plus_one() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let pipeline = compile_triangle(&backend);
        let state = pipeline.raw;
        let (before, after) = unsafe {
            // The test's own +1, so the state outlives the handle's drop.
            let _: () = msg_send![obj(state), retain];
            let before: u64 = msg_send![obj(state), retainCount];
            drop(pipeline);
            let after: u64 = msg_send![obj(state), retainCount];
            (before, after)
        };
        assert!(
            before >= 2,
            "handle +1 and test +1 before the drop: {before}"
        );
        assert_eq!(
            before - after,
            1,
            "drop must release exactly one reference (before {before}, after {after})"
        );
        release_objc(state);
    }

    /// `create_buffer` copies the payload into a `Shared` buffer whose
    /// `contents` reads back byte-identically; `len` is the payload's
    /// BYTE length (matching the Vulkan backend's `size_of_val`).
    #[test]
    #[serial]
    fn create_buffer_round_trips_bytes() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let data = [1.0f32, 2.0, 3.0, 4.0];
        let buffer = backend.create_buffer(&data).expect("create_buffer");
        assert_eq!(
            buffer.len,
            std::mem::size_of_val(&data),
            "len is the payload's byte length"
        );
        let got = unsafe {
            let contents: *mut c_void = msg_send![obj(buffer.raw), contents];
            std::slice::from_raw_parts(contents as *const f32, data.len())
        };
        assert_eq!(got, &data, "contents() memcmp round-trip");
    }

    /// The probed no-padding fact (D6), pinned as a test: a ONE-byte buffer
    /// is legal — `length` is exactly 1 and `len` reports 1, not a rounded
    /// 4. A future "round up to 4" change goes RED here.
    #[test]
    #[serial]
    fn create_buffer_accepts_odd_byte_lengths() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let buffer = backend
            .create_buffer(&[0xA5u8][..])
            .expect("a 1-byte buffer is legal (probed: no padding)");
        assert_eq!(buffer.len, 1, "payload length, unpadded");
        let (length, first) = unsafe {
            let length: u64 = msg_send![obj(buffer.raw), length];
            let contents: *mut c_void = msg_send![obj(buffer.raw), contents];
            (length, *contents.cast::<u8>())
        };
        assert_eq!(length, 1, "MTLBuffer.length is exactly the payload");
        assert_eq!(first, 0xA5, "the byte actually landed");
    }

    /// The buffer's +1 is released exactly once on drop (delta −1).
    #[test]
    #[serial]
    fn create_buffer_releases_its_plus_one() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let buffer = backend.create_buffer(&[0u8; 4][..]).expect("create_buffer");
        let raw = buffer.raw;
        let (before, after) = unsafe {
            let _: () = msg_send![obj(raw), retain];
            let before: u64 = msg_send![obj(raw), retainCount];
            drop(buffer);
            let after: u64 = msg_send![obj(raw), retainCount];
            (before, after)
        };
        assert!(before >= 2, "handle +1 and test +1: {before}");
        assert_eq!(
            before - after,
            1,
            "drop must release exactly one reference (before {before}, after {after})"
        );
        release_objc(raw);
    }

    /// Review r1 P1: Metal asserts (SIGABRT under the validation layer) on a
    /// zero-length buffer. A safe API returns an error instead.
    #[test]
    #[serial]
    fn create_buffer_rejects_zero_byte_payload() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let err = backend
            .create_buffer::<u8>(&[])
            .expect_err("an empty payload must be rejected, not reach Metal");
        assert!(
            matches!(err, GraphicsError::BufferCreationFailed { .. }),
            "zero-byte payload → BufferCreationFailed, got {err:?}"
        );
        // Zero-sized `T` with a non-empty slice is still zero bytes.
        let err = backend
            .create_buffer(&[(); 7])
            .expect_err("ZST payload is zero bytes and must be rejected");
        assert!(matches!(err, GraphicsError::BufferCreationFailed { .. }));
    }

    /// Review r2 P1: a payload above the device's `maxBufferLength` made
    /// Metal's validation layer assert (process SIGABRT) — the same class
    /// as the zero-byte case, from the other end. The guard must return
    /// `BufferCreationFailed` before the allocation call. The oversized
    /// payload is a demand-zero anonymous mapping, so nothing is physically
    /// allocated; the test never dereferences it.
    #[test]
    #[serial]
    fn create_buffer_rejects_payload_above_max_buffer_length() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let max: u64 = unsafe { msg_send![obj(backend.raw_device), maxBufferLength] };
        unsafe extern "C" {
            fn mmap(a: *mut c_void, n: usize, p: i32, f: i32, d: i32, o: i64) -> *mut c_void;
            fn munmap(a: *mut c_void, n: usize) -> i32;
        }
        let len = max as usize + 1;
        // PROT_READ | MAP_PRIVATE | MAP_ANON, demand-zero.
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, 1, 0x1002, -1, 0) };
        assert_ne!(ptr as isize, -1, "mmap of maxBufferLength + 1");
        let data = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), len) };
        let result = backend.create_buffer(data);
        unsafe { munmap(ptr, len) };
        let err = result.expect_err("an oversized payload must be rejected, not reach Metal");
        assert!(
            matches!(err, GraphicsError::BufferCreationFailed { .. }),
            "oversized payload → BufferCreationFailed, got {err:?}"
        );
        assert!(
            err.to_string().contains("maxBufferLength"),
            "names the limit: {err}"
        );
    }

    /// Review r1 P1: naga renames WGSL entry points whose name is reserved in
    /// MSL (`vertex` → `vertex_`, `main` → `main_`). A valid pair must compile;
    /// diagnostics must keep the WGSL name.
    #[test]
    #[serial]
    fn compile_render_pipeline_accepts_msl_reserved_entry_names() {
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        for (vs_name, fs_name) in [("vertex", "fragment"), ("main", "main")] {
            let vs = TRIANGLE_VS.replace("vs_main", vs_name);
            let fs = TRIANGLE_FS.replace("fs_main", fs_name);
            let r = backend.compile_render_pipeline(vs_name, &vs, fs_name, &fs, &triangle_config());
            assert!(
                r.is_ok(),
                "valid WGSL pair with MSL-reserved names ({vs_name}/{fs_name}) must compile: {:?}",
                r.err()
            );
        }
    }

    #[test]
    #[serial]
    fn compile_render_pipeline_rejects_missing_entry_naming_the_wgsl_entry() {
        // With NON-empty bindings a missing entry is caught earlier — by the
        // exact-set check (shader locations {} ≠ bindings {0, 1}), per the D2
        // order, before any compilation. To reach the entry-name path the
        // bindings must match what the (absent) entry would declare — i.e.
        // be empty. Then naga has no entry to translate, and the error names
        // the WGSL entry the caller asked for.
        let Some(rig) = Rig::new() else { return };
        let backend = rig.backend();
        let config = crate::PipelineConfig {
            vertex_bindings: vec![],
            ..Default::default()
        };
        let err = backend
            .compile_render_pipeline("nope", TRIANGLE_VS, "fs_main", TRIANGLE_FS, &config)
            .expect_err("a missing entry must be rejected");
        assert!(
            matches!(err, GraphicsError::CompileFailed { .. }),
            "an empty-bindings missing entry reaches compilation and fails there: {err:?}"
        );
        assert!(
            err.to_string().contains("'nope'"),
            "names the WGSL entry: {err}"
        );
    }

    /// A module may declare several entry points of the same stage. With
    /// `PipelineOptions.entry_point` set, naga emits exactly the requested
    /// one — so the translated name is `entry_point_names[0]`, NOT indexed by
    /// the module's entry-point position (review r1 P1 follow-up: the first
    /// fix indexed by position and missed every non-first entry).
    #[test]
    fn compile_stage_to_msl_translates_the_requested_entry_among_several() {
        let src = r#"
            struct Vout { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32> }
            @vertex fn first(@location(0) p: vec2<f32>) -> Vout {
                var o: Vout; o.pos = vec4<f32>(p, 0.0, 1.0); o.col = vec3<f32>(1.0); return o;
            }
            @vertex fn second(@location(0) p: vec2<f32>) -> Vout {
                var o: Vout; o.pos = vec4<f32>(p, 0.0, 1.0); o.col = vec3<f32>(0.5); return o;
            }
        "#;
        for (name, declared) in [("first", "first"), ("second", "second")] {
            let (msl, translated) =
                compile_stage_to_msl(name, src, naga::ShaderStage::Vertex).expect("MSL");
            assert_eq!(translated, declared);
            assert!(
                msl.contains(&format!(" {declared}(")),
                "only the requested entry is emitted: {msl}"
            );
            let other = if name == "first" { "second" } else { "first" };
            assert!(
                !msl.contains(&format!(" {other}(")),
                "the other entry is NOT emitted: {msl}"
            );
        }
    }

    /// Reserved-name collision: both `vertex` and `vertex_` declared. Each
    /// request emits one entry; naga disambiguates (`vertex_` → `vertex_1`).
    #[test]
    fn compile_stage_to_msl_disambiguates_reserved_name_collisions() {
        let src = r#"
            struct Vout { @builtin(position) pos: vec4<f32>, @location(0) col: vec3<f32> }
            @vertex fn vertex(@location(0) p: vec2<f32>) -> Vout {
                var o: Vout; o.pos = vec4<f32>(p, 0.0, 1.0); o.col = vec3<f32>(1.0); return o;
            }
            @vertex fn vertex_(@location(0) p: vec2<f32>) -> Vout {
                var o: Vout; o.pos = vec4<f32>(p, 0.0, 1.0); o.col = vec3<f32>(0.5); return o;
            }
        "#;
        let (_, t1) = compile_stage_to_msl("vertex", src, naga::ShaderStage::Vertex).unwrap();
        let (_, t2) = compile_stage_to_msl("vertex_", src, naga::ShaderStage::Vertex).unwrap();
        assert_eq!((t1.as_str(), t2.as_str()), ("vertex_", "vertex_1"));
    }

    /// The leak test the owning helper was factored out for (M1′ in-session
    /// verify, by a temporary edit: leaking `vs`/`fs` inside
    /// `compile_render_pipeline` left every test green). Hand the compile
    /// path's owning step two functions we hold ALIASES on; it must
    /// consume exactly its own +1 on each — on BOTH paths:
    ///
    /// - success: release the returned state FIRST (under `MTLDebugDevice`
    ///   it owns a reference on each function, which would otherwise mask a
    ///   success-path leak in that mode), then exactly one reference per
    ///   function must remain — ours: `before − after == (1, 1)` and
    ///   `after == (1, 1)`, in both layer modes;
    /// - failure (a fragment whose colour output has too few components for
    ///   BGRA8Unorm — Metal rejects the pair at pipeline creation): nothing
    ///   else retains, so the exact delta `(1, 1)` is directly observable.
    ///
    /// Never assert a count across a LIVE build — it is runtime-dependent
    /// (production device: unchanged; debug device: +1). Handoff invariant 7.
    #[test]
    #[serial]
    fn compile_path_consumes_both_function_plus_ones() {
        // The leak test the owning helper was factored out for (M1′ in-
        // session verify, by mutation: leaking `vs`/`fs` inside
        // `compile_render_pipeline` left 47/47 green). `MTLDebugDevice`
        // (MTL_DEBUG_LAYER=1) retains the functions itself while the state
        // is built, which masks a delta-of-one across a SUCCESSFUL build —
        // so the success half asserts the property the product relies on
        // (the state outlives the functions, and the functions survive the
        // compile path via the alias), and the PipelineFailed half — where
        // nothing else retains — asserts the exact delta of one.
        let Some(rig) = Rig::new() else { return };
        let device = rig.device.raw_device();
        let count = |p: *mut c_void| -> u64 {
            let n: u64 = unsafe { msg_send![obj(p), retainCount] };
            n
        };
        unsafe {
            // --- success path ---
            let vs = compile_function(device, "vs_main", TRIANGLE_VS, naga::ShaderStage::Vertex)
                .expect("vertex function");
            let fs = compile_function(device, "fs_main", TRIANGLE_FS, naga::ShaderStage::Fragment)
                .expect("fragment function");
            let _: () = msg_send![obj(vs), retain]; // alias
            let _: () = msg_send![obj(fs), retain]; // alias
            let before = (count(vs), count(fs));
            let state = state_from_plus_one_functions(
                device,
                vs,
                fs,
                &triangle_bindings(),
                &triangle_config(),
            )
            .expect("pipeline state");
            // Release the state FIRST: under MTLDebugDevice it owns a
            // reference on each function (review r1 P2 — with the state
            // alive, a success-path leak is masked in that mode). With the
            // state gone, exactly one reference per function must remain —
            // ours — in BOTH modes.
            release_objc(state);
            let after = (count(vs), count(fs));
            assert_eq!(
                (before.0 - after.0, before.1 - after.1),
                (1, 1),
                "success path consumes exactly the compile path's +1 per function \
                 (state released before measuring): before {before:?} after {after:?}"
            );
            assert_eq!(after, (1, 1), "only the test aliases remain: {after:?}");
            release_objc(vs);
            release_objc(fs);

            // --- PipelineFailed path: a fragment whose colour output has too
            //     few components for BGRA8Unorm — Metal rejects the pair at
            //     `newRenderPipelineStateWithDescriptor:`. Nothing retained
            //     the functions here, so the compile path's release is
            //     exactly observable: each drops by exactly one.
            let bad_fs = compile_function(
                device,
                "fs_main",
                "@fragment fn fs_main() -> @location(0) f32 { return 1.0; }",
                naga::ShaderStage::Fragment,
            )
            .expect("fragment function (too few components)");
            let vs2 = compile_function(device, "vs_main", TRIANGLE_VS, naga::ShaderStage::Vertex)
                .expect("vertex function");
            let _: () = msg_send![obj(vs2), retain];
            let _: () = msg_send![obj(bad_fs), retain];
            let before = (count(vs2), count(bad_fs));
            let r = state_from_plus_one_functions(
                device,
                vs2,
                bad_fs,
                &triangle_bindings(),
                &triangle_config(),
            );
            let after = (count(vs2), count(bad_fs));
            let err = r.expect_err("too-few-component fragment must fail pipeline creation");
            assert!(
                matches!(err, GraphicsError::PipelineFailed { .. }),
                "a link-time rejection is PipelineFailed, got {err:?}"
            );
            assert!(
                err.to_string().contains("does not have enough components"),
                "Metal's own diagnosis is surfaced: {err}"
            );
            assert_eq!(
                (before.0 - after.0, before.1 - after.1),
                (1, 1),
                "PipelineFailed path releases exactly one +1 per function: before {before:?} after {after:?}"
            );
            release_objc(vs2);
            release_objc(bad_fs);
        }
    }

    /// The one thing `compile_render_pipeline` relies on, stated as a test:
    /// after the compile path releases its own +1 on each `MTLFunction`, the
    /// `MTLRenderPipelineState` is still alive, and each function dropped by
    /// exactly one (the alias keeps it at ≥1). Runtime-independent by design —
    /// see the MTLDebugDevice note inside.
    #[test]
    #[serial]
    fn compile_path_releasing_its_function_plus_ones_leaves_the_state_alive() {
        // The ONE thing `compile_render_pipeline` relies on, stated as a
        // test: after it releases its own +1 on each `MTLFunction`, the
        // `MTLRenderPipelineState` is still alive and queryable. The state
        // holds compiled IR ("a function handle … at the Metal IR level"); it
        // does not need the function objects.
        //
        // Do NOT assert retainCounts across `build_pipeline_state` — they are
        // runtime-dependent and the absolute numbers differ by device:
        //   • production `MTLDevice`: the state does NOT retain its inputs
        //     (counts unchanged: before (2,2) → held (2,2));
        //   • `MTLDebugDevice` (installed by `MTL_DEBUG_LAYER=1`): it DOES
        //     retain them for validation tracking (before (2,2) → held (3,3)).
        // A test asserting either number fails in the other mode (in-session
        // verify: 6/6 RED with the layer on, green with it off). Same lesson
        // as M0 r2 — "assert deltas, not absolutes" — one level deeper: when
        // the COUNT is runtime-dependent, assert the PROPERTY, not the count.
        let Some(rig) = Rig::new() else { return };
        let device = rig.device.raw_device();
        unsafe {
            let vs = compile_function(device, "vs_main", TRIANGLE_VS, naga::ShaderStage::Vertex)
                .expect("vertex function");
            let fs = compile_function(device, "fs_main", TRIANGLE_FS, naga::ShaderStage::Fragment)
                .expect("fragment function");
            // Test-side alias (+1 each) so both outlive the compile-path release.
            let _: () = msg_send![obj(vs), retain];
            let _: () = msg_send![obj(fs), retain];
            let count = |p: *mut c_void| -> u64 {
                let n: u64 = msg_send![obj(p), retainCount];
                n
            };

            let state =
                build_pipeline_state(device, vs, fs, &triangle_bindings(), &triangle_config())
                    .expect("pipeline state");
            let held = (count(vs), count(fs));

            // Exactly what `compile_render_pipeline` does with its +1s.
            release_objc(vs);
            release_objc(fs);
            let after = (count(vs), count(fs));
            // PROPERTY: each function dropped by exactly one and is still
            // alive (held at least by the test alias) — i.e. the compile
            // path released exactly its own reference, no more.
            assert_eq!(
                (held.0 - after.0, held.1 - after.1),
                (1, 1),
                "the compile path releases exactly its own function +1s: held {held:?} after {after:?}"
            );
            assert!(
                after.0 >= 1 && after.1 >= 1,
                "both functions outlive the compile-path release via the alias: {after:?}"
            );
            // PROPERTY: the state is self-contained — it outlives the functions.
            release_objc(vs);
            release_objc(fs);
            let n: u64 = msg_send![obj(state), retainCount];
            assert!(
                n >= 1,
                "state is alive after its functions are gone (retainCount {n})"
            );
            release_objc(state);
        }
    }

    // ---- M1′ device-free unit tests (run on every CI runner) ----

    /// naga's `[[attribute(N)]]` mapping is the WGSL `@location(N)`
    /// identity (probed), and the entry point is emitted as a `vertex`
    /// function named exactly `vs_main`.
    #[test]
    fn compile_stage_to_msl_vertex_emits_attribute_per_location() {
        let (msl, msl_entry) =
            compile_stage_to_msl("vs_main", TRIANGLE_VS, naga::ShaderStage::Vertex)
                .expect("vertex MSL");
        assert!(msl.contains("[[attribute(0)]]"), "location 0: {msl}");
        assert!(msl.contains("[[attribute(1)]]"), "location 1: {msl}");
        assert!(msl.contains("vertex "), "a vertex entry point: {msl}");
        // `vs_main` is not an MSL reserved word, so naga keeps it — but the
        // name that matters is the TRANSLATED one the function returns
        // (review r1 P1: "preserved" was only true for these fixtures).
        assert_eq!(msl_entry, "vs_main");
        assert!(
            msl.contains("vs_main("),
            "the translated name is declared: {msl}"
        );
    }

    /// Review r1 P1: naga renames entry points whose WGSL name is reserved
    /// in MSL by appending `_`. The translated name is what reaches
    /// `newFunctionWithName:`; this pins the mapping device-free.
    #[test]
    fn compile_stage_to_msl_translates_msl_reserved_entry_names() {
        for (wgsl, msl_name) in [("vertex", "vertex_"), ("main", "main_")] {
            let src = TRIANGLE_VS.replace("vs_main", wgsl);
            let (msl, translated) =
                compile_stage_to_msl(wgsl, &src, naga::ShaderStage::Vertex).expect("MSL");
            assert_eq!(translated, msl_name, "WGSL '{wgsl}' → MSL '{msl_name}'");
            // Declared as `vertex <Output> <name>(…)`: the name is the last
            // token before the parenthesis, so match on ` <name>(`.
            assert!(
                msl.contains(&format!(" {msl_name}(")),
                "declared under the translated name: {msl}"
            );
            assert!(
                !msl.contains(&format!(" {wgsl}(")),
                "the reserved WGSL name is NOT the declared one: {msl}"
            );
        }
    }

    /// The fragment stage lowers to a `fragment` function whose
    /// `@location(0)` output is `[[color(0)]]` — the BGRA8 attachment's slot.
    #[test]
    fn compile_stage_to_msl_fragment_emits_color0() {
        let (msl, msl_entry) =
            compile_stage_to_msl("fs_main", TRIANGLE_FS, naga::ShaderStage::Fragment)
                .expect("fragment MSL");
        assert_eq!(msl_entry, "fs_main");
        assert!(msl.contains("fragment "), "a fragment entry point: {msl}");
        assert!(msl.contains("[[color(0)]]"), "colour slot 0: {msl}");
    }

    /// The three enum tables carry the header's values for EVERY variant
    /// (an exhaustive `match` with no wildcard — these asserts document the
    /// values, and a new variant cannot silently fall through).
    #[test]
    fn to_mtl_tables_are_exhaustive() {
        assert_eq!(to_mtl_vertex_format(crate::VertexFormat::Float32x2), 29);
        assert_eq!(to_mtl_vertex_format(crate::VertexFormat::Float32x3), 30);
        assert_eq!(to_mtl_vertex_format(crate::VertexFormat::Float32x4), 31);

        assert_eq!(to_mtl_topology(crate::Topology::PointList), 0);
        assert_eq!(to_mtl_topology(crate::Topology::LineList), 1);
        assert_eq!(to_mtl_topology(crate::Topology::LineStrip), 2);
        assert_eq!(to_mtl_topology(crate::Topology::TriangleList), 3);
        assert_eq!(to_mtl_topology(crate::Topology::TriangleStrip), 4);

        assert_eq!(to_mtl_cull_mode(crate::CullMode::None), 0);
        assert_eq!(to_mtl_cull_mode(crate::CullMode::Front), 1);
        assert_eq!(to_mtl_cull_mode(crate::CullMode::Back), 2);
    }

    /// A WGSL parse failure is a `CompileFailed` naming the stage, the
    /// entry point, and naga's diagnostic.
    #[test]
    fn compile_stage_to_msl_rejects_bad_wgsl() {
        let err = compile_stage_to_msl("vs_main", "this is not wgsl", naga::ShaderStage::Vertex)
            .expect_err("malformed WGSL");
        assert!(
            matches!(err, GraphicsError::CompileFailed { stage, .. } if stage == "vertex"),
            "expected a vertex CompileFailed, got {err:?}"
        );
        assert!(
            err.to_string().contains("vs_main"),
            "names the entry: {err}"
        );
    }
}

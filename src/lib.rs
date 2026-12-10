// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! # Goldenweek — Thin GPU Graphics Abstraction
//!
//! > Render pipelines, frames, and presentation. Compute stays in
//! > [`borsalino`](https://crates.io/crates/borsalino).
//!
//! Goldenweek is the graphics sibling of Borsalino. Where Borsalino is a
//! minimal, synchronous **compute** abstraction over Metal and Vulkan,
//! Goldenweek is the same shape applied to **rendering**: write WGSL vertex
//! and fragment shaders, compile a render pipeline, draw into a frame, and
//! present it to a surface. No windowing, no scene graph, no materials —
//! those belong to higher layers (Baedeker's host, Miriami's framework).
//!
//! ## Design
//!
//! - **Surface-agnostic (P4 refusal):** Goldenweek never owns a window.
//!   The caller provides a [`SurfaceHandle`] (a Core Animation layer on
//!   macOS, a Vulkan `VkSurfaceKHR` elsewhere). This keeps Goldenweek a
//!   pure device library with no windowing-system dependency.
//! - **WGSL-first:** Shaders are authored in WGSL. The Metal backend will
//!   translate vertex/fragment to MSL via naga; the Vulkan backend to
//!   SPIR-V via naga. One shader source, two backends.
//! - **Synchronous frame loop:** `acquire → draw → present` blocks until
//!   the frame is displayed. No async runtime, matching Borsalino's
//!   dispatch model.
//! - **Opaque-handle backend isolation:** Render pipelines, buffers, and
//!   frames are opaque handles carrying a raw pointer and a backend drop
//!   function — no coupling between this module and the backend modules.
//!
//! ## Backends
//!
//! | Feature  | Platform       | Status (v0.1)                                          |
//! |----------|----------------|--------------------------------------------------------|
//! | `metal`  | macOS          | 🚧 frame loop + readback (M0); pipelines/draw land M1′–M2′  |
//! | `vulkan` | Linux, Windows | ✅ swapchain · pipeline · draw · verified readback     |
//!
//! v0.1 ships the [`GraphicsBackend`] trait, the opaque handle types, and a
//! [`NoBackendStub`] that returns [`GraphicsError::NoBackend`] for every
//! operation. The Vulkan backend is the first target (mirroring Borsalino's
//! development order).
//!
//! ## Status
//!
//! Pre-release. The trait surface is stabilising. The Vulkan backend is
//! complete; the Metal backend is landing in milestones (M0: frame loop +
//! readback).

#![warn(missing_docs)]
#![warn(clippy::all)]

mod error;
mod frame;

#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub mod vulkan;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub mod metal;

/// Backend-neutral reflection + vertex-layout validation (`M1′`).
///
/// Compiled whenever a backend module is — Vulkan on Linux, Metal on macOS —
/// so its tests run on both CI platforms and the four-config matrix never
/// carries a missing import. (Phase A, this PR: only `vulkan.rs` calls it; the
/// Metal caller lands in Phase B. `src/reflect.rs` carries a scoped
/// dead-code allowance on the three functions for exactly that interim.)
#[cfg(any(
    all(feature = "vulkan", not(target_os = "macos")),
    all(feature = "metal", target_os = "macos")
))]
mod reflect;

pub use error::{GraphicsError, Result};
pub use frame::Frame;

use std::ffi::c_void;

// ── Surface ownership (P4: Goldenweek never owns a window) ─────────

/// An externally-provided presentation surface.
///
/// Goldenweek refuses to own a window — the caller (a Baedeker host, the
/// Miriami framework, or a native application) creates the platform surface
/// and hands it in. This keeps Goldenweek free of any windowing-system
/// dependency (`winit`, `raw-window-handle` as a runtime, etc.).
///
/// Backends interpret the handle natively:
///
/// - **Metal:** a `CAMetalLayer` pointer.
/// - **Vulkan:** a `VkSurfaceKHR`. It must belong to the same
///   `VkInstance` as the Zunesha device the backend is constructed over
///   (the surface and device must share an instance); the backend always
///   derives the instance from the device, which is why the handle carries
///   no instance of its own (the field was removed 2026-10-12 — it was
///   documented-but-never-read surface area).
///
/// # Safety
///
/// The caller guarantees the pointed-to platform object is a valid,
/// graphics-presentable surface for the current device and that it outlives
/// every [`GraphicsBackend`] initialised from it.
#[non_exhaustive]
pub enum SurfaceHandle {
    /// macOS: a `CAMetalLayer` pointer.
    #[cfg(target_os = "macos")]
    MetalLayer(*mut c_void),
    /// Linux / Windows: a Vulkan `VkSurfaceKHR`.
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    VulkanSurface {
        /// The `VkSurfaceKHR` handle.
        surface: *mut c_void,
    },
}

// ── Pipeline configuration ────────────────────────────────────────

/// How vertices are assembled into primitives by the input assembler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Topology {
    /// Independent triangles (default).
    #[default]
    TriangleList,
    /// Connected triangle strip.
    TriangleStrip,
    /// Independent line segments.
    LineList,
    /// Connected line strip.
    LineStrip,
    /// One point per vertex.
    PointList,
}

/// Which face winding the rasterizer discards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CullMode {
    /// No culling — draw both faces (default).
    #[default]
    None,
    /// Discard front-facing primitives.
    Front,
    /// Discard back-facing primitives.
    Back,
}

// ── Depth test ──────────────────────────────────────────────────────────

/// Depth comparison function for the fixed-function depth test.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CompareOp {
    /// Never passes.
    Never,
    /// Passes when the fragment's depth is less than the buffer (default).
    #[default]
    Less,
    /// Passes on exact equality.
    Equal,
    /// Passes when less than or equal — the usual choice for overlapping
    /// coplanar geometry.
    LessEqual,
    /// Passes when the fragment's depth is greater than the buffer.
    Greater,
    /// Passes when different.
    NotEqual,
    /// Passes when greater than or equal.
    GreaterEqual,
    /// Always passes (depth write still applies when enabled).
    Always,
}

/// Fixed-function depth test / write state (v0.1 has no stencil).
///
/// Selected per pipeline via [`PipelineConfig::depth`]. The backend owns a
/// depth buffer sized to the swapchain regardless — the attachment is part
/// of the render pass — but fragments only consult it when a pipeline
/// configures a `DepthState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DepthState {
    /// Comparison a fragment must pass to be written.
    pub compare: CompareOp,
    /// Whether passing fragments write their depth to the depth buffer.
    pub write_enable: bool,
}

impl Default for DepthState {
    /// The conventional depth setup: pass when nearer, and write.
    fn default() -> Self {
        Self {
            compare: CompareOp::Less,
            write_enable: true,
        }
    }
}

// ── Color blending ───────────────────────────────────────────────────────

/// Factor a color channel is multiplied by before the blend addition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlendFactor {
    /// `0` — drop the channel's contribution.
    Zero,
    /// `1` — use the value unchanged.
    One,
    /// The source alpha channel.
    SrcAlpha,
    /// `1 - src_alpha` — the classic transparency pairing with
    /// [`SrcAlpha`](BlendFactor::SrcAlpha).
    OneMinusSrcAlpha,
    /// The source color channel itself (multiply blend).
    SrcColor,
    /// `1 - src_color`.
    OneMinusSrcColor,
    /// The destination color channel (multiplicative fade).
    DstColor,
    /// `1 - dst_color`.
    OneMinusDstColor,
}

/// Fixed-function additive color blend for the single color target (v0.1:
/// blend op `Add` only; the alpha channel uses the same factors).
///
/// Selected per pipeline via [`PipelineConfig::blend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlendMode {
    /// Factor applied to the incoming (source) fragment color.
    pub src_factor: BlendFactor,
    /// Factor applied to the existing (destination) color.
    pub dst_factor: BlendFactor,
}

impl BlendMode {
    /// Classic alpha blend: `src * src_alpha + dst * (1 - src_alpha)`.
    #[must_use]
    pub const fn alpha() -> Self {
        Self {
            src_factor: BlendFactor::SrcAlpha,
            dst_factor: BlendFactor::OneMinusSrcAlpha,
        }
    }

    /// Additive glow: `src * src_alpha + dst` — brightens what is behind.
    #[must_use]
    pub const fn additive() -> Self {
        Self {
            src_factor: BlendFactor::SrcAlpha,
            dst_factor: BlendFactor::One,
        }
    }

    /// Multiplicative fade: `src * dst + dst * 0` — tints what is behind.
    #[must_use]
    pub const fn multiply() -> Self {
        Self {
            src_factor: BlendFactor::DstColor,
            dst_factor: BlendFactor::Zero,
        }
    }
}

/// Numeric format of a single vertex attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexFormat {
    /// Two 32-bit floats — WGSL `vec2<f32>`.
    Float32x2,
    /// Three 32-bit floats — WGSL `vec3<f32>`.
    Float32x3,
    /// Four 32-bit floats — WGSL `vec4<f32>`.
    Float32x4,
}

impl VertexFormat {
    /// Size in bytes of one element of this format.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            VertexFormat::Float32x2 => 8,
            VertexFormat::Float32x3 => 12,
            VertexFormat::Float32x4 => 16,
        }
    }
}

/// Description of a single vertex attribute bound at draw time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VertexAttribute {
    /// WGSL `@location(N)` the attribute feeds.
    pub location: u32,
    /// Byte offset of the attribute within one vertex.
    pub offset: u32,
    /// In-memory format of the attribute data.
    pub format: VertexFormat,
}

/// Input rate of a vertex-input binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexInputRate {
    /// One element per vertex.
    Vertex,
    /// One element per instance.
    Instance,
}

/// One vertex-input buffer binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VertexBindingLayout {
    /// Number of bytes between consecutive elements.
    pub stride: u32,
    /// Whether the binding advances per vertex or per instance.
    pub rate: VertexInputRate,
    /// Attributes read from this binding (offsets are within one element).
    pub attributes: Vec<VertexAttribute>,
}

// ── Index buffers (M3′) ───────────────────────────────────────────

/// Element width of an index buffer.
///
/// Both types are core Vulkan 1.0 (`VK_INDEX_TYPE_UINT16` /
/// `VK_INDEX_TYPE_UINT32`) and core Metal — no feature or extension is
/// involved. `U16` is the sprite-batch default: four shared vertices and six
/// indices per quad rarely need more than 65 535 of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum IndexType {
    /// 16-bit indices — two bytes per index.
    #[default]
    U16,
    /// 32-bit indices — four bytes per index.
    U32,
}

impl IndexType {
    /// Size in bytes of one index of this type.
    #[must_use]
    pub const fn byte_size(self) -> u32 {
        match self {
            IndexType::U16 => 2,
            IndexType::U32 => 4,
        }
    }
}

/// Index-buffer view for an indexed draw (M3′).
///
/// `offset` is in **bytes** from the buffer start (Vulkan binds it directly as
/// the index-buffer offset; Metal uses it as `indexBufferOffset`). `count` is
/// the number of *indices* — the index count IS the draw count, which is why
/// the indexed draw methods carry no `vertex_count`.
///
/// The index buffer is **not** a vertex binding:
/// [`PipelineConfig::vertex_bindings`] still describes the vertex stream(s)
/// only, and the index buffer is invisible to shader-input reflection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IndexRange {
    /// Element width of the indices.
    pub ty: IndexType,
    /// Byte offset of the first index from the buffer start. Must be a
    /// multiple of [`IndexType::byte_size`].
    pub offset: u32,
    /// Number of indices to draw. Must be non-zero.
    pub count: u32,
}

/// Graphics pipeline state compiled into a [`RenderPipeline`].
///
/// v0.1 deliberately refuses depth/stencil, blend, and multisample state
/// (the flat-triangle slice). Each is reintroduced only when a concrete
/// need justifies the surface-area growth.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct PipelineConfig {
    /// Primitive assembly topology.
    pub topology: Topology,
    /// Face culling mode.
    pub cull_mode: CullMode,
    /// Vertex-input bindings, in binding order (binding index = list
    /// position). v0.1 draw arity: AT MOST ONE Vertex-rate binding and
    /// AT MOST ONE Instance-rate binding (compile_render_pipeline
    /// rejects more with InvalidArgument); the list shape is the
    /// future multi-stream surface.
    pub vertex_bindings: Vec<VertexBindingLayout>,
    /// Fixed-function depth test / write. `None` (default) disables the
    /// depth test entirely — fragments pass through in draw order.
    pub depth: Option<DepthState>,
    /// Fixed-function color blend. `None` (default) writes fragments
    /// opaquely.
    pub blend: Option<BlendMode>,
}

// ── Opaque handle types ───────────────────────────────────────────

/// Handle to a compiled render pipeline.
///
/// Created by [`GraphicsBackend::compile_render_pipeline`] from a WGSL
/// vertex + fragment pair and a [`PipelineConfig`]. Wraps a backend-specific
/// pipeline object (Metal `MTLRenderPipelineState`, Vulkan `VkPipeline`).
///
/// # Drop behaviour
///
/// When dropped, releases its GPU resources via the backend-specific drop
/// function stored at construction time.
pub struct RenderPipeline {
    pub(crate) raw: *mut c_void,
    pub(crate) drop_fn: fn(*mut c_void),
}

impl std::fmt::Debug for RenderPipeline {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderPipeline")
            .field("raw", &self.raw)
            .finish()
    }
}

// Safety: the raw pointer is an opaque backend handle. Backends guarantee
// thread-safe access to compiled pipeline state (it is immutable after
// construction).
unsafe impl Send for RenderPipeline {}
unsafe impl Sync for RenderPipeline {}

impl Drop for RenderPipeline {
    fn drop(&mut self) {
        (self.drop_fn)(self.raw);
    }
}

/// Handle to a GPU buffer of vertex / index / uniform data.
///
/// Created by [`GraphicsBackend::create_buffer`]. Under the shared-device
/// architecture (Zunesha ADR 0001) a Goldenweek buffer **wraps a
/// `zunesha::Buffer`**: a buffer Borsalino filled by compute can be bound as a
/// vertex buffer here with zero copies.
///
/// # Drop behaviour
///
/// When dropped, releases its GPU resources (via the Zunesha buffer's own
/// destructor). Must not outlive the backend, and in-flight frames reading it
/// must complete first — the synchronous `present` guarantees this.
pub struct GpuBuffer {
    pub(crate) raw: *mut c_void,
    pub(crate) len: usize,
    pub(crate) drop_fn: fn(*mut c_void),
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("raw", &self.raw)
            .field("len", &self.len)
            .finish()
    }
}

unsafe impl Send for GpuBuffer {}
unsafe impl Sync for GpuBuffer {}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        (self.drop_fn)(self.raw);
    }
}

// ── Textures (M1) ─────────────────────────────────────────────────

/// Description of an immutable texture to create (M1).
///
/// Textures are created and uploaded in one call — [`GraphicsBackend::
/// create_texture`] — and cannot be mutated afterwards. Glyph atlases
/// rebuild rather than update (Miriami's model); in-place updates belong
/// to the M2 compute-written-texture conversation (Zunesha ADR 0005
/// Phase 2's ownership ledger).
///
/// `data` is tightly-packed `RGBA8`, row-major, top-left origin,
/// `len == width * height * 4`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    /// Width in texels. Both dimensions must be non-zero.
    pub width: u32,
    /// Height in texels.
    pub height: u32,
}

impl TextureDesc {
    /// Validate the descriptor against an upload payload.
    ///
    /// Returns the expected byte length (`w * h * 4`) on success, or
    /// `InvalidArgument` for a zero extent or a payload whose length is
    /// not exactly the tightly-packed RGBA8 stride.
    pub fn validate(&self, data: &[u8]) -> Result<usize> {
        if self.width == 0 || self.height == 0 {
            return Err(GraphicsError::InvalidArgument {
                message: format!(
                    "texture extent must be non-zero (got {}x{})",
                    self.width, self.height
                ),
            });
        }
        // Checked arithmetic: u32::MAX extents must error, not panic
        // (review round 1, P1).
        let Some(expected) = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|texels| texels.checked_mul(4))
        else {
            return Err(GraphicsError::InvalidArgument {
                message: format!(
                    "texture extent overflows the address space ({}x{})",
                    self.width, self.height
                ),
            });
        };
        if data.len() != expected {
            return Err(GraphicsError::InvalidArgument {
                message: format!(
                    "RGBA8 texture data must be exactly w*h*4 bytes ({}x{} expects {expected}, got {})",
                    self.width,
                    self.height,
                    data.len()
                ),
            });
        }
        Ok(expected)
    }
}

/// Texel filtering for a [`Texture`]'s sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterMode {
    /// Nearest-neighbour — exact texel reads (verification images,
    /// pixel-art atlases).
    Nearest,
    /// Linear interpolation between the four nearest texels.
    #[default]
    Linear,
}

/// An immutable, uploaded, sampleable image (M1).
///
/// Opaque handle — the backend owns the GPU resources and destroys them
/// on drop. Bound by [`GraphicsBackend::draw_textured`] as **set 0**:
/// the sampled image at **binding 0** and its sampler at **binding 1**
/// (WGSL: `texture_2d<f32>` `@group(0) @binding(0)` + `sampler`
/// `@group(0) @binding(1)` — WGSL/naga cannot express Vulkan's
/// combined-image-sampler; this split is the expressible form). Must not
/// outlive the backend; textures bound into a frame that is still being
/// recorded are retired at that frame's completion, not destroyed
/// out from under it.
pub struct Texture {
    pub(crate) raw: *mut c_void,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) drop_fn: fn(*mut c_void),
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Texture")
            .field("raw", &self.raw)
            .field("width", &self.width)
            .field("height", &self.height)
            .finish()
    }
}

unsafe impl Send for Texture {}
unsafe impl Sync for Texture {}

impl Drop for Texture {
    fn drop(&mut self) {
        (self.drop_fn)(self.raw);
    }
}

// (`Frame` lives in `src/frame.rs` — see `pub use frame::Frame`.)

// ── Trait ─────────────────────────────────────────────────────────

/// Backend-agnostic GPU graphics interface.
///
/// Each backend (Metal on macOS, Vulkan elsewhere) implements this trait.
/// Construction is backend-specific — a concrete backend is built against a
/// borrowed Zunesha device and an externally-provided [`SurfaceHandle`] (e.g.
/// `vulkan::VulkanBackend::new`); this trait covers only the runtime
/// operations.
///
/// # Frame lifecycle
///
/// ```text
/// acquire_frame() -> Frame
/// draw(&mut Frame, &RenderPipeline, &GpuBuffer, count)   // zero or more
/// present(Frame)                                          // consumes
/// ```
///
/// `acquire` blocks until a swapchain image is available; `draw` records a
/// draw call into the frame; `present` queues the frame for display and
/// blocks until it is safe to begin the next frame.
pub trait GraphicsBackend: Sized {
    /// Compile a WGSL vertex + fragment pair into a render pipeline.
    ///
    /// `vertex_entry` / `fragment_entry` name the `@vertex` / `@fragment`
    /// functions in their respective sources. The [`PipelineConfig`] bakes
    /// topology, culling, and vertex layout into the pipeline object.
    fn compile_render_pipeline(
        &self,
        vertex_entry: &str,
        vertex_source: &str,
        fragment_entry: &str,
        fragment_source: &str,
        config: &PipelineConfig,
    ) -> Result<RenderPipeline>;

    /// Allocate a GPU buffer and upload `data`.
    ///
    /// Used for vertex, index, or uniform storage. The buffer's
    /// interpretation at draw time is fixed by the pipeline's
    /// [`VertexBindingLayout`] list.
    fn create_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<GpuBuffer>;

    /// Adopt an externally-created `zunesha::Buffer` as a `GpuBuffer`
    /// WITHOUT any Goldenweek-side upload — the buffer's contents were
    /// written by another client of the shared device (Borsalino's
    /// dispatch, or zunesha's own staging). Zero copies, zero
    /// re-uploads: the draw reads the same physical buffer.
    ///
    /// Same-graphics-queue writes only in v0.1: queue FIFO ordering
    /// makes the writes visible to subsequently recorded draws.
    /// Cross-family (compute-queue) writes require ownership transfer
    /// — deliberately out of scope (M2 / Zunesha ADR 0005 Phase 2).
    #[cfg(all(feature = "vulkan", not(target_os = "macos")))]
    /// `device` is the shared device the buffer was created on — it must
    /// be the device this backend borrowed (checked by identity), and the
    /// buffer itself must answer to that device (zunesha
    /// `owns_buffer`, since zunesha 0.3) — a foreign-device buffer is
    /// rejected before any Vulkan command. The import's provenance is
    /// validated by the substrate, not by caller assertion.
    ///
    /// Rejection is NON-CONSUMING: every `Err` carries the buffer back
    /// ([`GraphicsError::ImportRejected`]) — no adoption happened and
    /// the caller retains it for their own disposition.
    fn import_zunesha_buffer(
        &self,
        device: &zunesha::vulkan::VulkanDevice,
        buffer: zunesha::Buffer,
    ) -> Result<GpuBuffer>;

    /// Create an immutable texture and upload `data` (M1).
    ///
    /// `desc.validate` fixes the contract: tightly-packed RGBA8,
    /// `len == w * h * 4`, non-zero extent. The upload is complete when
    /// this returns (synchronous submit-and-wait) — the texture is
    /// immediately sampleable by [`draw_textured`](Self::draw_textured).
    fn create_texture(
        &self,
        desc: &TextureDesc,
        data: &[u8],
        filter: FilterMode,
    ) -> Result<Texture>;

    /// Record a textured draw call into `frame` (M1).
    ///
    /// Identical to [`draw`](Self::draw) except `texture` is bound as
    /// **set 0** — sampled image at binding 0, sampler at binding 1 (the
    /// WGSL/naga-expressible form of a combined sampler). The pipeline's
    /// fragment shader may sample it; a shader that does not reference
    /// the bindings simply does not sample them (set 0 is declared on
    /// every pipeline layout).
    fn draw_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        vertex_count: u32,
        texture: &Texture,
    ) -> Result<()>;

    /// Record a non-indexed instanced draw into `frame`.
    ///
    /// `vertices` is bound at the pipeline's Vertex-rate binding,
    /// `instances` at its Instance-rate binding; `vertex_count` and
    /// `instance_count` are the draw's first parameters.
    #[allow(clippy::too_many_arguments)]
    fn draw_instanced(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        instances: &GpuBuffer,
        vertex_count: u32,
        instance_count: u32,
    ) -> Result<()>;

    /// Record a non-indexed instanced textured draw into `frame`
    /// (the M1 texture set + the M3 instance binding).
    #[allow(clippy::too_many_arguments)]
    fn draw_instanced_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        instances: &GpuBuffer,
        vertex_count: u32,
        instance_count: u32,
        texture: &Texture,
    ) -> Result<()>;

    /// Record an INDEXED draw call into `frame` (M3′, the M3 follow-on).
    ///
    /// Identical to [`draw`](Self::draw) except the vertex stream is indexed:
    /// `indices` is bound as the index buffer at `index.offset` with
    /// `index.ty`'s element width, and the draw consumes `index.count`
    /// indices — the index count IS the draw count, so there is no
    /// `vertex_count`. `pipeline.vertex_bindings` still describes the vertex
    /// stream only; the index buffer is not a vertex binding.
    fn draw_indexed(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
    ) -> Result<()>;

    /// Record an INDEXED textured draw into `frame` (M3′).
    ///
    /// [`draw_indexed`](Self::draw_indexed) plus the M1 texture set: the
    /// sampled image (binding 0) and sampler (binding 1) of `texture` are
    /// bound as set 0.
    fn draw_indexed_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
        texture: &Texture,
    ) -> Result<()>;

    /// Record an INDEXED instanced draw into `frame` (M3′).
    ///
    /// The M3 instance stream plus the index buffer: `vertices` at the
    /// pipeline's Vertex-rate binding, `instances` at its Instance-rate
    /// binding, and `index.count` indices per instance.
    #[allow(clippy::too_many_arguments)]
    fn draw_indexed_instanced(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        instances: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
        instance_count: u32,
    ) -> Result<()>;

    /// Record an INDEXED instanced textured draw into `frame` (M3′).
    ///
    /// The complete draw surface: instance stream + index buffer + the M1
    /// texture set — the sprite-batch shape (shared geometry, per-instance
    /// transform, one atlas).
    #[allow(clippy::too_many_arguments)]
    fn draw_indexed_instanced_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        instances: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
        instance_count: u32,
        texture: &Texture,
    ) -> Result<()>;

    /// Acquire the next frame for rendering.
    ///
    /// Blocks until a swapchain image is available. Returns [`Frame`],
    /// which grants exclusive recording access until it is presented or
    /// dropped.
    fn acquire_frame(&self) -> Result<Frame>;

    /// Record a non-indexed draw call into `frame`.
    ///
    /// `vertices` is bound as vertex input (interpreted per the pipeline's
    /// `vertex_bindings`); `vertex_count` is the number of vertices to draw.
    /// Call zero or more times per frame before [`present`](Self::present).
    fn draw(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        vertex_count: u32,
    ) -> Result<()>;

    /// Queue `frame` for display and block until it is safe to acquire the
    /// next frame.
    ///
    /// Consumes the frame.
    fn present(&self, frame: Frame) -> Result<()>;
}

// ── Stub backend (compile-time sentinel) ──────────────────────────

/// Stub backend — no render backend compiled for this target.
///
/// Exists so that a backend-less build still type-checks and every
/// [`GraphicsBackend`] method returns [`GraphicsError::NoBackend`]. Will be
/// replaced by cfg-gated `metal::MetalBackend` / `vulkan::VulkanBackend`
/// when the render backends land.
pub struct NoBackendStub;

impl GraphicsBackend for NoBackendStub {
    fn compile_render_pipeline(
        &self,
        _vertex_entry: &str,
        _vertex_source: &str,
        _fragment_entry: &str,
        _fragment_source: &str,
        _config: &PipelineConfig,
    ) -> Result<RenderPipeline> {
        Err(GraphicsError::NoBackend)
    }
    fn create_buffer<T: bytemuck::Pod>(&self, _data: &[T]) -> Result<GpuBuffer> {
        Err(GraphicsError::NoBackend)
    }
    #[cfg(all(feature = "vulkan", not(target_os = "macos")))]
    fn import_zunesha_buffer(
        &self,
        _device: &zunesha::vulkan::VulkanDevice,
        buffer: zunesha::Buffer,
    ) -> Result<GpuBuffer> {
        Err(GraphicsError::ImportRejected {
            message: "no graphics backend available for current platform".into(),
            buffer,
        })
    }
    fn create_texture(
        &self,
        _desc: &TextureDesc,
        _data: &[u8],
        _filter: FilterMode,
    ) -> Result<Texture> {
        Err(GraphicsError::NoBackend)
    }
    fn draw_textured(
        &self,
        _frame: &mut Frame,
        _pipeline: &RenderPipeline,
        _vertices: &GpuBuffer,
        _vertex_count: u32,
        _texture: &Texture,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend)
    }
    #[allow(clippy::too_many_arguments)]
    fn draw_instanced(
        &self,
        _frame: &mut Frame,
        _pipeline: &RenderPipeline,
        _vertices: &GpuBuffer,
        _instances: &GpuBuffer,
        _vertex_count: u32,
        _instance_count: u32,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend)
    }
    #[allow(clippy::too_many_arguments)]
    fn draw_instanced_textured(
        &self,
        _frame: &mut Frame,
        _pipeline: &RenderPipeline,
        _vertices: &GpuBuffer,
        _instances: &GpuBuffer,
        _vertex_count: u32,
        _instance_count: u32,
        _texture: &Texture,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend)
    }
    fn draw_indexed(
        &self,
        _frame: &mut Frame,
        _pipeline: &RenderPipeline,
        _vertices: &GpuBuffer,
        _indices: &GpuBuffer,
        _index: IndexRange,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend)
    }
    fn draw_indexed_textured(
        &self,
        _frame: &mut Frame,
        _pipeline: &RenderPipeline,
        _vertices: &GpuBuffer,
        _indices: &GpuBuffer,
        _index: IndexRange,
        _texture: &Texture,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend)
    }
    #[allow(clippy::too_many_arguments)]
    fn draw_indexed_instanced(
        &self,
        _frame: &mut Frame,
        _pipeline: &RenderPipeline,
        _vertices: &GpuBuffer,
        _instances: &GpuBuffer,
        _indices: &GpuBuffer,
        _index: IndexRange,
        _instance_count: u32,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend)
    }
    #[allow(clippy::too_many_arguments)]
    fn draw_indexed_instanced_textured(
        &self,
        _frame: &mut Frame,
        _pipeline: &RenderPipeline,
        _vertices: &GpuBuffer,
        _instances: &GpuBuffer,
        _indices: &GpuBuffer,
        _index: IndexRange,
        _instance_count: u32,
        _texture: &Texture,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend)
    }
    fn acquire_frame(&self) -> Result<Frame> {
        Err(GraphicsError::NoBackend)
    }
    fn draw(
        &self,
        _frame: &mut Frame,
        _pipeline: &RenderPipeline,
        _vertices: &GpuBuffer,
        _vertex_count: u32,
    ) -> Result<()> {
        Err(GraphicsError::NoBackend)
    }
    fn present(&self, _frame: Frame) -> Result<()> {
        Err(GraphicsError::NoBackend)
    }
}

// ── Top-level initialiser ─────────────────────────────────────────

/// Construct the Vulkan render backend over a borrowed Zunesha device and an
/// external surface.
///
/// A thin, cfg-gated convenience over `vulkan::VulkanBackend::new`, mirroring
/// `zunesha::init`. The device is borrowed (shared with Borsalino) — the
/// borrow checker enforces that it outlives the backend.
#[cfg(all(feature = "vulkan", not(target_os = "macos")))]
pub fn init<'a>(
    device: &'a zunesha::vulkan::VulkanDevice,
    surface: SurfaceHandle,
) -> Result<vulkan::VulkanBackend<'a>> {
    vulkan::VulkanBackend::new(device, surface)
}

/// Construct the Metal render backend over a borrowed Zunesha device and an
/// external `CAMetalLayer` surface.
///
/// The Metal twin of the `init` above (distinct name: Rust has no
/// overloads; `init` itself is Vulkan-gated and does not exist on macOS,
/// so it is named in prose rather than linked). The device is borrowed
/// (shared with Borsalino); the surface is caller-owned and must have been
/// created on the same `MTLDevice` as `device.raw_device()` — validated by
/// the constructor, which refuses with [`GraphicsError::InitFailed`] on
/// mismatch.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn init_metal<'a>(
    device: &'a zunesha::metal::MetalDevice,
    surface: SurfaceHandle,
) -> Result<metal::MetalBackend<'a>> {
    metal::MetalBackend::new(device, surface)
}

/// Reusable WGSL shaders for Goldenweek examples and first backend slices.
///
/// Use with [`GraphicsBackend::compile_render_pipeline`]:
///
/// ```ignore
/// let pipeline = gpu.compile_render_pipeline(
///     "vs_main", goldenweek::kernels::FLAT_TRIANGLE_VERT,
///     "fs_main", goldenweek::kernels::FLAT_TRIANGLE_FRAG,
///     &config,
/// )?;
/// ```
pub mod kernels {
    /// Minimal `@vertex` shader: passthrough 2D positions from
    /// `@location(0)` to clip space.
    pub const FLAT_TRIANGLE_VERT: &str = r#"
@vertex
fn vs_main(@location(0) position: vec2<f32>) -> @builtin(position) vec4<f32> {
    return vec4<f32>(position, 0.0, 1.0);
}
"#;

    /// Minimal `@fragment` shader: solid magenta output.
    pub const FLAT_TRIANGLE_FRAG: &str = r#"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
"#;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_default_is_triangle_list() {
        assert_eq!(Topology::default(), Topology::TriangleList);
    }

    #[test]
    fn cull_mode_default_is_none() {
        assert_eq!(CullMode::default(), CullMode::None);
    }

    #[test]
    fn pipeline_config_default_is_minimal() {
        let cfg = PipelineConfig::default();
        assert_eq!(cfg.topology, Topology::TriangleList);
        assert_eq!(cfg.cull_mode, CullMode::None);
        assert!(
            cfg.vertex_bindings.is_empty(),
            "no vertex-input bindings by default"
        );
        assert!(cfg.depth.is_none(), "no depth test by default (additive)");
        assert!(cfg.blend.is_none(), "no blending by default (additive)");
    }

    #[test]
    fn depth_state_defaults_to_less_write() {
        let d = DepthState::default();
        assert_eq!(d.compare, CompareOp::Less);
        assert!(d.write_enable);
    }

    #[test]
    fn alpha_blend_defaults_to_src_alpha() {
        let b = BlendMode::alpha();
        assert_eq!(b.src_factor, BlendFactor::SrcAlpha);
        assert_eq!(b.dst_factor, BlendFactor::OneMinusSrcAlpha);
    }

    #[test]
    fn vertex_format_byte_sizes() {
        assert_eq!(VertexFormat::Float32x2.byte_size(), 8);
        assert_eq!(VertexFormat::Float32x3.byte_size(), 12);
        assert_eq!(VertexFormat::Float32x4.byte_size(), 16);
    }

    /// A drop function that touches nothing — lets the stub test build
    /// zero-handle opaque types without a backend.
    fn noop_drop(_: *mut std::ffi::c_void) {}

    #[test]
    fn stub_reports_no_backend_for_the_draw_family() {
        // M3: the whole draw family — plain, textured, instanced,
        // instanced-textured — is a total surface on the stub. (The import
        // seam's NoBackend case lives with the Vulkan tests: a
        // `zunesha::Buffer` cannot be fabricated without a device.)
        let stub = NoBackendStub;
        let mut frame = Frame {
            raw: std::ptr::null_mut(),
            drop_fn: noop_drop,
        };
        let pipeline = RenderPipeline {
            raw: std::ptr::null_mut(),
            drop_fn: noop_drop,
        };
        let vertices = GpuBuffer {
            raw: std::ptr::null_mut(),
            len: 0,
            drop_fn: noop_drop,
        };
        let instances = GpuBuffer {
            raw: std::ptr::null_mut(),
            len: 0,
            drop_fn: noop_drop,
        };
        let indices = GpuBuffer {
            raw: std::ptr::null_mut(),
            len: 0,
            drop_fn: noop_drop,
        };
        let texture = Texture {
            raw: std::ptr::null_mut(),
            width: 1,
            height: 1,
            drop_fn: noop_drop,
        };
        assert!(matches!(
            stub.draw(&mut frame, &pipeline, &vertices, 3),
            Err(GraphicsError::NoBackend)
        ));
        assert!(matches!(
            stub.draw_textured(&mut frame, &pipeline, &vertices, 3, &texture),
            Err(GraphicsError::NoBackend)
        ));
        assert!(matches!(
            stub.draw_instanced(&mut frame, &pipeline, &vertices, &instances, 3, 2),
            Err(GraphicsError::NoBackend)
        ));
        assert!(matches!(
            stub.draw_instanced_textured(
                &mut frame, &pipeline, &vertices, &instances, 3, 2, &texture
            ),
            Err(GraphicsError::NoBackend)
        ));
        // M3′: the indexed half of the family is total on the stub too.
        let index = IndexRange {
            ty: IndexType::U16,
            offset: 0,
            count: 6,
        };
        assert!(matches!(
            stub.draw_indexed(&mut frame, &pipeline, &vertices, &indices, index),
            Err(GraphicsError::NoBackend)
        ));
        assert!(matches!(
            stub.draw_indexed_textured(&mut frame, &pipeline, &vertices, &indices, index, &texture),
            Err(GraphicsError::NoBackend)
        ));
        assert!(matches!(
            stub.draw_indexed_instanced(
                &mut frame, &pipeline, &vertices, &instances, &indices, index, 2
            ),
            Err(GraphicsError::NoBackend)
        ));
        assert!(matches!(
            stub.draw_indexed_instanced_textured(
                &mut frame, &pipeline, &vertices, &instances, &indices, index, 2, &texture
            ),
            Err(GraphicsError::NoBackend)
        ));
    }

    #[test]
    fn stub_reports_no_backend_for_every_operation() {
        // The stub must be a total, never-panicking surface: every method
        // returns NoBackend, so a backend-less build is well-defined.
        let stub = NoBackendStub;
        let pipeline = stub.compile_render_pipeline(
            "vs_main",
            kernels::FLAT_TRIANGLE_VERT,
            "fs_main",
            kernels::FLAT_TRIANGLE_FRAG,
            &PipelineConfig::default(),
        );
        assert!(matches!(pipeline, Err(GraphicsError::NoBackend)));

        let buffer = stub.create_buffer(&[0.0f32; 3]);
        assert!(matches!(buffer, Err(GraphicsError::NoBackend)));
    }

    // ---- M1: textures & sampled images ----

    #[test]
    fn texture_desc_rejects_zero_extent() {
        assert!(
            TextureDesc {
                width: 0,
                height: 2
            }
            .validate(&[0u8; 8])
            .is_err()
        );
        assert!(
            TextureDesc {
                width: 2,
                height: 0
            }
            .validate(&[0u8; 8])
            .is_err()
        );
    }

    #[test]
    fn texture_desc_rejects_bad_stride() {
        // RGBA8: len must be exactly w * h * 4.
        assert!(
            TextureDesc {
                width: 2,
                height: 2
            }
            .validate(&[0u8; 15])
            .is_err()
        );
        assert!(
            TextureDesc {
                width: 2,
                height: 2
            }
            .validate(&[0u8; 17])
            .is_err()
        );
        assert!(
            TextureDesc {
                width: 2,
                height: 2
            }
            .validate(&[0u8; 16])
            .is_ok()
        );
    }

    #[test]
    fn texture_desc_overflow_returns_error_not_panic() {
        // RED probe (review r1 P1): u32::MAX dims must not panic.
        let r = TextureDesc {
            width: u32::MAX,
            height: u32::MAX,
        }
        .validate(&[]);
        assert!(r.is_err());
    }
}

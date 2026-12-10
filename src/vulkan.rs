// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Vulkan render backend for Goldenweek.
//!
//! Constructed over a **borrowed** [`zunesha::vulkan::VulkanDevice`] (the shared
//! device substrate) and an externally-provided [`SurfaceHandle`]. Per Zunesha
//! ADR 0001 the device is shared between Borsalino (compute) and Goldenweek
//! (graphics), so this backend does **not** own the device — it borrows it
//! (`VulkanBackend<'a>`), and the borrow checker enforces what was previously a
//! documented invariant: the device outlives the backend.
//!
//! The full frame lifecycle is implemented: `acquire_frame` begins a command
//! buffer and the render pass (clearing to the backend's clear color),
//! [`VulkanBackend::draw`] records pipeline + vertex-buffer binds, and
//! `present` ends the pass, submits (waiting the acquire semaphore, signalling
//! the present semaphore + a fence), presents, and blocks on the fence so the
//! next acquire is safe — the synchronous frame loop the trait documents.
//!
//! Buffers created here are `zunesha::Buffer`s (zero-copy compute→render
//! interop, ADR 0001); `zunesha::vulkan::VulkanDevice::raw_buffer` recovers
//! the `VkBuffer` for binding.

use std::ffi::{CString, c_void};
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};

/// Serializes every graphics-QUEUE operation process-wide (review rounds
/// 5–6, P1). Per-backend render locks cannot synchronize the queue when
/// two backends share one device — the queue object itself requires
/// external synchronization. This covers BOTH Goldenweek's direct
/// submissions AND the substrate-mediated ones (zunesha's device-local
/// staging in `create_buffer`, its readback transfer in `read_pixels`).
/// This is a LEAF lock: taken while holding the render lock (order:
/// render → queue, never reversed), never holding anything the queue-op
/// paths would need. Cross-backend frames serialize on it — correct
/// before concurrent (v0.1's synchronous model).
///
/// RESIDUAL (documented): a consumer calling ZUNESHA directly on the
/// shared device concurrent with Goldenweek operations is NOT
/// synchronized by this lock — that requires one shared protocol owned
/// by the substrate (a Zunesha ADR candidate; the queue-serialization
/// seam belongs there, not in each consumer).
static QUEUE_LOCK: Mutex<()> = Mutex::new(());

/// Acquire the device-queue lock. See [`QUEUE_LOCK`].
fn queue_guard() -> std::sync::MutexGuard<'static, ()> {
    QUEUE_LOCK.lock().expect("device queue lock poisoned")
}

use ash::vk::Handle;
use ash::{Entry, ext, khr, vk};

use crate::frame::{Frame, FrameInner};
use crate::reflect::{validate_vertex_bindings, vertex_stage_input_locations};
use crate::{
    CullMode, FilterMode, GpuBuffer, GraphicsError, IndexRange, IndexType, PipelineConfig,
    RenderPipeline, Result, SurfaceHandle, Texture, TextureDesc, Topology, VertexFormat,
    VertexInputRate,
};
use zunesha::Device;

// ── Shader compilation (WGSL → SPIR-V via naga) ───────────────────

/// Human stage name for error reporting.
fn stage_name(stage: naga::ShaderStage) -> &'static str {
    match stage {
        naga::ShaderStage::Vertex => "vertex",
        naga::ShaderStage::Fragment => "fragment",
        _ => "compute",
    }
}

/// Compile one WGSL shader stage to SPIR-V words.
///
/// Parses, validates, and lowers via naga. The entry point is selected in the
/// backend pass ([`naga::back::spv::PipelineOptions`]), so a missing entry
/// name is reported here rather than by the driver.
fn compile_stage(entry: &str, source: &str, stage: naga::ShaderStage) -> Result<Vec<u32>> {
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
    let options = naga::back::spv::Options::default();
    let pipeline_options = naga::back::spv::PipelineOptions {
        shader_stage: stage,
        entry_point: entry.to_string(),
    };
    naga::back::spv::write_vec(&module, &info, &options, Some(&pipeline_options)).map_err(|e| {
        GraphicsError::CompileFailed {
            stage: stage_name(stage),
            entry: entry.into(),
            message: format!("SPIR-V lowering: {e:?}"),
        }
    })
}

// ── Pipeline-config translation ───────────────────────────────────

/// Map [`Topology`] to Vulkan primitive topology.
fn to_vk_topology(t: Topology) -> vk::PrimitiveTopology {
    match t {
        Topology::TriangleList => vk::PrimitiveTopology::TRIANGLE_LIST,
        Topology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        Topology::LineList => vk::PrimitiveTopology::LINE_LIST,
        Topology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        Topology::PointList => vk::PrimitiveTopology::POINT_LIST,
    }
}

/// Map [`CullMode`] to Vulkan cull-mode flags.
fn to_vk_cull(c: CullMode) -> vk::CullModeFlags {
    match c {
        CullMode::None => vk::CullModeFlags::NONE,
        CullMode::Front => vk::CullModeFlags::FRONT,
        CullMode::Back => vk::CullModeFlags::BACK,
    }
}

/// Map [`VertexFormat`] to Vulkan formats.
fn to_vk_format(f: VertexFormat) -> vk::Format {
    match f {
        VertexFormat::Float32x2 => vk::Format::R32G32_SFLOAT,
        VertexFormat::Float32x3 => vk::Format::R32G32B32_SFLOAT,
        VertexFormat::Float32x4 => vk::Format::R32G32B32A32_SFLOAT,
    }
}

/// Map [`VertexInputRate`] to Vulkan input rates (M3).
fn to_vk_input_rate(rate: VertexInputRate) -> vk::VertexInputRate {
    match rate {
        VertexInputRate::Vertex => vk::VertexInputRate::VERTEX,
        VertexInputRate::Instance => vk::VertexInputRate::INSTANCE,
    }
}

/// Map [`IndexType`] to Vulkan index types (M3′). Both are core Vulkan 1.0 —
/// no feature, no extension, no per-device query.
fn to_vk_index_type(ty: IndexType) -> vk::IndexType {
    match ty {
        IndexType::U16 => vk::IndexType::UINT16,
        IndexType::U32 => vk::IndexType::UINT32,
    }
}

// ── Indexed-draw validation (M3′) ────────────────────────────────

/// Validate an indexed draw's [`IndexRange`] against its index buffer.
///
/// Runs BEFORE any Vulkan command is recorded — the imported-buffer precedent:
/// a spec-invalid range must be a Goldenweek error, never a validation-layer
/// finding or a GPU read past the buffer end. Three rules:
///
/// 1. `offset` is a multiple of the index type's size (the 2-/4-byte index
///    alignment rule — `vkCmdBindIndexBuffer`'s offset must satisfy it),
/// 2. `offset + count * size` fits inside the buffer,
/// 3. `count` is non-zero (a zero-index draw would record no work).
///
/// Rule 2 applies only when the byte size is KNOWN. `GpuBuffer::len` is the
/// upload size for a buffer Goldenweek created, but zunesha exposes no size
/// accessor, so an IMPORTED buffer arrives with `len == 0` (unknown). Such a
/// buffer is checked for alignment and count only — the imported-buffer
/// precedent (validation by the substrate's provenance checks, not by bytes)
/// rather than refusing a legal import whose size Goldenweek cannot read.
fn validate_index_range(indices: &GpuBuffer, index: IndexRange) -> Result<()> {
    let elem_size = u64::from(index.ty.byte_size());
    let offset = u64::from(index.offset);
    if offset % elem_size != 0 {
        return Err(GraphicsError::InvalidDraw {
            message: format!(
                "index buffer offset {offset} is not {elem_size}-byte aligned for {:?} indices",
                index.ty
            ),
        });
    }
    if index.count == 0 {
        return Err(GraphicsError::InvalidDraw {
            message: "index count must be non-zero (a zero-index draw records no work)".into(),
        });
    }
    if indices.len != 0 {
        let end = offset + u64::from(index.count) * elem_size;
        if end > indices.len as u64 {
            return Err(GraphicsError::InvalidDraw {
                message: format!(
                    "index range [{offset}, {end}) runs past the end of the {}-byte index \n                    buffer ({:?} indices, count {})",
                    indices.len, index.ty, index.count
                ),
            });
        }
    }
    Ok(())
}

/// Map [`CompareOp`](crate::CompareOp) to Vulkan compare ops.
fn to_vk_compare(op: crate::CompareOp) -> vk::CompareOp {
    match op {
        crate::CompareOp::Never => vk::CompareOp::NEVER,
        crate::CompareOp::Less => vk::CompareOp::LESS,
        crate::CompareOp::Equal => vk::CompareOp::EQUAL,
        crate::CompareOp::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
        crate::CompareOp::Greater => vk::CompareOp::GREATER,
        crate::CompareOp::NotEqual => vk::CompareOp::NOT_EQUAL,
        crate::CompareOp::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
        crate::CompareOp::Always => vk::CompareOp::ALWAYS,
    }
}

/// Map [`BlendFactor`](crate::BlendFactor) to Vulkan blend factors.
fn to_vk_blend_factor(f: crate::BlendFactor) -> vk::BlendFactor {
    match f {
        crate::BlendFactor::Zero => vk::BlendFactor::ZERO,
        crate::BlendFactor::One => vk::BlendFactor::ONE,
        crate::BlendFactor::SrcAlpha => vk::BlendFactor::SRC_ALPHA,
        crate::BlendFactor::OneMinusSrcAlpha => vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        crate::BlendFactor::SrcColor => vk::BlendFactor::SRC_COLOR,
        crate::BlendFactor::OneMinusSrcColor => vk::BlendFactor::ONE_MINUS_SRC_COLOR,
        crate::BlendFactor::DstColor => vk::BlendFactor::DST_COLOR,
        crate::BlendFactor::OneMinusDstColor => vk::BlendFactor::ONE_MINUS_DST_COLOR,
    }
}

/// Pick the first depth format the device supports as an optimal-tiling
/// depth-stencil attachment. Preference order: D32 → D24S8 → D16.
fn pick_depth_format(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Option<vk::Format> {
    for format in [
        vk::Format::D32_SFLOAT,
        vk::Format::D24_UNORM_S8_UINT,
        vk::Format::D16_UNORM,
    ] {
        let props = unsafe { instance.get_physical_device_format_properties(physical, format) };
        if props
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            return Some(format);
        }
    }
    None
}

// ── Headless surface (tests / headless rendering) ──────────────────

/// RAII headless presentation surface.
///
/// Creates a `VK_EXT_headless_surface` against the given instance and destroys
/// it on drop. Intended for tests and headless rendering (CI, servers). The
/// instance must have been created with `VK_EXT_headless_surface` enabled —
/// which Zunesha does automatically under
/// [`InitRequest::prefer_graphics`](zunesha::InitRequest::prefer_graphics).
///
/// # Safety contract (enforced by drop order)
///
/// The instance must outlive this surface. In tests, declare the owning
/// `VulkanDevice` *after* the `HeadlessSurface` so the instance is dropped
/// last.
pub struct HeadlessSurface {
    surface: vk::SurfaceKHR,
    /// Loaded `VK_KHR_surface` instance functions, used to destroy the surface.
    surface_fn: khr::surface::Instance,
}

impl HeadlessSurface {
    /// Create a headless surface against `instance`, loading the extension
    /// functions via `entry`.
    ///
    /// # Safety
    ///
    /// Vulkan FFI. `instance` must have enabled `VK_EXT_headless_surface`, and
    /// must outlive the returned surface.
    pub unsafe fn new(entry: &Entry, instance: &ash::Instance) -> Result<Self> {
        let headless_fn = ext::headless_surface::Instance::new(entry, instance);
        let create_info = vk::HeadlessSurfaceCreateInfoEXT::default();
        let surface = unsafe { headless_fn.create_headless_surface(&create_info, None) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkCreateHeadlessSurfaceEXT: {e}")))?;
        let surface_fn = khr::surface::Instance::new(entry, instance);
        Ok(Self {
            surface,
            surface_fn,
        })
    }

    /// The raw `VkSurfaceKHR` handle.
    #[must_use]
    pub fn handle(&self) -> vk::SurfaceKHR {
        self.surface
    }
}

impl Drop for HeadlessSurface {
    fn drop(&mut self) {
        // Safety: the surface owns its resource; the instance is kept alive by
        // the caller's VulkanDevice (the documented drop-order invariant).
        unsafe {
            self.surface_fn.destroy_surface(self.surface, None);
        }
    }
}

// ── Swapchain configuration ───────────────────────────────────────

/// Choose a surface format: prefer `B8G8R8A8_UNORM` (or SRGB variant), else
/// the first offered format.
fn choose_surface_format(formats: &[vk::SurfaceFormatKHR]) -> vk::SurfaceFormatKHR {
    formats
        .iter()
        .find(|f| f.format == vk::Format::B8G8R8A8_UNORM || f.format == vk::Format::B8G8R8A8_SRGB)
        .copied()
        .unwrap_or(formats[0])
}

/// Choose the swap extent: the surface's current extent when it is defined,
/// otherwise a fixed headless default.
/// Image usage for swapchain images: `COLOR_ATTACHMENT | TRANSFER_SRC`
/// when the surface supports it — `read_pixels` transitions the image to
/// `TRANSFER_SRC_OPTIMAL` and copies it, which requires the usage bit
/// (VUID-VkImageMemoryBarrier-oldLayout-01212 /
/// VUID-vkCmdCopyImageToBuffer-srcImage-00186). Surfaces without
/// `TRANSFER_SRC` support get the bare flag set so construction still
/// succeeds; `read_pixels` tracks the capability and REFUSES with an error
/// there rather than issuing invalid transfers (review round 2, P1).
fn swapchain_usage_flags(caps: &vk::SurfaceCapabilitiesKHR) -> vk::ImageUsageFlags {
    if caps
        .supported_usage_flags
        .contains(vk::ImageUsageFlags::TRANSFER_SRC)
    {
        vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC
    } else {
        vk::ImageUsageFlags::COLOR_ATTACHMENT
    }
}

/// Resolve the swapchain extent for a (re)creation: a defined current
/// extent (real windows) always wins; otherwise an explicit request is
/// clamped to the surface's limits, falling back to the 256 test default.
fn resolve_extent(caps: &vk::SurfaceCapabilitiesKHR, requested: Option<(u32, u32)>) -> (u32, u32) {
    if caps.current_extent.width != u32::MAX {
        return (caps.current_extent.width, caps.current_extent.height);
    }
    let (dw, dh) = requested.unwrap_or((256, 256));
    let width = dw.clamp(
        caps.min_image_extent.width,
        caps.max_image_extent.width.max(1),
    );
    let height = dh.clamp(
        caps.min_image_extent.height,
        caps.max_image_extent.height.max(1),
    );
    (width, height)
}

fn choose_extent(caps: &vk::SurfaceCapabilitiesKHR) -> vk::Extent2D {
    // Undefined extent (headless surfaces typically report this): pick a
    // sane test default clamped to the surface's limits.
    let (width, height) = resolve_extent(caps, None);
    vk::Extent2D { width, height }
}

#[cfg(test)]
mod extent_tests {
    use super::*;

    fn caps(current: u32, min: u32, max: u32) -> vk::SurfaceCapabilitiesKHR {
        vk::SurfaceCapabilitiesKHR::default()
            .current_extent(vk::Extent2D {
                width: current,
                height: current,
            })
            .min_image_extent(vk::Extent2D {
                width: min,
                height: min,
            })
            .max_image_extent(vk::Extent2D {
                width: max,
                height: max,
            })
    }

    /// A defined current extent wins over any request (real windows).
    #[test]
    fn defined_current_extent_wins() {
        let got = choose_extent(&caps(800, 64, 2048));
        assert_eq!((got.width, got.height), (800, 800));
    }

    /// Undefined extent + no request → the 256 default.
    #[test]
    fn undefined_extent_defaults_to_256() {
        let got = choose_extent(&caps(u32::MAX, 4, 4096));
        assert_eq!((got.width, got.height), (256, 256));
    }

    /// Requests clamp to the surface's limits.
    #[test]
    fn requested_extent_clamps_to_caps() {
        let caps = caps(u32::MAX, 64, 1024);
        assert_eq!(resolve_extent(&caps, Some((8, 8))), (64, 64));
        assert_eq!(resolve_extent(&caps, Some((2048, 2048))), (1024, 1024));
        assert_eq!(resolve_extent(&caps, Some((300, 200))), (300, 200));
    }
}

/// Per-frame command-recording state (interior mutability: every trait
/// operation takes `&self`, but the frame loop is synchronous by design — the
/// mutex is uncontended).
struct RenderState {
    /// The frame command buffer (reset + rerecorded each acquire).
    cmd: vk::CommandBuffer,
    /// Signalled when the frame's command buffer finishes.
    fence: vk::Fence,
    /// Where the current frame's recording stands.
    phase: RenderPhase,
    /// Set when a frame-recovery submission failed AFTER the fence was
    /// reset: the unsignaled fence will never be signalled (nothing was
    /// submitted), so every later fence wait would deadlock. Every entry
    /// point checks this and fails fast instead (review round 5, P1).
    broken: bool,
}

/// How much work `present` still owes before queueing the presentation.
#[derive(Debug, Clone, Copy)]
enum NeedsSubmit {
    /// Recording active — end, submit, then present.
    Record,
    /// Recording already ended — submit without ending (interrupted flush).
    Ended,
    /// Submission complete (flush or recovery) — present only.
    No,
}

/// The frame-loop state machine (exhaustive — every transition is explicit).
#[derive(Debug, Clone, Copy)]
enum RenderPhase {
    /// Image `u32` acquired (owned, semaphore unconsumed) but recording
    /// preparation has not completed — only reachable when preparation
    /// failed part-way; recovery presents the image back (round 7, P1).
    Acquired(u32),
    /// Image `u32` acquired; render pass open, commands recording.
    Open(u32),
    /// Recording for image `u32` ENDED; submission pending (a flush was
    /// interrupted between `end_command_buffer` and the submit — retrying
    /// resumes at the submit, it must not end twice) (round 7, P1).
    Flushing(u32),
    /// Recording submitted and fence-waited (a `read_pixels` flush, or a
    /// recovery whose submit completed); contents stable, present pending.
    /// Also the state after a recovery present-BACK failed to enqueue —
    /// retrying presents again without re-consuming anything (round 7, P1).
    Flushed(u32),
    /// No frame in flight.
    Idle,
}

/// Internal state for a compiled Vulkan pipeline, stored behind the opaque
/// [`RenderPipeline`] handle. Self-contained (clones the device) so it can
/// destroy itself on drop.
pub(crate) struct VulkanPipelineInner {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    vs_module: vk::ShaderModule,
    fs_module: vk::ShaderModule,
    device: ash::Device,
    /// Vertex-input binding index (list position) of the pipeline's
    /// Vertex-rate binding, when its config declares one (M3). `None` for
    /// the pre-M3 no-vertex-input case, where record-time binds default to
    /// index 0.
    vertex_binding: Option<u32>,
    /// Vertex-input binding index of the pipeline's Instance-rate binding.
    /// `Some` marks an instanced pipeline: the single-stream draw paths
    /// reject it, and the instanced paths require it (M3 draw arity).
    instance_binding: Option<u32>,
    /// Retention (round 9, P1): a pipeline bound into a recording whose
    /// completion is unconfirmed must not be destroyed — same discipline
    /// as vertex buffers.
    retention: Option<Arc<Mutex<BufferRetention>>>,
    /// The backend's liveness tombstone.
    alive: Option<Arc<AtomicBool>>,
}

/// Destroy a pipeline inner's Vulkan objects (device alive, no pending
/// submission references it).
unsafe fn destroy_pipeline_inner(inner: VulkanPipelineInner) {
    unsafe {
        inner.device.destroy_pipeline(inner.pipeline, None);
        inner.device.destroy_pipeline_layout(inner.layout, None);
        inner.device.destroy_shader_module(inner.vs_module, None);
        inner.device.destroy_shader_module(inner.fs_module, None);
    }
}

/// Drop function stored in [`RenderPipeline`] — retention-aware (round 9,
/// P1): bound-into-pending → graveyard (drained at Idle, completion
/// confirmed); poisoned → leak; else destroy now.
pub(super) fn drop_vulkan_pipeline(raw: *mut c_void) {
    if !raw.is_null() {
        // Safety: `raw` was produced by `Box::into_raw` in
        // `compile_render_pipeline`.
        let inner = unsafe { Box::from_raw(raw as *mut VulkanPipelineInner) };
        // QUEUE→RETENTION + check-and-destroy inside both guards — same
        // teardown-atomicity contract as buffers (round 10, P1).
        let (Some(retention), Some(alive)) = (inner.retention.clone(), inner.alive.clone()) else {
            // Safety: no retention metadata — destroy directly.
            unsafe { destroy_pipeline_inner(*inner) };
            return;
        };
        let _queue = queue_guard();
        let mut guard = retention.lock().expect("buffer retention lock");
        if !alive.load(AtomicOrdering::Acquire) {
            eprintln!(
                "goldenweek: a RenderPipeline outlived its backend; leaking its GPU resources (documented contract violation)"
            );
            std::mem::forget(inner);
            return;
        }
        let key = raw as usize;
        if guard.poisoned {
            guard.leaked_pipelines.push(*inner);
            return;
        }
        if guard.bound_pipelines.contains(&key) {
            guard.graveyard_pipelines.push(*inner);
            return;
        }
        // Safety: no pending submission references it; device alive.
        unsafe { destroy_pipeline_inner(*inner) };
    }
}

/// What is boxed inside a [`GpuBuffer`]'s `raw` (vulkan backend): the
/// zunesha buffer plus the retention state that keeps it alive while a
/// submission whose completion is unconfirmed still references it
/// (review round 9, P1).
pub(crate) struct GpuBufferInner {
    pub buffer: zunesha::Buffer,
    /// The backend's liveness tombstone (shared with textures).
    pub alive: Arc<AtomicBool>,
    /// The backend's buffer-retention registry.
    pub retention: Arc<Mutex<BufferRetention>>,
}

/// Backend-side retention for vertex buffers (mirrors the texture
/// bindings registry): buffers bound into the pending recording, and
/// deferred destructions. Buffers whose frame completion could not be
/// confirmed (poisoned backend) move to `leaked` and are never destroyed
/// — the Zunesha 0.1.2 unconfirmed_submission discipline.
#[derive(Default)]
pub(crate) struct BufferRetention {
    /// Boxed-`GpuBufferInner` pointers bound into the CURRENT recording.
    pub bound: std::collections::HashSet<usize>,
    /// Inners whose public handle dropped while bound — destroyed at the
    /// frame's Idle drain (completion confirmed by the fence wait).
    pub graveyard: Vec<GpuBufferInner>,
    /// Inners with unconfirmable completion (poison) — LEAKED, never
    /// destroyed.
    pub leaked: Vec<GpuBufferInner>,
    /// Set when the backend is poisoned with GPU work outstanding: every
    /// later buffer drop leaks too — its submission's completion can
    /// never be confirmed (round 9, P1).
    pub poisoned: bool,
    /// Pipelines bound into the CURRENT recording (round 9, P1 — the
    /// same class as buffers: 00765 destroy-while-pending).
    pub bound_pipelines: std::collections::HashSet<usize>,
    /// Retired pipelines — destroyed at the Idle drain.
    pub graveyard_pipelines: Vec<VulkanPipelineInner>,
    /// Leaked pipelines (poison) — never destroyed.
    pub leaked_pipelines: Vec<VulkanPipelineInner>,
}

/// Drop function stored in [`GpuBuffer`] — retention-aware (round 9, P1).
///
/// RECURSION RULE: destruction takes the QUEUE_LOCK — never run this
/// while that lock is held on this thread.
pub(super) fn drop_zunesha_buffer_box(raw: *mut c_void) {
    if !raw.is_null() {
        // Safety: `raw` was produced by `Box::into_raw` in `create_buffer`.
        let inner = unsafe { Box::from_raw(raw as *mut GpuBufferInner) };
        // QUEUE→RETENTION order (round 10, P1: poison sites take retention
        // while QUEUE_LOCK is already held — retention-then-queue here
        // would invert). Liveness check AND destroy inside BOTH guards:
        // teardown tombstones under retention, so this critical section is
        // atomic with backend teardown — the destroy runs while the device
        // is provably valid, or the tombstone is observed and we leak.
        let _queue = queue_guard();
        let retention = Arc::clone(&inner.retention);
        let mut guard = retention.lock().expect("buffer retention lock");
        if !inner.alive.load(AtomicOrdering::Acquire) {
            eprintln!(
                "goldenweek: a GpuBuffer outlived its backend; leaking its GPU resources (documented contract violation)"
            );
            std::mem::forget(inner);
            return;
        }
        let key = raw as usize;
        if guard.poisoned {
            guard.leaked.push(*inner);
            return;
        }
        if guard.bound.contains(&key) {
            guard.graveyard.push(*inner);
            return;
        }
        drop(inner); // zunesha teardown (device quiesce) — queue held ✓
    }
}

/// A bare (unboxed) zunesha staging buffer whose teardown joins the
/// QUEUE_LOCK protocol — used by `read_pixels`' local staging. Same
/// recursion rule as [`drop_zunesha_buffer_box`].
struct QueueLockedStaging(std::mem::ManuallyDrop<zunesha::Buffer>);

impl Drop for QueueLockedStaging {
    fn drop(&mut self) {
        let _queue = queue_guard();
        // Safety: ManuallyDrop field — dropped exactly once, here, under
        // the guard (a bare field would double-drop after this impl: the
        // compiler still drops fields after a custom Drop runs).
        unsafe { std::mem::ManuallyDrop::drop(&mut self.0) };
    }
}

/// Owning handle for an M1 texture's GPU resources. `raw` is what
/// [`Texture::raw`](crate::Texture) carries (boxed); the drop function
/// destroys in dependency-safe order: view, sampler, image, memory, then the
/// descriptor pool (which frees its sets).
pub(crate) struct VulkanTextureInner {
    pub view: vk::ImageView,
    pub sampler: vk::Sampler,
    pub image: vk::Image,
    pub memory: vk::DeviceMemory,
    pub pool: vk::DescriptorPool,
    pub set: vk::DescriptorSet,
    pub width: u32,
    pub height: u32,
    /// Cloned device handle so a boxed inner can destroy its own Vulkan
    /// objects on drop — the same pattern [`VulkanPipelineInner`] uses
    /// (an `ash::Device` is an Arc'd handle; cloning is the established
    /// idiom in this file).
    pub device: ash::Device,
    /// Tombstone set by the backend's `Drop` before it destroys the
    /// device — a texture dropped after its backend must NOT issue
    /// destroys on a dead device (review round 1, P1); it leaks with a
    /// stderr note instead, mirroring the Zunesha 0.1.2 discipline.
    pub alive: Arc<AtomicBool>,
    /// Backend-side registry of textures bound into the frame still being
    /// recorded: a texture dropped while its recording is pending is
    /// retired into the graveyard at that frame's completion instead of
    /// destroyed out from under it (review round 1, P1).
    pub bindings: Arc<Mutex<TextureBindings>>,
}

/// Textures with outstanding recordings, and deferred destructions.
///
/// `bound` collects the raw inner pointers bound by `draw_textured` into
/// the CURRENT recording; the graveyard holds inners whose public handle
/// dropped while still bound. Both are cleared/drained when a frame
/// completes (phase commits to Idle) — that is the first moment no
/// pending recording can reference a texture.
#[derive(Default)]
pub(crate) struct TextureBindings {
    pub bound: std::collections::HashSet<usize>,
    pub graveyard: Vec<VulkanTextureInner>,
}

/// Drop function stored in [`Texture`](crate::Texture) — drops the boxed inner
/// and its Vulkan objects.
pub(crate) fn vulkan_texture_drop(raw: *mut c_void) {
    if !raw.is_null() {
        // Safety: `raw` was produced by `Box::into_raw::<VulkanTextureInner>`
        // in `create_texture`.
        //
        // Two lifetime hazards are handled before any destroy
        // (review round 1, P1s):
        // 1. The backend may already be destroyed — the `alive` tombstone
        //    is checked first and the texture LEAKS with a stderr note
        //    rather than issuing destroys on a dead device.
        // 2. The texture may still be bound into a pending recording —
        //    its inner is moved into the backend's graveyard and
        //    destroyed when the frame completes.
        // The ENTIRE decision + destroy sequence runs under the bindings
        // lock, and the backend's `Drop` sets the `alive` tombstone under
        // the SAME lock before tearing the device down — so a drop racing
        // backend teardown either completes its destroys while the device
        // is still alive (this path won the lock first) or observes
        // `alive == false` and leaks. The check alone was racy (review
        // round 2, P1).
        unsafe {
            let inner = Box::from_raw(raw as *mut VulkanTextureInner);
            let key = raw as usize;
            let bindings_arc = Arc::clone(&inner.bindings);
            let mut bindings = bindings_arc.lock().expect("texture bindings lock");
            if !inner.alive.load(std::sync::atomic::Ordering::Acquire) {
                drop(bindings);
                eprintln!(
                    "goldenweek: a Texture outlived its backend; leaking its GPU resources (documented contract violation — see the Texture docs)"
                );
                std::mem::forget(inner);
                return;
            }
            if bindings.bound.contains(&key) {
                bindings.graveyard.push(*inner);
                return;
            }
            // Destroy WHILE STILL HOLDING the guard (review round 3, P1):
            // releasing first re-opened the teardown race — backend Drop
            // could invalidate the device between the release and these
            // destroys. `destroy_texture_inner` takes no locks, so holding
            // the guard across it cannot deadlock.
            destroy_texture_inner(inner);
        }
    }
}

/// Destroy a texture's resources — caller has verified the backend is
/// alive and no recording references it.
///
/// Safety: `inner`'s device is alive and `inner.set`'s pool is `inner.pool`.
unsafe fn destroy_texture_inner(inner: Box<VulkanTextureInner>) {
    debug_assert!(
        inner.width > 0 && inner.height > 0,
        "a created texture always has a non-zero extent",
    );
    // leak-safe: no DeviceWaitIdle here — the caller has verified no
    // pending recording references this texture (bound-set check at
    // drop, drain at frame completion).
    unsafe {
        inner.device.destroy_image_view(inner.view, None);
        inner.device.destroy_sampler(inner.sampler, None);
        inner.device.destroy_image(inner.image, None);
        inner.device.free_memory(inner.memory, None);
        inner.device.destroy_descriptor_pool(inner.pool, None);
    }
}

/// Find a memory type index satisfying `required` among the `bits` mask.
fn find_memory_type(
    props: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    required: vk::MemoryPropertyFlags,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        bits & (1 << i) != 0
            && props.memory_types[i as usize]
                .property_flags
                .contains(required)
    })
}

/// RAII cleanup for `create_texture`'s partial construction.
///
/// Every handle is set the moment it is created — before the next fallible
/// call — so a failure at any later `?` destroys exactly what exists so far
/// (in dependency-safe order) on the caller's device. On success the fields
/// are `take()`n into the returned [`VulkanTextureInner`] and `Drop` becomes a
/// no-op for them.
struct TextureScratch {
    device: ash::Device,
    staging: Option<vk::Buffer>,
    staging_memory: Option<vk::DeviceMemory>,
    image: Option<vk::Image>,
    image_memory: Option<vk::DeviceMemory>,
    view: Option<vk::ImageView>,
    sampler: Option<vk::Sampler>,
    command_pool: Option<vk::CommandPool>,
    descriptor_pool: Option<vk::DescriptorPool>,
    /// Set when a SUBMITTED upload's fence wait failed: the submission is
    /// still pending on the queue, so destroying anything it touches is
    /// use-after-free. The guard then LEAKS deliberately (with a stderr
    /// note) instead of destroying in-flight resources — the Zunesha
    /// 0.1.2 `unconfirmed_submission` discipline (review round 1, P1).
    leak: bool,
}

impl Drop for TextureScratch {
    fn drop(&mut self) {
        // Leaked mode (upload wait failure with the submission pending):
        // destroy NOTHING — the fence, command buffers, staging, and image
        // are all in flight; the guard's whole purpose is to keep them
        // alive by dropping the handles without destroying them (the
        // stderr note at the failure site explains the leak).
        if self.leak {
            return;
        }
        // Safety: every handle was created on `self.device` in
        // `create_texture` and, while still `Some`, is owned exclusively by
        // this guard — nothing else references it.
        unsafe {
            if let Some(pool) = self.descriptor_pool {
                self.device.destroy_descriptor_pool(pool, None);
            }
            if let Some(pool) = self.command_pool {
                self.device.destroy_command_pool(pool, None);
            }
            if let Some(sampler) = self.sampler {
                self.device.destroy_sampler(sampler, None);
            }
            if let Some(view) = self.view {
                self.device.destroy_image_view(view, None);
            }
            if let Some(memory) = self.image_memory {
                self.device.free_memory(memory, None);
            }
            if let Some(image) = self.image {
                self.device.destroy_image(image, None);
            }
            if let Some(memory) = self.staging_memory {
                self.device.free_memory(memory, None);
            }
            if let Some(buffer) = self.staging {
                self.device.destroy_buffer(buffer, None);
            }
        }
    }
}

// ── Constructor cleanup guard ──────────────────────────────────────

/// RAII cleanup for `VulkanBackend::new`'s partial construction.
///
/// Every object is registered with the guard the moment it is created —
/// BEFORE the next fallible call — so if `new` fails at any later `?`,
/// `Drop` destroys exactly what exists so far (in reverse creation order)
/// and nothing leaks on the caller's device (review rounds 1–2). On
/// success `disarm` empties the guard so its drop is a no-op and `Self`
/// takes ownership.
struct InitScratch<'a> {
    device: &'a ash::Device,
    swapchain_fn: &'a khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    image_views: Vec<vk::ImageView>,
    /// Registered immediately after `vkCreateImage` (depth).
    depth_image: Option<vk::Image>,
    /// Registered immediately after `vkAllocateMemory` (depth).
    depth_memory: Option<vk::DeviceMemory>,
    /// Registered immediately after `vkCreateImageView` (depth).
    depth_view: Option<vk::ImageView>,
    render_pass: Option<vk::RenderPass>,
    framebuffers: Vec<vk::Framebuffer>,
    command_pool: Option<vk::CommandPool>,
    fence: Option<vk::Fence>,
    image_available: Option<vk::Semaphore>,
    /// One present semaphore per swapchain image — see
    /// [`VulkanBackend::render_finished`]. Registered as each is created and
    /// destroyed (all of them) if construction fails part-way.
    render_finished: Vec<vk::Semaphore>,
    texture_set_layout: Option<vk::DescriptorSetLayout>,
}

impl InitScratch<'_> {
    /// Empty the guard — construction succeeded and `Self` owns everything.
    fn disarm(&mut self) {
        self.swapchain = vk::SwapchainKHR::null();
        self.image_views.clear();
        self.depth_image = None;
        self.depth_memory = None;
        self.depth_view = None;
        self.render_pass = None;
        self.framebuffers.clear();
        self.command_pool = None;
        self.fence = None;
        self.image_available = None;
        self.render_finished.clear();
        self.texture_set_layout = None;
    }
}

impl Drop for InitScratch<'_> {
    fn drop(&mut self) {
        // Safety: every handle here was created in `new` and, because the
        // guard is still armed, was never handed to `Self` — it is owned
        // exclusively and no submission has ever referenced it. Depth
        // fields are independent Options so any partial trio is cleaned.
        unsafe {
            for &fb in &self.framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            if let Some(rp) = self.render_pass {
                self.device.destroy_render_pass(rp, None);
            }
            if let Some(view) = self.depth_view {
                self.device.destroy_image_view(view, None);
            }
            if let Some(image) = self.depth_image {
                self.device.destroy_image(image, None);
            }
            if let Some(memory) = self.depth_memory {
                self.device.free_memory(memory, None);
            }
            for &view in &self.image_views {
                self.device.destroy_image_view(view, None);
            }
            if let Some(fence) = self.fence {
                self.device.destroy_fence(fence, None);
            }
            if let Some(sem) = self.image_available {
                self.device.destroy_semaphore(sem, None);
            }
            for &sem in &self.render_finished {
                self.device.destroy_semaphore(sem, None);
            }
            if let Some(pool) = self.command_pool {
                self.device.destroy_command_pool(pool, None);
            }
            if let Some(layout) = self.texture_set_layout {
                self.device.destroy_descriptor_set_layout(layout, None);
            }
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_fn.destroy_swapchain(self.swapchain, None);
            }
        }
    }
}

// ── Render backend ────────────────────────────────────────────────

/// Vulkan render backend — a borrowed view over a
/// [`zunesha::vulkan::VulkanDevice`] plus a caller-owned presentation surface.
///
/// The backend borrows the Zunesha device (`'a` lifetime, borrow-checked: the
/// device outlives the backend) and holds cloned Vulkan handles, the graphics
/// queue, a swapchain with its render pass / framebuffers, and the per-frame
/// command-recording state. The caller must keep the surface alive for the
/// backend's lifetime. On drop the backend destroys only what it created
/// (swapchain, views, render pass, framebuffers, pool, semaphores, fence); the
/// device and surface are torn down by their owners.
///
/// Buffers created via [`VulkanBackend::create_buffer`] are `zunesha::Buffer`s
/// — a buffer Borsalino filled by compute can be bound as a vertex buffer with
/// zero copies (ADR 0001). Pipelines own themselves; both handles must be
/// dropped before the backend (enforced for the device by the borrow, and for
/// pipelines by the documented invariant).
pub struct VulkanBackend<'a> {
    zunesha_device: &'a zunesha::vulkan::VulkanDevice,
    device: ash::Device,
    #[allow(dead_code)]
    physical_device: vk::PhysicalDevice,
    /// `VK_KHR_swapchain` device functions.
    swapchain_fn: khr::swapchain::Device,
    surface: vk::SurfaceKHR,
    /// Descriptor set layout for the M1 texture set (set 0): the sampled
    /// image at binding 0 and its sampler at binding 1 — the split naga
    /// emits for WGSL's separate `texture_2d` and `sampler` globals. It is
    /// declared on every render pipeline layout; shaders that don't sample
    /// simply never reference the set, which is valid. A single combined
    /// binding 0 is not expressible through naga's WGSL to SPIR-V path (see
    /// the M1 report).
    texture_set_layout: vk::DescriptorSetLayout,
    /// Tombstone: false once the backend's `Drop` begins — a `Texture`
    /// dropped after that leaks (with a stderr note) instead of destroying
    /// on a dead device (review round 1, P1).
    alive: Arc<AtomicBool>,
    /// Textures bound into the current recording + deferred destructions
    /// (see [`TextureBindings`]) — drained when a frame completes (phase
    /// commits Idle).
    texture_bindings: Arc<Mutex<TextureBindings>>,
    /// Vertex-buffer retention (see [`BufferRetention`]) — bound into the
    /// pending recording, drained at Idle, leaked on poison (round 9 P1).
    buffer_retention: Arc<Mutex<BufferRetention>>,
    swapchain: vk::SwapchainKHR,
    /// Whether the current swapchain's images carry `TRANSFER_SRC` usage
    /// (required by [`Self::read_pixels`]). False on surfaces that do not
    /// support it — readback is refused there instead of issuing invalid
    /// transfers (review round 2, P1).
    readback_supported: bool,
    /// The swapchain images (indexed by acquire index).
    images: Vec<vk::Image>,
    /// Chosen swap extent.
    extent: vk::Extent2D,
    /// Chosen swapchain image format (render-pass attachment format).
    format: vk::Format,
    /// One image view per swapchain image.
    image_views: Vec<vk::ImageView>,
    /// Depth image sized to the swapchain extent (always allocated — the
    /// render pass carries the depth attachment; pipelines opt in per
    /// [`PipelineConfig::depth`](crate::PipelineConfig::depth)).
    depth_image: vk::Image,
    /// Device memory backing [`Self::depth_image`].
    depth_memory: vk::DeviceMemory,
    /// View of [`Self::depth_image`] bound into every framebuffer.
    depth_view: vk::ImageView,
    /// Chosen depth attachment format.
    depth_format: vk::Format,
    /// Render pass: single color attachment, clear→store, UNDEFINED→PRESENT.
    render_pass: vk::RenderPass,
    /// One framebuffer per swapchain image, sized to `extent`.
    framebuffers: Vec<vk::Framebuffer>,
    /// Graphics command pool (on the graphics family).
    command_pool: vk::CommandPool,
    /// Per-frame recording state (command buffer, fence, open-pass index).
    render: Mutex<RenderState>,
    /// Graphics queue handle, reconstructed from the Zunesha queue view.
    graphics_queue: vk::Queue,
    /// Graphics queue family index.
    graphics_queue_family: u32,
    /// Signalled when a swapchain image is acquired.
    image_available: vk::Semaphore,
    /// Signalled when a swapchain image's rendering is complete; that image's
    /// present waits it.
    ///
    /// **One binary semaphore per swapchain image**, indexed by image. This is
    /// the structural fix for
    /// VUID-vkQueueSubmit-pSignalSemaphores-00067 ("back-to-back presents
    /// re-signal before the presentation engine consumed the previous
    /// signal"), which a single shared semaphore could not avoid:
    /// `render_finished[i]` is only signalled again from image `i`'s next
    /// submit, and image `i` is only handed back by the WSI after its previous
    /// present was processed — so "signalled while a previous signal is still
    /// pending" is unreachable by construction, not merely unlikely.
    ///
    /// A *failed* present still strands `render_finished[i]` (a stopped binary
    /// semaphore is a binary-semaphore property, and timelines cannot help:
    /// `vkQueuePresentKHR`'s wait semaphores must be binary,
    /// VUID-vkQueuePresentKHR-pWaitSemaphores-03267). The error-arm drain in
    /// [`VulkanBackend::present`] therefore stays load-bearing, indexed the
    /// same way.
    render_finished: Vec<vk::Semaphore>,
}

impl Drop for VulkanBackend<'_> {
    fn drop(&mut self) {
        // Safety: the backend owns exclusively everything destroyed here.
        // Wait for outstanding work first (present may still be in flight).
        // Pipelines/buffers self-destruct and must already have been dropped
        // by the caller (documented invariant). The device/instance/surface
        // belong to their owners and are NOT destroyed here.
        unsafe {
            let idle_ok = {
                let _queue = queue_guard();
                self.device.device_wait_idle().is_ok()
            };
            let render = self.render.lock().expect("render state lock");
            self.device.destroy_fence(render.fence, None);
            self.device
                .free_command_buffers(self.command_pool, &[render.cmd]);
            drop(render);
            for &fb in &self.framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &view in &self.image_views {
                self.device.destroy_image_view(view, None);
            }
            // Tombstone + graveyard teardown. The tombstone is set INSIDE
            // the bindings-lock critical section (the same lock
            // `vulkan_texture_drop` holds across its check-and-destroy —
            // the ordering that closes the teardown race, review round 2
            // P1): a racing drop either completed while the device was
            // alive, or will observe `alive == false` and leak. The
            // retired destroys below run OUTSIDE the guard — deliberately
            // and safely (review round 4, P3): every inner was REMOVED
            // from the registry under the guard, and any later public
            // drop sees the tombstone and leaks rather than destroying,
            // so nothing races these destroys. The device is still very
            // much alive HERE, so retired inners are destroyed — not
            // leaked (review round 2, P2).
            let retired: Vec<VulkanTextureInner> = {
                let mut bindings = self.texture_bindings.lock().expect("texture bindings lock");
                self.alive.store(false, AtomicOrdering::Release);
                bindings.bound.clear();
                std::mem::take(&mut bindings.graveyard)
            };
            for inner in retired {
                // Safety: device alive, no recording references these
                // (retired), no concurrent drop can interleave (they queue
                // on the lock and will see the tombstone).
                destroy_texture_inner(Box::new(inner));
            }
            // Buffer retention teardown (round 9, P1): destruction requires
            // CONFIRMED completion. If device_wait_idle succeeded, the GPU
            // is quiescent and the graveyard may be destroyed; if it failed
            // (or the backend was poisoned), leak with a note — never
            // destroy unconfirmed GPU work. `leaked` is never touched
            // again on purpose.
            let (retired_buffers, leaked_buffers, retired_pipelines, leaked_pipelines) = {
                let mut retention = self.buffer_retention.lock().expect("buffer retention lock");
                // Tombstone set UNDER RETENTION as well (round 10, P1): the
                // public buffer/pipeline drops hold this lock across their
                // alive-check-and-destroy, so this critical section is
                // atomic with them — a racing drop either completed its
                // device calls while the device was valid (we were blocked
                // on this lock), or observes the tombstone and leaks.
                self.alive.store(false, AtomicOrdering::Release);
                retention.bound.clear();
                retention.bound_pipelines.clear();
                (
                    std::mem::take(&mut retention.graveyard),
                    std::mem::take(&mut retention.leaked),
                    std::mem::take(&mut retention.graveyard_pipelines),
                    std::mem::take(&mut retention.leaked_pipelines),
                )
            };
            if idle_ok {
                // Completion confirmed (device_wait_idle succeeded).
                let _queue = queue_guard();
                for inner in retired_buffers {
                    drop(inner);
                }
                // Safety: GPU quiescent.
                for inner in retired_pipelines {
                    destroy_pipeline_inner(inner);
                }
            } else {
                eprintln!(
                    "goldenweek: backend teardown could not confirm GPU quiescence; leaking {} buffer(s) and {} pipeline(s) rather than destroying unconfirmed GPU work",
                    retired_buffers.len() + leaked_buffers.len(),
                    retired_pipelines.len() + leaked_pipelines.len()
                );
                std::mem::forget(retired_buffers);
                std::mem::forget(retired_pipelines);
            }
            std::mem::forget(leaked_buffers);
            std::mem::forget(leaked_pipelines);
            self.device.destroy_render_pass(self.render_pass, None);
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_memory, None);
            self.device.destroy_semaphore(self.image_available, None);
            for &sem in &self.render_finished {
                self.device.destroy_semaphore(sem, None);
            }
            self.device
                .destroy_descriptor_set_layout(self.texture_set_layout, None);
            self.device.destroy_command_pool(self.command_pool, None);
            // Null after a failed recreate destroyed the retired swapchain
            // (round 2, P1) — never double-destroy.
            if self.swapchain != vk::SwapchainKHR::null() {
                self.swapchain_fn.destroy_swapchain(self.swapchain, None);
            }
        }
    }
}

impl<'a> VulkanBackend<'a> {
    /// Present's submit/present/wait section — every queue operation in
    /// it is covered by the CALLER's whole-body guard. Early `return`s are
    /// GraphicsError, same as present's; the `Ok` payload carries the
    /// queue_present result plus whether THIS invocation submitted (the
    /// signal-drain condition).
    /// CALLER-LOCKS CONTRACT (round 13 consolidation): `present` holds the
    /// QUEUE_LOCK across this entire section AND the post-present arms —
    /// this function takes NO guard itself (self-locking helpers are
    /// forbidden; rounds 11–12 were both born from that pattern).
    fn present_locked(
        &self,
        render: &mut RenderState,
        index: u32,
    ) -> std::result::Result<(ash::prelude::VkResult<bool>, bool), GraphicsError> {
        let flush_state = match render.phase {
            // Recording active — end it, submit, present.
            RenderPhase::Open(i) if i == index => NeedsSubmit::Record,
            // Recording already ENDED (a `read_pixels` flush was interrupted
            // between end and submit) — submit without ending (round 7, P1).
            RenderPhase::Flushing(i) if i == index => NeedsSubmit::Ended,
            // A `read_pixels` flush already submitted the rendering and
            // fence-waited it; present without semaphore waits (the image is
            // idle from the host's perspective).
            RenderPhase::Flushed(i) if i == index => NeedsSubmit::No,
            ref other => {
                return Err(GraphicsError::InvalidDraw {
                    message: format!("frame {index} is not the frame being recorded ({other:?})"),
                });
            }
        };

        // Whether THIS invocation submitted (and therefore signaled
        // render_finished[index]): only then can a failed present strand the
        // signal and only then may the drain wait on it (round 10, P1).
        let submitted = !matches!(flush_state, NeedsSubmit::No);

        let present_result = match flush_state {
            NeedsSubmit::No => {
                let swapchains = [self.swapchain];
                let indices = [index];
                let present_info = vk::PresentInfoKHR::default()
                    .swapchains(&swapchains)
                    .image_indices(&indices);
                // Safety: queue and image are idle (flush fence-waited).
                unsafe {
                    self.swapchain_fn
                        .queue_present(self.graphics_queue, &present_info)
                }
            }
            needs_submit => {
                unsafe {
                    if matches!(needs_submit, NeedsSubmit::Record) {
                        self.device.cmd_end_render_pass(render.cmd);
                        let end = self.device.end_command_buffer(render.cmd);
                        if let Err(e) = end {
                            // Same boundary as the readback flush: the
                            // recording is invalid, reset it away and commit
                            // Acquired so recovery presents the image back
                            // (round 8, P1).
                            let _ = self.device.reset_command_buffer(
                                render.cmd,
                                vk::CommandBufferResetFlags::empty(),
                            );
                            render.phase = RenderPhase::Acquired(index);
                            return Err(GraphicsError::PresentFailed {
                                message: format!("end command buffer: {e}"),
                            });
                        }
                        // Commit the ended state before the fallible fence
                        // reset (round 7, P1): an interruption here resumes
                        // without ending twice.
                        render.phase = RenderPhase::Flushing(index);
                    }

                    let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
                    // Signal THIS image's own present semaphore (indexed by the
                    // frame's image) — the structural 00067 fix: no other image's
                    // present can be waiting on it, and this image cannot come
                    // back for another submit until its present was processed.
                    let render_finished = self.present_semaphore(index)?;
                    let submit = vk::SubmitInfo::default()
                        .wait_semaphores(std::slice::from_ref(&self.image_available))
                        .wait_dst_stage_mask(&wait_stages)
                        .command_buffers(std::slice::from_ref(&render.cmd))
                        .signal_semaphores(std::slice::from_ref(render_finished));
                    // Reset the fence only now — immediately before the submit that
                    // will signal it — so it is unsignalled for the shortest possible
                    // window (unobservable in the synchronous loop).
                    self.device
                        .reset_fences(std::slice::from_ref(&render.fence))
                        .map_err(|e| GraphicsError::PresentFailed {
                            message: format!("fence reset: {e}"),
                        })?;
                    // A submission failure here strands the unsignaled fence
                    // exactly as in frame recovery — poison so entry points fail
                    // fast instead of deadlocking (review round 6, P1).
                    if let Err(e) = self.device.queue_submit(
                        self.graphics_queue,
                        std::slice::from_ref(&submit),
                        render.fence,
                    ) {
                        render.broken = true;
                        self.poison_buffer_retention();
                        return Err(GraphicsError::PresentFailed {
                            message: format!("vkQueueSubmit: {e}"),
                        });
                    }

                    let swapchains = [self.swapchain];
                    let indices = [index];
                    // Wait the same image's semaphore this submit signalled
                    // (binary — present waits are binary-only, VUID 03267).
                    let present_info = vk::PresentInfoKHR::default()
                        .wait_semaphores(std::slice::from_ref(render_finished))
                        .swapchains(&swapchains)
                        .image_indices(&indices);
                    self.swapchain_fn
                        .queue_present(self.graphics_queue, &present_info)
                }
            }
        };
        // Block until the frame's work is complete, so the next acquire can
        // safely reset and reuse the command buffer (the synchronous
        // frame-loop contract). In the Flushed path the fence is already
        // signalled (and waited) — the wait returns immediately.
        // Safety: the fence was submitted on this device (present or flush).
        unsafe {
            self.device
                .wait_for_fences(std::slice::from_ref(&render.fence), true, u64::MAX)
                .map_err(|e| {
                    render.broken = true;
                    self.poison_buffer_retention();
                    GraphicsError::PresentFailed {
                        message: format!("fence wait: {e}"),
                    }
                })?;
        }

        Ok((present_result, submitted))
    }

    /// Construct the backend over a borrowed Zunesha device and an external
    /// surface, building the swapchain, render pass, and framebuffers against
    /// the surface.
    ///
    /// The device is borrowed, not consumed — the shared device remains
    /// available to Borsalino. The surface must have been created against the
    /// same instance that owns the device (the caller's responsibility per the
    /// [`SurfaceHandle`] safety contract).
    ///
    /// Refuses on compute-only hardware (no graphics queue) and when the
    /// graphics queue family cannot present to the surface.
    pub fn new(
        device: &'a zunesha::vulkan::VulkanDevice,
        surface: SurfaceHandle,
    ) -> Result<VulkanBackend<'a>> {
        // On Vulkan targets the only [`SurfaceHandle`] variant is
        // `VulkanSurface`, so this binding is irrefutable.
        let SurfaceHandle::VulkanSurface {
            surface: raw_surface,
        } = surface;
        let surface = vk::SurfaceKHR::from_raw(raw_surface as usize as u64);

        let instance = device.raw_instance();
        let logical = device.raw_device();
        let physical_device = device.physical_device();
        let surface_fn = khr::surface::Instance::new(device.entry(), &instance);

        // Goldenweek refuses to initialise without a graphics queue
        // (compute-only hardware, e.g. GB10).
        let queues = device.queues();
        let graphics = queues.graphics.ok_or_else(|| {
            GraphicsError::InitFailed(
                "device exposes no graphics queue (compute-only hardware)".into(),
            )
        })?;
        let graphics_queue = vk::Queue::from_raw(graphics.raw as usize as u64);

        // The graphics family must support presentation to this surface.
        let supported = unsafe {
            surface_fn
                .get_physical_device_surface_support(
                    physical_device,
                    graphics.family_index,
                    surface,
                )
                .map_err(|e| GraphicsError::SurfaceUnavailable {
                    message: format!("vkGetPhysicalDeviceSurfaceSupportKHR: {e}"),
                })?
        };
        if !supported {
            return Err(GraphicsError::SurfaceUnavailable {
                message: "graphics queue family does not support presentation to this surface"
                    .into(),
            });
        }

        // Surface capabilities and format.
        let caps = unsafe {
            surface_fn
                .get_physical_device_surface_capabilities(physical_device, surface)
                .map_err(|e| GraphicsError::SurfaceUnavailable {
                    message: format!("vkGetPhysicalDeviceSurfaceCapabilitiesKHR: {e}"),
                })?
        };
        let formats = unsafe {
            surface_fn
                .get_physical_device_surface_formats(physical_device, surface)
                .map_err(|e| GraphicsError::SurfaceUnavailable {
                    message: format!("vkGetPhysicalDeviceSurfaceFormatsKHR: {e}"),
                })?
        };
        if formats.is_empty() {
            return Err(GraphicsError::SurfaceUnavailable {
                message: "surface offers no formats".into(),
            });
        }
        let format = choose_surface_format(&formats);
        let extent = choose_extent(&caps);
        if extent.width == 0 || extent.height == 0 {
            // A zero extent (e.g. a minimized window's currentExtent) is
            // invalid swapchain input (VUID-VkSwapchainCreateInfoKHR-
            // imageExtent-01689).
            return Err(GraphicsError::InitFailed(
                "surface extent is zero (minimized window?)".into(),
            ));
        }

        // FIFO is universally supported and gives a well-defined blocking
        // present, matching the synchronous frame-loop contract.
        let min_count = caps.min_image_count.max(2);
        let image_count = if caps.max_image_count > 0 {
            min_count.min(caps.max_image_count)
        } else {
            min_count
        };

        let swapchain_fn = khr::swapchain::Device::new(&instance, &logical);
        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(swapchain_usage_flags(&caps))
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(false)
            .old_swapchain(vk::SwapchainKHR::null());
        let swapchain = unsafe { swapchain_fn.create_swapchain(&create_info, None) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkCreateSwapchainKHR: {e}")))?;
        // Whether readback will be possible on these images (see
        // `swapchain_usage_flags`).
        let readback_supported = caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC);

        // Everything created from here on is owned by `scratch`, which
        // destroys whatever exists if construction fails part-way (P2
        // review finding round 1: error paths after each `?` must not leak
        // the depth trio — or anything else — on the caller's device).
        // `release` disarms the guard and hands the objects to `Self`.
        let mut scratch = InitScratch {
            device: &logical,
            swapchain_fn: &swapchain_fn,
            swapchain,
            image_views: Vec::new(),
            depth_image: None,
            depth_memory: None,
            depth_view: None,
            render_pass: None,
            framebuffers: Vec::new(),
            command_pool: None,
            fence: None,
            image_available: None,
            render_finished: Vec::new(),
            texture_set_layout: None,
        };

        // Texture set layout (M1): set 0 declares the sampled image at
        // binding 0 and its sampler at binding 1 — the shape naga's
        // WGSL→SPIR-V path produces for separate `texture_2d` + `sampler`
        // globals. Registered with the guard before the next fallible call.
        let texture_bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let dsl_ci = vk::DescriptorSetLayoutCreateInfo::default().bindings(&texture_bindings);
        let texture_set_layout = unsafe { logical.create_descriptor_set_layout(&dsl_ci, None) }
            .map_err(|e| GraphicsError::TextureCreate {
                message: format!("descriptor set layout: {e}"),
            })?;
        scratch.texture_set_layout = Some(texture_set_layout);

        // Image views + render pass + framebuffers — the swapchain's rendering
        // surface. One framebuffer per swapchain image, all sized to `extent`.
        let images = unsafe { swapchain_fn.get_swapchain_images(swapchain) }
            .map_err(|e| GraphicsError::InitFailed(format!("swapchain images: {e}")))?;
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        // Each handle is registered with the guard the moment it exists,
        // before the next fallible call — a partial collection must not drop
        // raw Vulkan handles as integers (review round 2, P2).
        let mut image_views: Vec<vk::ImageView> = Vec::new();
        for &image in &images {
            let ci = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format.format)
                .subresource_range(subresource);
            let view = unsafe { logical.create_image_view(&ci, None) }
                .map_err(|e| GraphicsError::InitFailed(format!("vkCreateImageView: {e}")))?;
            scratch.image_views.push(view);
            image_views.push(view);
        }

        let attachment = vk::AttachmentDescription::default()
            .format(format.format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::PRESENT_SRC_KHR);

        // Depth attachment: cleared to 1.0 (far plane) at pass begin, contents
        // discarded at pass end — nothing outside the pass consumes depth.
        // The image is allocated even when no pipeline uses it (v0.1
        // simplification: one render pass, every pipeline subpass-compatible);
        // at headless extents this is negligible, and a real window pays one
        // depth-sized allocation.
        let depth_format = pick_depth_format(&instance, physical_device).ok_or_else(|| {
            GraphicsError::InitFailed("no supported depth format (D32/D24S8/D16)".into())
        })?;
        let depth_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(depth_format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let depth_image = unsafe { logical.create_image(&depth_ci, None) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkCreateImage (depth): {e}")))?;
        scratch.depth_image = Some(depth_image);
        let depth_req = unsafe { logical.get_image_memory_requirements(depth_image) };
        let memory_props =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let memory_type = (0..memory_props.memory_type_count)
            .find(|&i| {
                depth_req.memory_type_bits & (1 << i) != 0
                    && memory_props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or_else(|| {
                GraphicsError::InitFailed("no device-local memory type for depth image".into())
            })?;
        let depth_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(depth_req.size)
            .memory_type_index(memory_type);
        let depth_memory = unsafe { logical.allocate_memory(&depth_alloc, None) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkAllocateMemory (depth): {e}")))?;
        scratch.depth_memory = Some(depth_memory);
        unsafe { logical.bind_image_memory(depth_image, depth_memory, 0) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkBindImageMemory (depth): {e}")))?;
        let depth_view_ci = vk::ImageViewCreateInfo::default()
            .image(depth_image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(depth_format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::DEPTH)
                    .level_count(1)
                    .layer_count(1),
            );
        let depth_view = unsafe { logical.create_image_view(&depth_view_ci, None) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkCreateImageView (depth): {e}")))?;
        scratch.depth_view = Some(depth_view);

        let depth_attachment = vk::AttachmentDescription::default()
            .format(depth_format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
            .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .final_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        let color_ref = [vk::AttachmentReference {
            attachment: 0,
            layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
        }];
        let depth_ref = vk::AttachmentReference {
            attachment: 1,
            layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        };
        let subpass = vk::SubpassDescription::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .color_attachments(&color_ref)
            .depth_stencil_attachment(&depth_ref);
        let attachments = [attachment, depth_attachment];
        let rp_ci = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(std::slice::from_ref(&subpass));
        let render_pass = unsafe { logical.create_render_pass(&rp_ci, None) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkCreateRenderPass: {e}")))?;
        scratch.render_pass = Some(render_pass);

        let mut framebuffers: Vec<vk::Framebuffer> = Vec::new();
        for &view in &image_views {
            let fb_attachments = [view, depth_view];
            let ci = vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(&fb_attachments)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            let fb = unsafe { logical.create_framebuffer(&ci, None) }
                .map_err(|e| GraphicsError::InitFailed(format!("vkCreateFramebuffer: {e}")))?;
            scratch.framebuffers.push(fb);
            framebuffers.push(fb);
        }

        // Graphics command pool + frame command buffer + fence (created
        // signalled so the first acquire's wait passes immediately).
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(graphics.family_index);
        let command_pool = unsafe { logical.create_command_pool(&pool_ci, None) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkCreateCommandPool: {e}")))?;
        scratch.command_pool = Some(command_pool);
        let cb_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { logical.allocate_command_buffers(&cb_ci) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkAllocateCommandBuffers: {e}")))?
            .first()
            .copied()
            .ok_or_else(|| GraphicsError::InitFailed("no command buffer allocated".into()))?;
        let fence_ci = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
        let fence = unsafe { logical.create_fence(&fence_ci, None) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkCreateFence: {e}")))?;
        scratch.fence = Some(fence);

        let semaphore_ci = vk::SemaphoreCreateInfo::default();
        let image_available = unsafe { logical.create_semaphore(&semaphore_ci, None) }
            .map_err(|e| GraphicsError::InitFailed(format!("vkCreateSemaphore: {e}")))?;
        scratch.image_available = Some(image_available);
        // One present semaphore per swapchain image (see the field docs):
        // image i's submit signals `render_finished[i]`, image i's present
        // waits it, so the semaphore is never re-signalled while a previous
        // signal is still pending — the 00067 state.
        let mut render_finished = Vec::with_capacity(images.len());
        for _ in &images {
            let sem = unsafe { logical.create_semaphore(&semaphore_ci, None) }
                .map_err(|e| GraphicsError::InitFailed(format!("vkCreateSemaphore: {e}")))?;
            scratch.render_finished.push(sem);
            render_finished.push(sem);
        }

        // Construction succeeded: disarm the cleanup guard (its Drop must
        // not destroy what Self now owns), then hand everything over.
        scratch.disarm();
        drop(scratch);
        Ok(Self {
            zunesha_device: device,
            device: logical,
            physical_device,
            swapchain_fn,
            surface,
            swapchain,
            readback_supported,
            images,
            extent,
            format: format.format,
            image_views,
            depth_image,
            depth_memory,
            depth_view,
            depth_format,
            render_pass,
            framebuffers,
            command_pool,
            render: Mutex::new(RenderState {
                cmd,
                fence,
                phase: RenderPhase::Idle,
                broken: false,
            }),
            graphics_queue,
            graphics_queue_family: graphics.family_index,
            image_available,
            render_finished,
            texture_set_layout,
            alive: Arc::new(AtomicBool::new(true)),
            texture_bindings: Arc::new(Mutex::new(TextureBindings::default())),
            buffer_retention: Arc::new(Mutex::new(BufferRetention::default())),
        })
    }

    /// The graphics queue family index (always present — [`VulkanBackend::new`]
    /// refuses construction without one).
    #[must_use]
    pub fn graphics_family(&self) -> u32 {
        self.graphics_queue_family
    }

    /// The borrowed presentation surface handle.
    #[must_use]
    pub fn surface(&self) -> vk::SurfaceKHR {
        self.surface
    }

    /// The swap extent chosen at construction.
    pub fn extent(&self) -> vk::Extent2D {
        self.extent
    }

    /// Number of swapchain images.
    #[must_use]
    pub fn image_count(&self) -> u32 {
        self.images.len() as u32
    }

    /// The swapchain image format — needed to decode [`VulkanBackend::read_pixels`]
    /// bytes (channel order follows this format).
    #[must_use]
    pub fn format(&self) -> vk::Format {
        self.format
    }

    /// The depth attachment format chosen at construction (D32 → D24S8 →
    /// D16, first supported).
    #[must_use]
    pub fn depth_format(&self) -> vk::Format {
        self.depth_format
    }

    /// Consume an outstanding acquire-semaphore signal left by a dropped
    /// Open frame.
    ///
    /// `vkAcquireNextImageKHR` signals the binary `image_available`
    /// semaphore; only a submission that *waits* on it drains it. Dropping a
    /// frame without presenting (or flushing) leaves it signaled, and the
    /// next acquire may not reuse a signaled semaphore
    /// (VUID-vkAcquireNextImageKHR-semaphore-01286). An empty submission —
    /// wait on the signal, signal the frame fence, wait the fence — drains
    /// it exactly like the readback flush does.
    /// Recover a stale Open frame: drain the outstanding acquire-semaphore
    /// signal AND return the acquired image to the swapchain pool.
    ///
    /// `vkAcquireNextImageKHR` both signals the binary `image_available`
    /// semaphore and takes an image out of the pool; only a submission that
    /// *waits* on the signal drains it (VUID-vkAcquireNextImageKHR-
    /// semaphore-01286), and only a *present* recycles the image — without
    /// the present, `image_count()` dropped frames exhaust the pool and the
    /// next acquire times out (review round 3, P1). The recovery records a
    /// layout-only transition of the image to `PRESENT_SRC` (the stale
    /// recording that would have done this was discarded), submits it (the
    /// same submission consumes the semaphore), waits the fence, then
    /// presents with no wait semaphore — the image's contents are garbage,
    /// which a recovery frame is allowed to be.
    /// Submit an ENDED recording (phase `Flushing`), applying the poison
    /// discipline, and commit `Flushed` on success. Shared by the readback
    /// flush and its interrupted-retry path — the recording must already be
    /// ended when this runs (round 7, P1).
    fn finish_flush(&self, render: &mut RenderState) -> Result<()> {
        let _queue = queue_guard();
        let RenderPhase::Flushing(index) = render.phase else {
            return Err(GraphicsError::Internal(
                "finish_flush called outside Flushing".into(),
            ));
        };
        unsafe {
            let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
            let submit = vk::SubmitInfo::default()
                .wait_semaphores(std::slice::from_ref(&self.image_available))
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(std::slice::from_ref(&render.cmd));
            self.device
                .reset_fences(std::slice::from_ref(&render.fence))
                .map_err(|e| GraphicsError::Internal(format!("fence reset: {e}")))?;
            // A submission failure here strands the unsignaled fence exactly
            // as in frame recovery — poison so entry points fail fast instead
            // of deadlocking (review round 6, P1).
            if let Err(e) = self.device.queue_submit(
                self.graphics_queue,
                std::slice::from_ref(&submit),
                render.fence,
            ) {
                render.broken = true;
                self.poison_buffer_retention();
                return Err(GraphicsError::Internal(format!("readback submit: {e}")));
            }
            if let Err(e) =
                self.device
                    .wait_for_fences(std::slice::from_ref(&render.fence), true, u64::MAX)
            {
                render.broken = true;
                self.poison_buffer_retention();
                return Err(GraphicsError::Internal(format!("readback wait: {e}")));
            }
        }
        render.phase = RenderPhase::Flushed(index);
        Ok(())
    }

    /// Drain textures bound into the completed recording: clear the
    /// bound set and destroy graveyard inners. Called at every Idle
    /// commit — the first moment no pending recording can reference a
    /// texture (review round 1, P1).
    ///
    /// Lock order: render lock (held by caller) → bindings lock. Never
    /// the reverse (`vulkan_texture_drop` takes only the bindings lock).
    ///
    /// PROTOCOL NOTE (review round 4, P3): these destroys run OUTSIDE the
    /// bindings guard — deliberately, and safely: this path is
    /// backend-owned and runs under the render lock, and the inners it
    /// destroys were REMOVED from the registry under the guard, so a
    /// concurrent public drop targets a different inner or queues on the
    /// lock. The guard-through-destroy discipline applies to the public
    /// drop path, whose races are arbitrary users; backend-owned paths
    /// are ordered by construction.
    /// Poison buffer retention (called wherever `broken` is set): the
    /// pending recording's completion can no longer be confirmed, so every
    /// bound or retired buffer moves to the leak list — never destroyed
    /// (round 9, P1). Lock order: render (held by callers) → retention.
    fn poison_buffer_retention(&self) {
        let mut guard = self.buffer_retention.lock().expect("buffer retention lock");
        if guard.poisoned {
            return; // already poisoned — idempotent
        }
        guard.poisoned = true;
        let bound = std::mem::take(&mut guard.bound);
        let graveyard = std::mem::take(&mut guard.graveyard);
        let bound_p = std::mem::take(&mut guard.bound_pipelines);
        let graveyard_p = std::mem::take(&mut guard.graveyard_pipelines);
        if !bound.is_empty() || !graveyard.is_empty() {
            eprintln!(
                "goldenweek: backend broken with in-flight vertex buffers; leaking {} GPU buffer(s) rather than destroying unconfirmed GPU work",
                bound.len() + graveyard.len()
            );
        }
        if !bound_p.is_empty() || !graveyard_p.is_empty() {
            eprintln!(
                "goldenweek: backend broken with in-flight pipelines; leaking {} pipeline(s) rather than destroying unconfirmed GPU work",
                bound_p.len() + graveyard_p.len()
            );
        }
        guard.leaked.extend(graveyard);
        guard.leaked_pipelines.extend(graveyard_p);
        let _ = (bound, bound_p);
        // `bound` holds only pointers; the boxes they point at are the
        // public handles' — nothing to move for still-live ones here.
        // The still-live handles will find `alive`/poison state on drop.
        let _ = bound;
    }

    /// Drain buffer retention at a frame's Idle commit: completion was
    /// fence-confirmed, so the graveyard can be destroyed and the bound
    /// set clears. Lock order: render (held by callers) → queue (held by
    /// callers) → retention (taken inside).
    /// CALLER-LOCKS CONTRACT (round 13 consolidation): every QUEUE-mutating
    /// operation — submit, present, and quiescing teardown — runs under an
    /// explicit `queue_guard()` acquired in the SAME function; self-locking
    /// helpers are forbidden (they deadlock under a caller's held guard,
    /// review rounds 11–12, and invite bare call sites, round 12). Pure
    /// fence waits (wait_for_fences) need no QUEUE_LOCK — a fence is not a
    /// queue object and no external synchronization is required. The
    /// zunesha teardown below quiesces the device, so the CALLER must hold
    /// QUEUE_LOCK across this call; the retention lock is then taken
    /// inside (queue→retention — never inverted).
    fn drain_buffer_retention(&self) {
        let mut guard = self.buffer_retention.lock().expect("buffer retention lock");
        guard.bound.clear();
        guard.bound_pipelines.clear();
        let graveyard = std::mem::take(&mut guard.graveyard);
        let graveyard_pipelines = std::mem::take(&mut guard.graveyard_pipelines);
        drop(guard);
        for inner in graveyard {
            drop(inner); // zunesha teardown (device quiesce) — queue held ✓
        }
        // Safety: completion fence-confirmed at the Idle commit.
        for inner in graveyard_pipelines {
            unsafe { destroy_pipeline_inner(inner) };
        }
    }

    /// CALLER-LOCKS CONTRACT (round 13 consolidation): the caller must
    /// hold QUEUE_LOCK across this call — uniform with
    /// [`drain_buffer_retention`], even though the texture destroys here
    /// are direct ash calls; one rule, no exceptions.
    fn drain_texture_bindings(&self) {
        let drained: Vec<VulkanTextureInner> = {
            let mut bindings = self.texture_bindings.lock().expect("texture bindings lock");
            bindings.bound.clear();
            std::mem::take(&mut bindings.graveyard)
        };
        for inner in drained {
            // Safety: backend alive (caller holds render lock), no
            // recording references these (drain point).
            unsafe { destroy_texture_inner(Box::new(inner)) };
        }
    }

    /// Fast-fail check for a backend poisoned by a failed frame recovery —
    /// the unsignaled fence makes every later fence wait a deadlock, so
    /// entry points return this error instead of hanging (review round 5,
    /// P1).
    fn check_not_broken(render: &RenderState) -> Result<()> {
        if render.broken {
            return Err(GraphicsError::Internal(
                "backend is in an unrecoverable state after a failed frame \
                 recovery; drop it and construct a new one"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Recover whatever stale frame state exists — returning any acquired
    /// image to the pool and draining any outstanding acquire-semaphore
    /// signal — so the caller may safely acquire (or tear down) next.
    ///
    /// - **Open(index)**: the recording was discarded, so a layout-only
    ///   `UNDEFINED → PRESENT_SRC` barrier is submitted (the same submission
    ///   drains the semaphore), fence-waited, then presented back.
    /// - **Flushed(index)**: a `read_pixels` flush already submitted the
    ///   render pass (consuming the semaphore and carrying the final
    ///   `PRESENT_SRC` transition) — only the image needs presenting back.
    /// - **Idle**: nothing to do.
    ///
    /// Callers MUST commit the phase to `Idle` on success BEFORE any
    /// subsequent fallible operation — a stale phase surviving a failed
    /// acquire would re-run this recovery and block forever on the
    /// already-consumed semaphore (review round 4, P1).
    fn recover_stale_frame(&self, render: &mut RenderState) -> std::result::Result<(), String> {
        // The recovery submits and presents — serialize against every other
        // queue user, including OTHER backends on this device (round 5 P1).
        let _queue = queue_guard();
        let index = match render.phase {
            RenderPhase::Idle => return Ok(()),
            RenderPhase::Acquired(i)
            | RenderPhase::Open(i)
            | RenderPhase::Flushing(i)
            | RenderPhase::Flushed(i) => i,
        };
        // Acquired/Open/Flushing all have an unconsumed acquire semaphore
        // and no submitted work for the image: barrier-submit (drain +
        // layout) then present-back. Flushing's ended recording is simply
        // reset away (the pool's RESET_COMMAND_BUFFER flag permits it).
        if !matches!(render.phase, RenderPhase::Flushed(_)) {
            unsafe {
                // A stale Open frame left the command buffer mid-recording (begun,
                // render pass open, never ended) — reset before re-beginning
                // (VUID-vkBeginCommandBuffer-commandBuffer-00049). A failed
                // reset must NOT be followed by a begin (00049/07889/00060
                // on the stale recording) — propagate while the state is
                // still retryable (the fence is untouched) (round 9, P1).
                if let Err(e) = self
                    .device
                    .reset_command_buffer(render.cmd, vk::CommandBufferResetFlags::empty())
                {
                    return Err(format!("recover reset: {e}"));
                }
                let begin = vk::CommandBufferBeginInfo::default();
                self.device
                    .begin_command_buffer(render.cmd, &begin)
                    .map_err(|e| format!("recover begin: {e}"))?;
                let barrier = vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::empty())
                    .dst_access_mask(vk::AccessFlags::empty())
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .image(self.images[index as usize])
                    .subresource_range(
                        vk::ImageSubresourceRange::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .level_count(1)
                            .layer_count(1),
                    );
                self.device.cmd_pipeline_barrier(
                    render.cmd,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    std::slice::from_ref(&barrier),
                );
                self.device
                    .end_command_buffer(render.cmd)
                    .map_err(|e| format!("recover end: {e}"))?;
                let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
                let submit = vk::SubmitInfo::default()
                    .wait_semaphores(std::slice::from_ref(&self.image_available))
                    .wait_dst_stage_mask(&wait_stages)
                    .command_buffers(std::slice::from_ref(&render.cmd));
                self.device
                    .reset_fences(std::slice::from_ref(&render.fence))
                    .map_err(|e| format!("recover fence reset: {e}"))?;
                // From this point a submission failure leaves the fence
                // UNSIGNALED with nothing that will ever signal it — any
                // later fence wait deadlocks. Poison the backend so entry
                // points fail fast instead (review round 5, P1).
                if let Err(e) = self.device.queue_submit(
                    self.graphics_queue,
                    std::slice::from_ref(&submit),
                    render.fence,
                ) {
                    render.broken = true;
                    self.poison_buffer_retention();
                    return Err(format!("recover submit: {e}"));
                }
                if let Err(e) =
                    self.device
                        .wait_for_fences(std::slice::from_ref(&render.fence), true, u64::MAX)
                {
                    render.broken = true;
                    self.poison_buffer_retention();
                    return Err(format!("recover fence wait: {e}"));
                }
            }
        }
        // Return the image to the pool — no wait semaphore: for Open, the
        // recovery submit's fence wait already ordered everything; for
        // Flushed, the readback submission was fence-waited at flush time.
        // Contents are garbage-or-stale, which recovery frames may be.
        //
        // A present that FAILED TO ENQUEUE leaves the image still ours:
        // commit Flushed (submit done, present pending — the retry presents
        // again without re-consuming anything) and propagate the error
        // instead of reporting success with a retained image (round 7, P1).
        // Per spec an error return means the present was not enqueued; the
        // retry failing repeatedly (e.g. OUT_OF_DATE) is fast, never a
        // deadlock — the fence is signalled.
        unsafe {
            let present_info = vk::PresentInfoKHR::default()
                .swapchains(std::slice::from_ref(&self.swapchain))
                .image_indices(std::slice::from_ref(&index));
            let pres = self
                .swapchain_fn
                .queue_present(self.graphics_queue, &present_info);
            if let Err(e) = pres {
                if matches!(
                    e,
                    vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_SURFACE_LOST_KHR
                ) {
                    // OUT_OF_DATE / SURFACE_LOST mean the swapchain or
                    // surface is gone and the engine has released the image:
                    // re-presenting it is a duplicate present (VUID 01430)
                    // and keeps the native window in use, refusing later
                    // recreation (rounds 8–9, P1). No image is owned
                    // anymore.
                    render.phase = RenderPhase::Idle;
                    // The stale recording that may have bound textures is
                    // discarded with this frame — drain (review round 2,
                    // P2; recovery runs under the render lock). The
                    // CALLER-LOCKS CONTRACT (round 13 consolidation)
                    // makes this safe under the still-held guard: the
                    // drains take no queue lock themselves — round 11's
                    // deadlock was born from them doing so.
                    self.drain_texture_bindings();
                    self.drain_buffer_retention();
                    return Err(format!(
                        "recover present-back: {e} (swapchain/surface lost — recreate required)"
                    ));
                }
                // An allocation-class failure was NOT enqueued: the image is
                // still ours. Commit Flushed (submit done, present pending —
                // the retry presents again without re-consuming anything)
                // and propagate the error instead of reporting success with
                // a retained image (round 7, P1). A retry failing repeatedly
                // is fast, never a deadlock — the fence is signalled.
                render.phase = RenderPhase::Flushed(index);
                return Err(format!("recover present-back: {e}"));
            }
        }
        Ok(())
    }

    /// Tear down and rebuild the swapchain (and the extent-sized depth
    /// buffer) at a new size, reusing the render pass so previously compiled
    /// pipelines stay valid.
    ///
    /// `requested` is the desired extent; on surfaces with a defined current
    /// extent (real windows) the surface's extent always wins, otherwise the
    /// request is clamped to the surface's limits (`None` → the 256 default).
    ///
    /// # Contract
    ///
    /// - **No live [`Frame`] may outlive this call** — a frame
    ///   acquired before the recreate refers to a destroyed swapchain and
    ///   must not be drawn into or presented afterwards (present it or drop
    ///   it first; a *dropped* unpresented frame is fully supported — the
    ///   stale recording is discarded exactly as the next acquire would).
    /// - **Refused** with [`GraphicsError::RecreateRefused`] if the surface's
    ///   format changed: the render pass and every compiled pipeline are
    ///   bound to the old format. Drop the pipelines, recreate, recompile.
    /// - **Failure semantics** (two windows, boundary = the `oldSwapchain`
    ///   handoff CALL): a failure *before* the handoff (caps/format/
    ///   extent) leaves the old swapchain intact and usable. The handoff is
    ///   required (a native window cannot be re-associated without it) and
    ///   *retires the old swapchain whether or not the creation succeeds*
    ///   (WSI spec) — so a failure *at or after* the handoff leaves the
    ///   backend without a usable swapchain (the retired handle is
    ///   destroyed and cleared): drop the backend and construct a new one.
    pub fn recreate_swapchain(&mut self, requested: Option<(u32, u32)>) -> Result<()> {
        // Recover exactly like the next acquire would from a dropped frame:
        // wait for any in-flight execution, then discard any stale recording.
        // (A live Frame cannot be detected — the documented contract above
        // governs it.)
        {
            let mut render = self.render.lock().expect("render state lock");
            Self::check_not_broken(&render)?;
            unsafe {
                let _ = self.device.wait_for_fences(
                    std::slice::from_ref(&render.fence),
                    true,
                    u64::MAX,
                );
                // A stale frame (Open or Flushed) holds an acquired image —
                // return it (plus any outstanding signal) before the
                // teardown (review rounds 1, 3 and 4, P1).
                {
                    self.recover_stale_frame(&mut render).map_err(|e| {
                        GraphicsError::RecreateRefused {
                            message: format!("stale-frame recovery: {e}"),
                        }
                    })?;
                }
                let _ = self
                    .device
                    .reset_command_buffer(render.cmd, vk::CommandBufferResetFlags::empty());
            }
            render.phase = RenderPhase::Idle;
            // The discarded recording may have bound textures — drain
            // BEFORE the teardown destroys anything they reference (review
            // round 3, P2; recovery ran under the render lock).
            // CALLER-LOCKS CONTRACT: this section takes the queue guard
            // itself (round 13 consolidation).
            {
                let _queue = queue_guard();
                self.drain_texture_bindings();
                self.drain_buffer_retention();
            }
        }
        // Safety: no submission may reference the objects being destroyed.
        unsafe {
            {
                let _queue = queue_guard();
                let _ = self.device.device_wait_idle();
            }
        }

        let instance = self.zunesha_device.raw_instance();
        let surface_fn = khr::surface::Instance::new(self.zunesha_device.entry(), &instance);
        let caps = unsafe {
            surface_fn
                .get_physical_device_surface_capabilities(self.physical_device, self.surface)
                .map_err(|e| GraphicsError::SurfaceUnavailable {
                    message: format!("vkGetPhysicalDeviceSurfaceCapabilitiesKHR: {e}"),
                })?
        };
        let formats = unsafe {
            surface_fn
                .get_physical_device_surface_formats(self.physical_device, self.surface)
                .map_err(|e| GraphicsError::SurfaceUnavailable {
                    message: format!("vkGetPhysicalDeviceSurfaceFormatsKHR: {e}"),
                })?
        };
        if formats.is_empty() {
            return Err(GraphicsError::SurfaceUnavailable {
                message: "surface offers no formats".into(),
            });
        }
        let chosen = choose_surface_format(&formats);
        if chosen.format != self.format {
            return Err(GraphicsError::RecreateRefused {
                message: format!(
                    "surface format changed ({:?} -> {:?}); pipelines bound to the old \
                     render pass must be recompiled after recreating",
                    self.format, chosen.format
                ),
            });
        }
        let (width, height) = resolve_extent(&caps, requested);
        // Zero extents (minimized windows report a zero currentExtent) are
        // invalid swapchain input (VUID-...-imageExtent-01689) — reject
        // BEFORE the oldSwapchain handoff, which would retire the old
        // swapchain even on a failed creation (review round 3, P1).
        if width == 0 || height == 0 {
            return Err(GraphicsError::RecreateRefused {
                message: "surface extent is zero (minimized window?); retry after \
                         restore"
                    .into(),
            });
        }
        let extent = vk::Extent2D { width, height };

        // Image count: same policy as construction (FIFO, >= 2, <= max).
        let min_count = caps.min_image_count.max(2);
        let image_count = if caps.max_image_count > 0 {
            min_count.min(caps.max_image_count)
        } else {
            min_count
        };

        // Build the replacement under the same RAII guard discipline as
        // `new`: any failure destroys the partial new state and leaves the
        // old swapchain untouched. The new swapchain is created WITHOUT the
        // oldSwapchain handoff — passing it would retire the old one, making
        // it unusable if a later step here fails.
        let mut scratch = InitScratch {
            device: &self.device,
            swapchain_fn: &self.swapchain_fn,
            swapchain: vk::SwapchainKHR::null(),
            image_views: Vec::new(),
            depth_image: None,
            depth_memory: None,
            depth_view: None,
            render_pass: None,
            framebuffers: Vec::new(),
            command_pool: None,
            fence: None,
            image_available: None,
            render_finished: Vec::new(),
            // The texture set layout is owned by the backend and survives
            // swapchain recreation — the scratch never destroys it.
            texture_set_layout: None,
        };

        let create_info = vk::SwapchainCreateInfoKHR::default()
            .surface(self.surface)
            .min_image_count(image_count)
            .image_format(chosen.format)
            .image_color_space(chosen.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(swapchain_usage_flags(&caps))
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(vk::PresentModeKHR::FIFO)
            .clipped(false)
            // The handoff is REQUIRED on native windows: creating a
            // replacement for a surface whose native window is already
            // associated with a live swapchain, with oldSwapchain = null,
            // returns VK_ERROR_NATIVE_WINDOW_IN_USE_KHR (WSI spec).
            .old_swapchain(self.swapchain);
        // The handoff retires the old swapchain REGARDLESS of whether this
        // call succeeds (WSI spec; review round 2, P2) — so both outcomes
        // must destroy the retired handle and clear the field (Drop would
        // otherwise double-destroy it).
        let new_swapchain = match unsafe { self.swapchain_fn.create_swapchain(&create_info, None) }
        {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    self.swapchain_fn.destroy_swapchain(self.swapchain, None);
                }
                self.swapchain = vk::SwapchainKHR::null();
                return Err(GraphicsError::InitFailed(format!(
                    "vkCreateSwapchainKHR (recreate): {e}"
                )));
            }
        };
        // Registered before the next fallible call — a later failure must
        // not leak the replacement (review round 1, P1).
        scratch.swapchain = new_swapchain;
        // The retired old swapchain: no outstanding presents, no
        // acquireable images — destroy it NOW and clear the field so the
        // backend Drop (which a later failure reaches) cannot
        // double-destroy it (review round 2, P1). From the handoff onward
        // a failure of any later step leaves the backend WITHOUT a usable
        // swapchain (old retired+destroyed, partial replacement cleaned by
        // the scratch guard): drop the backend and construct a new one.
        unsafe {
            self.swapchain_fn.destroy_swapchain(self.swapchain, None);
        }
        self.swapchain = vk::SwapchainKHR::null();
        let images = unsafe { self.swapchain_fn.get_swapchain_images(new_swapchain) }
            .map_err(|e| GraphicsError::InitFailed(format!("swapchain images (recreate): {e}")))?;

        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let mut new_views: Vec<vk::ImageView> = Vec::new();
        for &image in &images {
            let ci = vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(self.format)
                .subresource_range(subresource);
            let view = unsafe { self.device.create_image_view(&ci, None) }.map_err(|e| {
                GraphicsError::InitFailed(format!("vkCreateImageView (recreate): {e}"))
            })?;
            scratch.image_views.push(view);
            new_views.push(view);
        }

        // Depth buffer at the new extent (format re-picked; same device →
        // same result).
        let depth_format = pick_depth_format(&instance, self.physical_device).ok_or_else(|| {
            GraphicsError::InitFailed("no supported depth format (D32/D24S8/D16)".into())
        })?;
        let depth_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(depth_format)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .usage(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let new_depth_image =
            unsafe { self.device.create_image(&depth_ci, None) }.map_err(|e| {
                GraphicsError::InitFailed(format!("vkCreateImage (depth, recreate): {e}"))
            })?;
        scratch.depth_image = Some(new_depth_image);
        let depth_req = unsafe { self.device.get_image_memory_requirements(new_depth_image) };
        let memory_props =
            unsafe { instance.get_physical_device_memory_properties(self.physical_device) };
        let memory_type = (0..memory_props.memory_type_count)
            .find(|&i| {
                depth_req.memory_type_bits & (1 << i) != 0
                    && memory_props.memory_types[i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or_else(|| {
                GraphicsError::InitFailed("no device-local memory type for depth image".into())
            })?;
        let depth_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(depth_req.size)
            .memory_type_index(memory_type);
        let new_depth_memory =
            unsafe { self.device.allocate_memory(&depth_alloc, None) }.map_err(|e| {
                GraphicsError::InitFailed(format!("vkAllocateMemory (depth, recreate): {e}"))
            })?;
        scratch.depth_memory = Some(new_depth_memory);
        unsafe {
            self.device
                .bind_image_memory(new_depth_image, new_depth_memory, 0)
        }
        .map_err(|e| {
            GraphicsError::InitFailed(format!("vkBindImageMemory (depth, recreate): {e}"))
        })?;
        let depth_view_ci = vk::ImageViewCreateInfo::default()
            .image(new_depth_image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(depth_format)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::DEPTH)
                    .level_count(1)
                    .layer_count(1),
            );
        let new_depth_view = unsafe { self.device.create_image_view(&depth_view_ci, None) }
            .map_err(|e| {
                GraphicsError::InitFailed(format!("vkCreateImageView (depth, recreate): {e}"))
            })?;
        scratch.depth_view = Some(new_depth_view);

        // Render pass is REUSED: same formats → every compiled pipeline
        // stays subpass-compatible.
        let mut new_framebuffers: Vec<vk::Framebuffer> = Vec::new();
        for &view in &new_views {
            let fb_attachments = [view, new_depth_view];
            let ci = vk::FramebufferCreateInfo::default()
                .render_pass(self.render_pass)
                .attachments(&fb_attachments)
                .width(extent.width)
                .height(extent.height)
                .layers(1);
            let fb = unsafe { self.device.create_framebuffer(&ci, None) }.map_err(|e| {
                GraphicsError::InitFailed(format!("vkCreateFramebuffer (recreate): {e}"))
            })?;
            scratch.framebuffers.push(fb);
            new_framebuffers.push(fb);
        }

        // Per-image present semaphores are swapchain-image resources, so they
        // are rebuilt with the images (the original contract's "swapchain init
        // + recreate rebuild" point): the old array is destroyed with the old
        // swapchain below, the new one is created here and committed with the
        // rest of the replacement. A failure before the commit leaves the old
        // array intact and the new ones destroyed by the scratch guard.
        let mut new_semaphores: Vec<vk::Semaphore> = Vec::with_capacity(images.len());
        let semaphore_ci = vk::SemaphoreCreateInfo::default();
        for _ in &images {
            let sem =
                unsafe { self.device.create_semaphore(&semaphore_ci, None) }.map_err(|e| {
                    GraphicsError::InitFailed(format!("vkCreateSemaphore (recreate): {e}"))
                })?;
            scratch.render_finished.push(sem);
            new_semaphores.push(sem);
        }

        // All steps succeeded — the scratch guard is disarmed, the old
        // extent-sized objects are destroyed, and the new state lands.
        scratch.disarm();
        drop(scratch);
        unsafe {
            for &fb in &self.framebuffers {
                self.device.destroy_framebuffer(fb, None);
            }
            for &view in &self.image_views {
                self.device.destroy_image_view(view, None);
            }
            for &sem in &self.render_finished {
                self.device.destroy_semaphore(sem, None);
            }
            self.device.destroy_image_view(self.depth_view, None);
            self.device.destroy_image(self.depth_image, None);
            self.device.free_memory(self.depth_memory, None);
            // (the old swapchain was already destroyed right after the
            // handoff retired it)
        }
        self.swapchain = new_swapchain;
        self.readback_supported = caps
            .supported_usage_flags
            .contains(vk::ImageUsageFlags::TRANSFER_SRC);
        self.images = images;
        self.extent = extent;
        self.image_views = new_views;
        self.depth_image = new_depth_image;
        self.depth_memory = new_depth_memory;
        self.depth_view = new_depth_view;
        self.framebuffers = new_framebuffers;
        self.render_finished = new_semaphores;
        Ok(())
    }

    /// Compile a WGSL vertex + fragment pair into a render pipeline.
    ///
    /// Mirrors [`crate::GraphicsBackend::compile_render_pipeline`]: shaders are
    /// translated WGSL → SPIR-V via naga, and `config` (topology, culling,
    /// vertex layout) is baked into the pipeline object. Viewport and scissor
    /// are dynamic states — they are supplied at draw time, so the pipeline
    /// does not depend on the swap extent.
    ///
    /// The returned [`RenderPipeline`] owns its Vulkan objects and destroys
    /// them on drop; it must not outlive the backend (documented invariant —
    /// same posture as Zunesha buffers).
    pub fn compile_render_pipeline(
        &self,
        vertex_entry: &str,
        vertex_source: &str,
        fragment_entry: &str,
        fragment_source: &str,
        config: &PipelineConfig,
    ) -> Result<RenderPipeline> {
        // Binding validation BEFORE anything else (M3): arity, global
        // location uniqueness, stride sanity — no shader work, no GPU work.
        validate_vertex_bindings(&config.vertex_bindings)?;
        // VERIFY (07904): the shader's @location inputs and the bindings'
        // locations must match EXACTLY — a shader input without a binding
        // is a spec-invalid pipeline (UB on strict drivers), and a binding
        // without a shader input is dead data. Checked before any GPU work.
        {
            let shader_locations = vertex_stage_input_locations(vertex_entry, vertex_source)?;
            let binding_locations: std::collections::BTreeSet<u32> = config
                .vertex_bindings
                .iter()
                .flat_map(|b| b.attributes.iter().map(|a| a.location))
                .collect();
            if shader_locations != binding_locations {
                return Err(GraphicsError::InvalidArgument {
                    message: format!(
                        "vertex shader input locations {shader_locations:?} do not match vertex binding locations {binding_locations:?} (VUID Input-07904)"
                    ),
                });
            }
        }

        let vs_spv = compile_stage(vertex_entry, vertex_source, naga::ShaderStage::Vertex)?;
        let fs_spv = compile_stage(fragment_entry, fragment_source, naga::ShaderStage::Fragment)?;

        let vs_ci = vk::ShaderModuleCreateInfo::default().code(&vs_spv);
        let vs_module = unsafe { self.device.create_shader_module(&vs_ci, None) }.map_err(|e| {
            GraphicsError::CompileFailed {
                stage: "vertex",
                entry: vertex_entry.into(),
                message: format!("vkCreateShaderModule: {e}"),
            }
        })?;
        let fs_ci = vk::ShaderModuleCreateInfo::default().code(&fs_spv);
        let fs_module = unsafe { self.device.create_shader_module(&fs_ci, None) }.map_err(|e| {
            GraphicsError::CompileFailed {
                stage: "fragment",
                entry: fragment_entry.into(),
                message: format!("vkCreateShaderModule: {e}"),
            }
        })?;

        let vs_name = CString::new(vertex_entry).map_err(|_| GraphicsError::CompileFailed {
            stage: "vertex",
            entry: vertex_entry.into(),
            message: "entry name contains a NUL byte".into(),
        })?;
        let fs_name = CString::new(fragment_entry).map_err(|_| GraphicsError::CompileFailed {
            stage: "fragment",
            entry: fragment_entry.into(),
            message: "entry name contains a NUL byte".into(),
        })?;

        let stages = [
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::VERTEX)
                .module(vs_module)
                .name(&vs_name),
            vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::FRAGMENT)
                .module(fs_module)
                .name(&fs_name),
        ];

        // Vertex input from the caller's binding list (M3): binding index =
        // list position, input rate from the binding, and each attribute
        // names its OWN binding (no longer hardcoded 0). A zero-stride
        // binding carries no element layout, so it is not DESCRIBED — that
        // keeps the pre-M3 "no vertex input" meaning — but its rate still
        // counts for the draw arity (the config declares the stream).
        let mut vk_bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
        let mut vk_attributes: Vec<vk::VertexInputAttributeDescription> = Vec::new();
        let mut vertex_binding: Option<u32> = None;
        let mut instance_binding: Option<u32> = None;
        for (position, binding) in config.vertex_bindings.iter().enumerate() {
            let position = position as u32;
            match binding.rate {
                VertexInputRate::Vertex => vertex_binding = Some(position),
                VertexInputRate::Instance => instance_binding = Some(position),
            }
            if binding.stride == 0 {
                continue;
            }
            vk_bindings.push(
                vk::VertexInputBindingDescription::default()
                    .binding(position)
                    .stride(binding.stride)
                    .input_rate(to_vk_input_rate(binding.rate)),
            );
            vk_attributes.extend(binding.attributes.iter().map(|a| {
                vk::VertexInputAttributeDescription::default()
                    .binding(position)
                    .location(a.location)
                    .format(to_vk_format(a.format))
                    .offset(a.offset)
            }));
        }
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vk_bindings)
            .vertex_attribute_descriptions(&vk_attributes);

        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(to_vk_topology(config.topology))
            .primitive_restart_enable(false);
        let viewport_state = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(1)
            .scissor_count(1);
        let rasterization = vk::PipelineRasterizationStateCreateInfo::default()
            .polygon_mode(vk::PolygonMode::FILL)
            .cull_mode(to_vk_cull(config.cull_mode))
            .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
            .line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(vk::SampleCountFlags::TYPE_1);
        // Depth: off unless the pipeline opts in. A pipeline with no depth
        // state inside a subpass that *has* a depth attachment is legal — it
        // simply never consults the buffer.
        let depth_stencil = match config.depth {
            Some(depth) => vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(true)
                .depth_write_enable(depth.write_enable)
                .depth_compare_op(to_vk_compare(depth.compare))
                .min_depth_bounds(0.0)
                .max_depth_bounds(1.0),
            None => vk::PipelineDepthStencilStateCreateInfo::default(),
        };
        // Blend: opaque write unless the pipeline opts in. v0.1 applies the
        // same factors to the alpha channel as to color and only the Add op.
        let blend_attachment = match config.blend {
            Some(mode) => vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA)
                .blend_enable(true)
                .src_color_blend_factor(to_vk_blend_factor(mode.src_factor))
                .dst_color_blend_factor(to_vk_blend_factor(mode.dst_factor))
                .color_blend_op(vk::BlendOp::ADD)
                .src_alpha_blend_factor(to_vk_blend_factor(mode.src_factor))
                .dst_alpha_blend_factor(to_vk_blend_factor(mode.dst_factor))
                .alpha_blend_op(vk::BlendOp::ADD),
            None => vk::PipelineColorBlendAttachmentState::default()
                .color_write_mask(vk::ColorComponentFlags::RGBA),
        };
        let color_blend = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(false)
            .attachments(std::slice::from_ref(&blend_attachment));
        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);

        // Every layout declares set 0 (the M1 texture set): shaders that
        // don't sample never reference it (legal); `draw_textured` binds it
        // for those that do.
        let set_layouts = [self.texture_set_layout];
        let layout_ci = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        let layout =
            unsafe { self.device.create_pipeline_layout(&layout_ci, None) }.map_err(|e| {
                GraphicsError::PipelineFailed {
                    message: format!("vkCreatePipelineLayout: {e}"),
                }
            })?;

        let ci = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&input_assembly)
            .viewport_state(&viewport_state)
            .rasterization_state(&rasterization)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth_stencil)
            .color_blend_state(&color_blend)
            .dynamic_state(&dynamic_state)
            .layout(layout)
            .render_pass(self.render_pass)
            .subpass(0);
        let pipelines = unsafe {
            self.device.create_graphics_pipelines(
                vk::PipelineCache::null(),
                std::slice::from_ref(&ci),
                None,
            )
        }
        .map_err(|(_, e)| GraphicsError::PipelineFailed {
            message: format!("vkCreateGraphicsPipelines: {e}"),
        })?;
        let Some(&pipeline) = pipelines.first() else {
            return Err(GraphicsError::PipelineFailed {
                message: "vkCreateGraphicsPipelines returned no pipeline".into(),
            });
        };

        let inner = Box::new(VulkanPipelineInner {
            pipeline,
            layout,
            vs_module,
            fs_module,
            device: self.device.clone(),
            vertex_binding,
            instance_binding,
            retention: Some(Arc::clone(&self.buffer_retention)),
            alive: Some(Arc::clone(&self.alive)),
        });
        Ok(RenderPipeline {
            raw: Box::into_raw(inner) as *mut c_void,
            drop_fn: drop_vulkan_pipeline,
        })
    }

    /// Allocate a GPU buffer and upload `data` — a `zunesha::Buffer`.
    ///
    /// Buffers live in Zunesha's memory domain (ADR 0001): a buffer Borsalino
    /// filled via compute can be bound here as a vertex buffer with **zero
    /// copies**. The buffer self-destructs on drop; it must not outlive the
    /// backend, and in-flight frames reading it must complete first (the
    /// synchronous `present` guarantees this).
    pub fn create_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<GpuBuffer> {
        // Zunesha's device-local staging uploads SUBMIT to the graphics
        // queue inside this call — a queue user like any other. Take the
        // process-wide QUEUE_LOCK so substrate-mediated submissions
        // serialize with Goldenweek's direct ones (review round 6, P1;
        // reproduced: 10 threading errors without it).
        let _queue = queue_guard();
        let buffer = self.zunesha_device.create_buffer(data).map_err(|e| {
            GraphicsError::BufferCreationFailed {
                message: format!("{e}"),
            }
        })?;
        let len = std::mem::size_of_val(data);
        let inner = GpuBufferInner {
            buffer,
            alive: Arc::clone(&self.alive),
            retention: Arc::clone(&self.buffer_retention),
        };
        Ok(GpuBuffer {
            raw: Box::into_raw(Box::new(inner)) as *mut c_void,
            len,
            drop_fn: drop_zunesha_buffer_box,
        })
    }

    /// Adopt an externally-created `zunesha::Buffer` as a `GpuBuffer` (M3).
    ///
    /// No upload, no copy: the handle wraps the GIVEN buffer (which another
    /// client of the shared device — Borsalino's dispatch, or zunesha's own
    /// staging — filled), so a draw reads the same physical buffer. The
    /// drop protocol is the standard one (`alive`/`retention`, graveyard
    /// at frame completion), so an imported instance buffer dropped
    /// mid-recording retires exactly like an uploaded one.
    ///
    /// The import does NOT touch the queue — it allocates and copies
    /// nothing, so no submission (and no `QUEUE_LOCK`) is involved.
    ///
    /// v0.1 tier is same-graphics-queue writes only: queue FIFO ordering
    /// makes them visible to subsequently recorded draws. Cross-family
    /// (compute-queue) writes require ownership transfer and are out of
    /// scope (M2 / Zunesha ADR 0005 Phase 2).
    ///
    /// `GpuBuffer::len` is recorded as 0: `zunesha::Buffer` exposes no
    /// length accessor, and the import performs no copy that would reveal
    /// one. Draws take explicit counts, so nothing reads it.
    pub fn import_zunesha_buffer(
        &self,
        device: &zunesha::vulkan::VulkanDevice,
        buffer: zunesha::Buffer,
    ) -> Result<GpuBuffer> {
        // Provenance (r1 P1-2 + zunesha 0.3 hardening): two checks, both
        // BEFORE any Vulkan command (a buffer from another vkDevice bound
        // here is VUID-vkCmdBindVertexBuffers-commonparent):
        // 1. the passed device must be the one this backend borrowed
        //    (foreign device instance);
        // 2. the buffer must answer to that device — the substrate's
        //    `owns_buffer` closes the residual lying-caller case the
        //    r1 fix documented (a third-party buffer passed WITH this
        //    backend's device).
        if !std::ptr::eq(self.zunesha_device as *const _, device as *const _) {
            return Err(GraphicsError::ImportRejected {
                message:
                    "import_zunesha_buffer: the buffer's device is not this backend's shared device"
                        .into(),
                buffer,
            });
        }
        if !self.zunesha_device.owns_buffer(&buffer) {
            return Err(GraphicsError::ImportRejected {
                message:
                    "import_zunesha_buffer: buffer was not created by this backend's shared device"
                        .into(),
                buffer,
            });
        }
        let inner = GpuBufferInner {
            buffer,
            alive: Arc::clone(&self.alive),
            retention: Arc::clone(&self.buffer_retention),
        };
        Ok(GpuBuffer {
            raw: Box::into_raw(Box::new(inner)) as *mut c_void,
            len: 0,
            drop_fn: drop_zunesha_buffer_box,
        })
    }

    /// Create an immutable RGBA8 texture and upload `data` — M1.
    ///
    /// One call, one state machine: validate → stage → create image
    /// resources → upload (synchronous submit-and-wait on the graphics
    /// queue via a transient pool) → build the descriptor set. The texture
    /// is immediately sampleable when this returns.
    ///
    /// The texture's descriptor set is declared against `self.texture_set_layout`:
    /// binding 0 is the sampled image and binding 1 its sampler (the split
    /// naga emits for WGSL's separate `texture_2d` + `sampler` globals).
    pub fn create_texture(
        &self,
        desc: &TextureDesc,
        data: &[u8],
        filter: FilterMode,
    ) -> Result<Texture> {
        // `validate` also fixes the payload length (`w * h * 4`).
        desc.validate(data)
            .map_err(|e| GraphicsError::InvalidArgument {
                message: e.to_string(),
            })?;

        let instance = self.zunesha_device.raw_instance();
        let memory_props =
            unsafe { instance.get_physical_device_memory_properties(self.physical_device) };
        let mut guard = TextureScratch {
            device: self.device.clone(),
            staging: None,
            staging_memory: None,
            image: None,
            image_memory: None,
            view: None,
            sampler: None,
            command_pool: None,
            descriptor_pool: None,
            leak: false,
        };

        // 1. Staging: host-visible, HOST_COHERENT, TRANSFER_SRC. Hand-rolled
        //    (a transient internal detail — the zunesha::Buffer seam stays
        //    for compute-shared buffers).
        let staging_ci = vk::BufferCreateInfo::default()
            .size(data.len() as u64)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let staging = unsafe { self.device.create_buffer(&staging_ci, None) }.map_err(|e| {
            GraphicsError::TextureCreate {
                message: format!("staging buffer: {e}"),
            }
        })?;
        guard.staging = Some(staging);
        let staging_req = unsafe { self.device.get_buffer_memory_requirements(staging) };
        let staging_type = find_memory_type(
            &memory_props,
            staging_req.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )
        .ok_or_else(|| GraphicsError::TextureCreate {
            message: "no host-visible, host-coherent memory type for staging".into(),
        })?;
        let staging_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(staging_req.size)
            .memory_type_index(staging_type);
        let staging_memory =
            unsafe { self.device.allocate_memory(&staging_alloc, None) }.map_err(|e| {
                GraphicsError::TextureCreate {
                    message: format!("staging memory: {e}"),
                }
            })?;
        guard.staging_memory = Some(staging_memory);
        unsafe { self.device.bind_buffer_memory(staging, staging_memory, 0) }.map_err(|e| {
            GraphicsError::TextureCreate {
                message: format!("bind staging memory: {e}"),
            }
        })?;
        unsafe {
            let ptr = self
                .device
                .map_memory(
                    staging_memory,
                    0,
                    staging_req.size,
                    vk::MemoryMapFlags::empty(),
                )
                .map_err(|e| GraphicsError::TextureCreate {
                    message: format!("map staging memory: {e}"),
                })?;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            self.device.unmap_memory(staging_memory);
        }

        // 2. Image + memory + view + sampler.
        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let image_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED)
            // EXCLUSIVE: M1 images are touched only by the graphics
            // family; CONCURRENT with a single family index is flagged by
            // validation (00942) and gains nothing until cross-queue
            // ownership lands (Zunesha ADR 0005 Phase 2's ledger) —
            // review round 1, P1.
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { self.device.create_image(&image_ci, None) }.map_err(|e| {
            GraphicsError::TextureCreate {
                message: format!("texture image: {e}"),
            }
        })?;
        guard.image = Some(image);
        let image_req = unsafe { self.device.get_image_memory_requirements(image) };
        let image_type = find_memory_type(
            &memory_props,
            image_req.memory_type_bits,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .ok_or_else(|| GraphicsError::TextureCreate {
            message: "no device-local memory type for texture".into(),
        })?;
        let image_alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(image_req.size)
            .memory_type_index(image_type);
        let image_memory =
            unsafe { self.device.allocate_memory(&image_alloc, None) }.map_err(|e| {
                GraphicsError::TextureCreate {
                    message: format!("texture memory: {e}"),
                }
            })?;
        guard.image_memory = Some(image_memory);
        unsafe { self.device.bind_image_memory(image, image_memory, 0) }.map_err(|e| {
            GraphicsError::TextureCreate {
                message: format!("bind texture memory: {e}"),
            }
        })?;
        let view_ci = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(subresource);
        let view = unsafe { self.device.create_image_view(&view_ci, None) }.map_err(|e| {
            GraphicsError::TextureCreate {
                message: format!("texture view: {e}"),
            }
        })?;
        guard.view = Some(view);
        let filter_vk = match filter {
            FilterMode::Nearest => vk::Filter::NEAREST,
            FilterMode::Linear => vk::Filter::LINEAR,
        };
        let sampler_ci = vk::SamplerCreateInfo::default()
            .mag_filter(filter_vk)
            .min_filter(filter_vk)
            .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .mip_lod_bias(0.0)
            .anisotropy_enable(false)
            .max_anisotropy(1.0)
            .compare_enable(false)
            .min_lod(0.0)
            .max_lod(0.0)
            .border_color(vk::BorderColor::FLOAT_OPAQUE_BLACK)
            .unnormalized_coordinates(false);
        let sampler = unsafe { self.device.create_sampler(&sampler_ci, None) }.map_err(|e| {
            GraphicsError::TextureCreate {
                message: format!("texture sampler: {e}"),
            }
        })?;
        guard.sampler = Some(sampler);

        // 3. Upload (synchronous, one-shot, transient pool + fence).
        let pool_ci = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(self.graphics_queue_family);
        let upload_pool =
            unsafe { self.device.create_command_pool(&pool_ci, None) }.map_err(|e| {
                GraphicsError::TextureUpload {
                    message: format!("upload command pool: {e}"),
                }
            })?;
        guard.command_pool = Some(upload_pool);
        let cb_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(upload_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&cb_ci) }
            .map_err(|e| GraphicsError::TextureUpload {
                message: format!("upload command buffer: {e}"),
            })?
            .first()
            .copied()
            .ok_or_else(|| GraphicsError::TextureUpload {
                message: "no upload command buffer allocated".into(),
            })?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let to_transfer = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(subresource);
        let to_shader = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
            .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(subresource);
        let copy = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width: desc.width,
                height: desc.height,
                depth: 1,
            });
        unsafe {
            self.device.begin_command_buffer(cmd, &begin).map_err(|e| {
                GraphicsError::TextureUpload {
                    message: format!("upload begin: {e}"),
                }
            })?;
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                std::slice::from_ref(&to_transfer),
            );
            self.device.cmd_copy_buffer_to_image(
                cmd,
                staging,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&copy),
            );
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::FRAGMENT_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                std::slice::from_ref(&to_shader),
            );
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| GraphicsError::TextureUpload {
                    message: format!("upload end: {e}"),
                })?;
            let fence_ci = vk::FenceCreateInfo::default();
            let fence = self.device.create_fence(&fence_ci, None).map_err(|e| {
                GraphicsError::TextureUpload {
                    message: format!("upload fence: {e}"),
                }
            })?;
            let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            // Serialize with all other graphics-queue users — BOTH the
            // render state lock (this backend) and the process-wide queue
            // lock (other backends sharing this device's queue): Vulkan
            // queues require external synchronization (review rounds 1
            // and 5, P1). Uploads are init-time — blocking concurrent
            // frames briefly is the v0.1 contract.
            let _render_guard = self.render.lock().expect("render state lock");
            let _queue_guard = queue_guard();
            let submitted =
                self.device
                    .queue_submit(self.graphics_queue, std::slice::from_ref(&submit), fence);
            match submitted {
                Err(e) => {
                    // The submission was not enqueued — the fence and
                    // command buffer are idle and safe to release.
                    self.device.destroy_fence(fence, None);
                    self.device
                        .free_command_buffers(upload_pool, std::slice::from_ref(&cmd));
                    return Err(GraphicsError::TextureUpload {
                        message: format!("upload submit: {e}"),
                    });
                }
                Ok(()) => {
                    if let Err(e) =
                        self.device
                            .wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)
                    {
                        // The submission IS pending on the queue: destroying
                        // the fence, the command buffer, the staging buffer,
                        // or the image now is use-after-free. LEAK
                        // everything deliberately (stderr note) — the Zunesha
                        // 0.1.2 `unconfirmed_submission` discipline (review
                        // round 1, P1).
                        eprintln!(
                            "goldenweek: texture upload fence wait failed ({e}); \nleaking upload resources (fence, command pool, staging, image) rather than destroying in-flight GPU work"
                        );
                        guard.leak = true;
                        return Err(GraphicsError::TextureUpload {
                            message: format!("upload wait: {e} (resources leaked)"),
                        });
                    }
                }
            }
            self.device.destroy_fence(fence, None);
            self.device
                .free_command_buffers(upload_pool, std::slice::from_ref(&cmd));
        }
        // The staging buffer has done its job — release it now rather than
        // holding host memory for the texture's lifetime.
        if let Some(memory) = guard.staging_memory.take() {
            unsafe { self.device.free_memory(memory, None) };
        }
        if let Some(buffer) = guard.staging.take() {
            unsafe { self.device.destroy_buffer(buffer, None) };
        }

        // 4. Descriptor pool + set (the pool is destroyed at texture drop,
        //    which frees the set — no per-backend pool-exhaustion state).
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 1,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: 1,
            },
        ];
        let descriptor_pool_ci = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let descriptor_pool = unsafe {
            self.device
                .create_descriptor_pool(&descriptor_pool_ci, None)
        }
        .map_err(|e| GraphicsError::TextureCreate {
            message: format!("descriptor pool: {e}"),
        })?;
        guard.descriptor_pool = Some(descriptor_pool);
        let set_alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(descriptor_pool)
            .set_layouts(std::slice::from_ref(&self.texture_set_layout));
        let set = unsafe { self.device.allocate_descriptor_sets(&set_alloc) }
            .map_err(|e| GraphicsError::TextureCreate {
                message: format!("descriptor set: {e}"),
            })?
            .first()
            .copied()
            .ok_or_else(|| GraphicsError::TextureCreate {
                message: "no descriptor set allocated".into(),
            })?;
        let image_info = vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: view,
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        };
        let sampler_info = vk::DescriptorImageInfo {
            sampler,
            image_view: vk::ImageView::null(),
            image_layout: vk::ImageLayout::UNDEFINED,
        };
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .image_info(std::slice::from_ref(&image_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(std::slice::from_ref(&sampler_info)),
        ];
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };

        // 5. Box the inner and hand it to the opaque handle.
        let inner = Box::new(VulkanTextureInner {
            view: guard.view.take().expect("texture view"),
            sampler: guard.sampler.take().expect("texture sampler"),
            image: guard.image.take().expect("texture image"),
            memory: guard.image_memory.take().expect("texture memory"),
            pool: guard.descriptor_pool.take().expect("descriptor pool"),
            alive: Arc::clone(&self.alive),
            bindings: Arc::clone(&self.texture_bindings),
            set,
            width: desc.width,
            height: desc.height,
            device: self.device.clone(),
        });
        Ok(Texture {
            raw: Box::into_raw(inner) as *mut c_void,
            width: desc.width,
            height: desc.height,
            drop_fn: vulkan_texture_drop,
        })
    }

    /// Acquire the next frame for rendering.
    ///
    /// Blocks until a swapchain image is available, then begins the frame
    /// command buffer and the render pass (clearing the image to the backend's
    /// clear color) and records the viewport/scissor. The returned [`Frame`]
    /// grants exclusive recording access — draw into it via
    /// [`VulkanBackend::draw`], then present. Dropping an unpresented frame is
    /// well-defined: the recording is discarded (the image is simply not
    /// displayed).
    pub fn acquire_frame(&self) -> Result<Frame> {
        let mut render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;

        // Wait for the previous frame's command buffer to finish. The fence
        // is signalled whenever no frame is in flight (created signalled, and
        // left signalled by present's wait), so this passes immediately unless
        // a submission is still executing. The fence is NOT reset here: it is
        // reset only immediately before the submit that will signal it (see
        // `present`), so a dropped frame never leaves an unsignalled fence to
        // deadlock the next acquire.
        unsafe {
            self.device
                .wait_for_fences(std::slice::from_ref(&render.fence), true, u64::MAX)
                .map_err(|e| GraphicsError::AcquireFailed {
                    message: format!("fence wait: {e}"),
                })?;
            // A stale frame (Open or Flushed) holds an acquired image —
            // return it (plus any outstanding signal) before acquiring
            // again, and COMMIT the phase to Idle before the fallible
            // acquire: a failure there must not leave stale state that
            // re-runs this recovery and blocks forever on an
            // already-consumed semaphore (review rounds 1, 3 and 4, P1 —
            // the Open case predates this PR, living here).
            self.recover_stale_frame(&mut render)
                .map_err(|e| GraphicsError::AcquireFailed {
                    message: format!("stale-frame recovery: {e}"),
                })?;
            render.phase = RenderPhase::Idle;
            // CALLER-LOCKS CONTRACT: recovery released its guard on
            // return; this drain section takes its own (round 13).
            {
                let _queue = queue_guard();
                self.drain_texture_bindings();
                self.drain_buffer_retention();
            }
        }

        let (index, _suboptimal) = unsafe {
            self.swapchain_fn.acquire_next_image(
                self.swapchain,
                // Finite timeout: a surface that cannot guarantee forward
                // progress (e.g. headless WSI) must not be handed
                // UINT64_MAX (VUID-vkAcquireNextImageKHR-surface-07783).
                // 10 minutes is far beyond any real FIFO acquire.
                5_000_000_000,
                self.image_available,
                vk::Fence::null(),
            )
        }
        .map_err(|e| GraphicsError::AcquireFailed {
            message: format!("vkAcquireNextImageKHR: {e}"),
        })?;

        // Commit image ownership BEFORE any fallible preparation: a failure
        // below (reset/begin/render-pass begin) must leave a phase the
        // recovery path handles — otherwise the retry would re-signal the
        // already-signaled semaphore (VUID-01286) and take a second image
        // (round 7, P1).
        render.phase = RenderPhase::Acquired(index);

        // Reset the command buffer explicitly: a dropped frame leaves it
        // mid-recording (begun, never ended), which vkBeginCommandBuffer alone
        // cannot recover from. The pool's RESET_COMMAND_BUFFER flag permits
        // this, discarding any stale recording.
        unsafe {
            self.device
                .reset_command_buffer(render.cmd, vk::CommandBufferResetFlags::empty())
                .map_err(|e| GraphicsError::AcquireFailed {
                    message: format!("command buffer reset: {e}"),
                })?;
        }

        // Begin the command buffer and the render pass with a clear.
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .begin_command_buffer(render.cmd, &begin)
                .map_err(|e| GraphicsError::AcquireFailed {
                    message: format!("begin command buffer: {e}"),
                })?;
        }
        let clear = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: [0.1, 0.1, 0.1, 1.0],
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let rp_begin = vk::RenderPassBeginInfo::default()
            .render_pass(self.render_pass)
            .framebuffer(self.framebuffers[index as usize])
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.extent,
            })
            .clear_values(&clear);
        unsafe {
            self.device
                .cmd_begin_render_pass(render.cmd, &rp_begin, vk::SubpassContents::INLINE);
            // Explicit clear in two sub-rects, on top of the load-op clear.
            //
            // Full-surface clears — load-op or explicit — execute on the
            // driver's "fast clear" metadata path, and at least one current
            // Mesa build decompresses that metadata to converted float
            // garbage on WSI swapchain images (headless). Sub-surface
            // clears write real texels (empirically established — ADR 0002).
            // Two rects covering the whole area between them make the
            // background deterministic on every conformant driver,
            // fast-clear bugs included; on healthy drivers this is a
            // redundant overwrite of identical values. (Degenerate 1-px-high
            // surfaces cannot avoid the full-surface path.)
            let (w, h) = (self.extent.width, self.extent.height);
            let mut clear_rects = Vec::with_capacity(2);
            if h > 1 {
                clear_rects.push(vk::ClearRect {
                    base_array_layer: 0,
                    layer_count: 1,
                    rect: vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: w,
                            height: h - 1,
                        },
                    },
                });
                clear_rects.push(vk::ClearRect {
                    base_array_layer: 0,
                    layer_count: 1,
                    rect: vk::Rect2D {
                        offset: vk::Offset2D {
                            x: 0,
                            y: h as i32 - 1,
                        },
                        extent: vk::Extent2D {
                            width: w,
                            height: 1,
                        },
                    },
                });
            } else {
                clear_rects.push(vk::ClearRect {
                    base_array_layer: 0,
                    layer_count: 1,
                    rect: vk::Rect2D {
                        offset: vk::Offset2D { x: 0, y: 0 },
                        extent: vk::Extent2D {
                            width: w,
                            height: h,
                        },
                    },
                });
            }
            let clear_attachments = [vk::ClearAttachment {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                color_attachment: 0,
                clear_value: clear[0],
            }];
            self.device
                .cmd_clear_attachments(render.cmd, &clear_attachments, &clear_rects);
            let viewport = vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: self.extent.width as f32,
                height: self.extent.height as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            self.device
                .cmd_set_viewport(render.cmd, 0, std::slice::from_ref(&viewport));
            let scissor = vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: self.extent,
            };
            self.device
                .cmd_set_scissor(render.cmd, 0, std::slice::from_ref(&scissor));
        }
        render.phase = RenderPhase::Open(index);
        drop(render);

        Ok(Frame::from_inner(FrameInner::Acquired { index }))
    }

    /// Record a non-indexed draw call into `frame`.
    ///
    /// `vertices` is bound as vertex input (interpreted per the pipeline's
    /// vertex layout); `vertex_count` is the number of vertices to draw. Call
    /// zero or more times per frame before
    /// [`VulkanBackend::present`].
    pub fn draw(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        vertex_count: u32,
    ) -> Result<()> {
        let Some(frame_index) = frame.peek_index() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            });
        };
        let pipeline_inner =
            // Safety: `raw` was produced by `Box::into_raw::<VulkanPipelineInner>`
            // in `compile_render_pipeline` and is still valid.
            unsafe { &*(pipeline.raw as *const VulkanPipelineInner) };
        // Safety: `raw` was produced by `Box::into_raw::<zunesha::Buffer>` in
        // `create_buffer` and is still valid.
        // Safety: `raw` was produced by `Box::into_raw<GpuBufferInner>` in
        // `create_buffer` and is still valid.
        let buffer_inner = unsafe { &*(vertices.raw as *const GpuBufferInner) };
        // Owner validation (round 10, P1): a destructor consults the
        // registry baked into its inner (the OWNER's) — a foreign handle
        // would register here but never be retained for THIS recording.
        // Rejected, mirroring the texture rule.
        if !Arc::ptr_eq(&buffer_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "vertex buffer belongs to a different backend".into(),
            });
        }
        match &pipeline_inner.retention {
            Some(r) if Arc::ptr_eq(r, &self.buffer_retention) => {}
            _ => {
                return Err(GraphicsError::InvalidDraw {
                    message: "pipeline belongs to a different backend".into(),
                });
            }
        }
        // Draw arity (M3): a pipeline that consumes per-instance data cannot
        // be drawn by the single-stream path — the instance stream would be
        // unbound. Rejected before any registry or queue state changes.
        if pipeline_inner.instance_binding.is_some() {
            return Err(GraphicsError::InvalidDraw {
                message: "pipeline requires instances — it declares an Instance-rate vertex \
                          binding; use draw_instanced"
                    .into(),
            });
        }
        let zunesha_buffer = &buffer_inner.buffer;
        // Retain: the pending recording references this buffer — a public
        // drop before completion must retire into the graveyard, and a
        // poisoned (unconfirmable) frame must LEAK it (round 9, P1).
        // Lock order: render (held) → retention — never reversed.
        self.buffer_retention
            .lock()
            .expect("buffer retention lock")
            .bound
            .insert(vertices.raw as usize);
        self.buffer_retention
            .lock()
            .expect("buffer retention lock")
            .bound_pipelines
            .insert(pipeline.raw as usize);
        let vertex_buffer = self.zunesha_device.raw_buffer(zunesha_buffer);

        let render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;
        if !matches!(render.phase, RenderPhase::Open(i) if i == frame_index) {
            return Err(GraphicsError::InvalidDraw {
                message: format!(
                    "frame {frame_index} is not the frame being recorded ({:?})",
                    render.phase
                ),
            });
        }

        unsafe {
            self.device.cmd_bind_pipeline(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.pipeline,
            );
            // Bind at the pipeline's declared Vertex-rate binding index
            // (list position); index 0 is the historical single-binding
            // case and the no-vertex-input default.
            self.device.cmd_bind_vertex_buffers(
                render.cmd,
                pipeline_inner.vertex_binding.unwrap_or(0),
                std::slice::from_ref(&vertex_buffer),
                &[0],
            );
            self.device.cmd_draw(render.cmd, vertex_count, 1, 0, 0);
        }
        Ok(())
    }

    /// Record a non-indexed instanced draw into `frame` (M3).
    ///
    /// `vertices` is bound at the pipeline's Vertex-rate binding and
    /// `instances` at its Instance-rate binding, then
    /// `vkCmdDraw(vertex_count, instance_count, 0, 0)` is recorded.
    ///
    /// Retention (rounds 9–10 apply verbatim): BOTH buffers and the
    /// pipeline register in the retention registry, and BOTH buffers get
    /// the `Arc::ptr_eq` owner validation — an instance buffer dropped
    /// mid-recording retires to the graveyard exactly like a vertex
    /// buffer. No new queue-op site: this records, it never submits.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_instanced(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        instances: &GpuBuffer,
        vertex_count: u32,
        instance_count: u32,
    ) -> Result<()> {
        let Some(frame_index) = frame.peek_index() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            });
        };
        let pipeline_inner =
            // Safety: `raw` was produced by `Box::into_raw::<VulkanPipelineInner>`
            // in `compile_render_pipeline` and is still valid.
            unsafe { &*(pipeline.raw as *const VulkanPipelineInner) };
        // Safety: `raw` was produced by `Box::into_raw<GpuBufferInner>` in
        // `create_buffer` / `import_zunesha_buffer` and is still valid.
        let vertex_inner = unsafe { &*(vertices.raw as *const GpuBufferInner) };
        let instance_inner = unsafe { &*(instances.raw as *const GpuBufferInner) };
        // Owner validation (round 10, P1) for BOTH buffers: a destructor
        // consults the registry baked into its inner (the OWNER's) — a
        // foreign handle would register here but never be retained for THIS
        // recording. Rejected, mirroring the single-buffer paths.
        if !Arc::ptr_eq(&vertex_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "vertex buffer belongs to a different backend".into(),
            });
        }
        if !Arc::ptr_eq(&instance_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "instance buffer belongs to a different backend".into(),
            });
        }
        match &pipeline_inner.retention {
            Some(r) if Arc::ptr_eq(r, &self.buffer_retention) => {}
            _ => {
                return Err(GraphicsError::InvalidDraw {
                    message: "pipeline belongs to a different backend".into(),
                });
            }
        }
        // Draw arity (M3): an instanced draw needs an Instance-rate binding
        // to bind `instances` at, and a zero-instance draw records no work
        // (mirrors the zero-vertex refusal). Both rejected before any
        // registry or queue state changes.
        let Some(instance_binding) = pipeline_inner.instance_binding else {
            return Err(GraphicsError::InvalidDraw {
                message: "pipeline has no instance binding — draw_instanced requires an \
                          Instance-rate vertex binding in the pipeline config"
                    .into(),
            });
        };
        if instance_count == 0 {
            return Err(GraphicsError::InvalidDraw {
                message: "instance_count must be non-zero".into(),
            });
        }
        let vertex_buffer = self.zunesha_device.raw_buffer(&vertex_inner.buffer);
        let instance_buffer = self.zunesha_device.raw_buffer(&instance_inner.buffer);
        {
            // Retain: the pending recording references BOTH buffers and the
            // pipeline — a public drop before completion must retire into
            // the graveyard, and a poisoned (unconfirmable) frame must LEAK
            // them (round 9, P1). Lock order: render (held) → retention —
            // never reversed; the guard is released before the render lock
            // is taken below.
            let mut retention = self.buffer_retention.lock().expect("buffer retention lock");
            retention.bound.insert(vertices.raw as usize);
            retention.bound.insert(instances.raw as usize);
            retention.bound_pipelines.insert(pipeline.raw as usize);
        }

        let render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;
        if !matches!(render.phase, RenderPhase::Open(i) if i == frame_index) {
            return Err(GraphicsError::InvalidDraw {
                message: format!(
                    "frame {frame_index} is not the frame being recorded ({:?})",
                    render.phase
                ),
            });
        }

        unsafe {
            self.device.cmd_bind_pipeline(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.pipeline,
            );
            if let Some(index) = pipeline_inner.vertex_binding {
                self.device.cmd_bind_vertex_buffers(
                    render.cmd,
                    index,
                    std::slice::from_ref(&vertex_buffer),
                    &[0],
                );
            }
            self.device.cmd_bind_vertex_buffers(
                render.cmd,
                instance_binding,
                std::slice::from_ref(&instance_buffer),
                &[0],
            );
            self.device
                .cmd_draw(render.cmd, vertex_count, instance_count, 0, 0);
        }
        Ok(())
    }

    /// Record a textured draw call into `frame` — M1. Identical guards to
    /// [`Self::draw`]; additionally binds `texture`'s descriptor set (set 0)
    /// before the vertex bind and draw.
    pub fn draw_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        vertex_count: u32,
        texture: &Texture,
    ) -> Result<()> {
        let Some(frame_index) = frame.peek_index() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            });
        };
        let pipeline_inner =
            // Safety: `raw` was produced by `Box::into_raw::<VulkanPipelineInner>`
            // in `compile_render_pipeline` and is still valid.
            unsafe { &*(pipeline.raw as *const VulkanPipelineInner) };
        // Safety: `raw` was produced by `Box::into_raw::<zunesha::Buffer>` in
        // `create_buffer` and is still valid.
        // Safety: `raw` was produced by `Box::into_raw<GpuBufferInner>` in
        // `create_buffer` and is still valid.
        let buffer_inner = unsafe { &*(vertices.raw as *const GpuBufferInner) };
        // Owner validation (round 10, P1): a destructor consults the
        // registry baked into its inner (the OWNER's) — a foreign handle
        // would register here but never be retained for THIS recording.
        // Rejected, mirroring the texture rule.
        if !Arc::ptr_eq(&buffer_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "vertex buffer belongs to a different backend".into(),
            });
        }
        match &pipeline_inner.retention {
            Some(r) if Arc::ptr_eq(r, &self.buffer_retention) => {}
            _ => {
                return Err(GraphicsError::InvalidDraw {
                    message: "pipeline belongs to a different backend".into(),
                });
            }
        }
        // Draw arity (M3): see `draw` — an instanced pipeline cannot be
        // drawn by a single-stream path.
        if pipeline_inner.instance_binding.is_some() {
            return Err(GraphicsError::InvalidDraw {
                message: "pipeline requires instances — it declares an Instance-rate vertex \
                          binding; use draw_instanced_textured"
                    .into(),
            });
        }
        let zunesha_buffer = &buffer_inner.buffer;
        // Retain: the pending recording references this buffer — a public
        // drop before completion must retire into the graveyard, and a
        // poisoned (unconfirmable) frame must LEAK it (round 9, P1).
        // Lock order: render (held) → retention — never reversed.
        self.buffer_retention
            .lock()
            .expect("buffer retention lock")
            .bound
            .insert(vertices.raw as usize);
        self.buffer_retention
            .lock()
            .expect("buffer retention lock")
            .bound_pipelines
            .insert(pipeline.raw as usize);
        let vertex_buffer = self.zunesha_device.raw_buffer(zunesha_buffer);
        // Safety: `raw` was produced by `Box::into_raw::<VulkanTextureInner>`
        // in `create_texture` and is still valid.
        let texture_inner = unsafe { &*(texture.raw as *const VulkanTextureInner) };
        // Foreign textures are rejected (review round 4, P1): a texture
        // created by ANOTHER backend on the same device was never valid
        // here — its descriptor set was allocated against that backend's
        // set-layout object (binding a mismatched set is invalid Vulkan),
        // and its drop retention belongs to the owner's registry, so a
        // drop after this draw would destroy the recorded view.
        if !Arc::ptr_eq(&texture_inner.bindings, &self.texture_bindings) {
            return Err(GraphicsError::InvalidDraw {
                message: "texture was created by a different backend — \ncross-backend texture use is not supported; create the texture with the backend that draws it".into(),
            });
        }

        let render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;
        if !matches!(render.phase, RenderPhase::Open(i) if i == frame_index) {
            return Err(GraphicsError::InvalidDraw {
                message: format!(
                    "frame {frame_index} is not the frame being recorded ({:?})",
                    render.phase
                ),
            });
        }

        unsafe {
            // Register the texture as bound into this recording: a public
            // handle dropped before the frame completes must retire into
            // the graveyard, not destroy out from under the pending
            // recording (review round 1, P1). Cleared at the Idle drain.
            // Lock order: render (held) → bindings — never reversed.
            self.texture_bindings
                .lock()
                .expect("texture bindings lock")
                .bound
                .insert(texture.raw as usize);
            self.device.cmd_bind_pipeline(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.pipeline,
            );
            // Set 0 = the texture set (binding 0 image, binding 1 sampler).
            self.device.cmd_bind_descriptor_sets(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.layout,
                0,
                std::slice::from_ref(&texture_inner.set),
                &[],
            );
            self.device.cmd_bind_vertex_buffers(
                render.cmd,
                pipeline_inner.vertex_binding.unwrap_or(0),
                std::slice::from_ref(&vertex_buffer),
                &[0],
            );
            self.device.cmd_draw(render.cmd, vertex_count, 1, 0, 0);
        }
        Ok(())
    }

    /// Record a non-indexed instanced TEXTURED draw into `frame` (M3): the
    /// M1 texture set (set 0) plus the M3 instance binding. Identical
    /// guards to [`Self::draw_instanced`], with the texture's owner check
    /// and bound-registration from [`Self::draw_textured`].
    ///
    /// Retention covers all four objects the recording references: BOTH
    /// buffers, the pipeline, and the texture.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_instanced_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        instances: &GpuBuffer,
        vertex_count: u32,
        instance_count: u32,
        texture: &Texture,
    ) -> Result<()> {
        let Some(frame_index) = frame.peek_index() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            });
        };
        let pipeline_inner =
            // Safety: `raw` was produced by `Box::into_raw::<VulkanPipelineInner>`
            // in `compile_render_pipeline` and is still valid.
            unsafe { &*(pipeline.raw as *const VulkanPipelineInner) };
        // Safety: `raw` was produced by `Box::into_raw<GpuBufferInner>` in
        // `create_buffer` / `import_zunesha_buffer` and is still valid.
        let vertex_inner = unsafe { &*(vertices.raw as *const GpuBufferInner) };
        let instance_inner = unsafe { &*(instances.raw as *const GpuBufferInner) };
        // Owner validation (round 10, P1) for BOTH buffers.
        if !Arc::ptr_eq(&vertex_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "vertex buffer belongs to a different backend".into(),
            });
        }
        if !Arc::ptr_eq(&instance_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "instance buffer belongs to a different backend".into(),
            });
        }
        match &pipeline_inner.retention {
            Some(r) if Arc::ptr_eq(r, &self.buffer_retention) => {}
            _ => {
                return Err(GraphicsError::InvalidDraw {
                    message: "pipeline belongs to a different backend".into(),
                });
            }
        }
        // Draw arity (M3): same two rules as `draw_instanced` — an
        // Instance-rate binding is required, and zero instances record no
        // work.
        let Some(instance_binding) = pipeline_inner.instance_binding else {
            return Err(GraphicsError::InvalidDraw {
                message: "pipeline has no instance binding — draw_instanced_textured requires \
                          an Instance-rate vertex binding in the pipeline config"
                    .into(),
            });
        };
        if instance_count == 0 {
            return Err(GraphicsError::InvalidDraw {
                message: "instance_count must be non-zero".into(),
            });
        }
        let vertex_buffer = self.zunesha_device.raw_buffer(&vertex_inner.buffer);
        let instance_buffer = self.zunesha_device.raw_buffer(&instance_inner.buffer);
        {
            // Retain BOTH buffers + the pipeline (round 9, P1) — same
            // discipline as the other draw paths; guard released before the
            // render lock is taken.
            let mut retention = self.buffer_retention.lock().expect("buffer retention lock");
            retention.bound.insert(vertices.raw as usize);
            retention.bound.insert(instances.raw as usize);
            retention.bound_pipelines.insert(pipeline.raw as usize);
        }
        // Safety: `raw` was produced by `Box::into_raw::<VulkanTextureInner>`
        // in `create_texture` and is still valid.
        let texture_inner = unsafe { &*(texture.raw as *const VulkanTextureInner) };
        // Foreign textures are rejected (review round 4, P1) — see
        // `draw_textured`.
        if !Arc::ptr_eq(&texture_inner.bindings, &self.texture_bindings) {
            return Err(GraphicsError::InvalidDraw {
                message: "texture was created by a different backend — \ncross-backend texture use is not supported; create the texture with the backend that draws it".into(),
            });
        }

        let render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;
        if !matches!(render.phase, RenderPhase::Open(i) if i == frame_index) {
            return Err(GraphicsError::InvalidDraw {
                message: format!(
                    "frame {frame_index} is not the frame being recorded ({:?})",
                    render.phase
                ),
            });
        }

        unsafe {
            // Texture bound into this recording (review round 1, P1).
            // Lock order: render (held) → bindings — never reversed.
            self.texture_bindings
                .lock()
                .expect("texture bindings lock")
                .bound
                .insert(texture.raw as usize);
            self.device.cmd_bind_pipeline(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.layout,
                0,
                std::slice::from_ref(&texture_inner.set),
                &[],
            );
            if let Some(index) = pipeline_inner.vertex_binding {
                self.device.cmd_bind_vertex_buffers(
                    render.cmd,
                    index,
                    std::slice::from_ref(&vertex_buffer),
                    &[0],
                );
            }
            self.device.cmd_bind_vertex_buffers(
                render.cmd,
                instance_binding,
                std::slice::from_ref(&instance_buffer),
                &[0],
            );
            self.device
                .cmd_draw(render.cmd, vertex_count, instance_count, 0, 0);
        }
        Ok(())
    }

    /// Record an INDEXED draw call into `frame` (M3′, the M3 follow-on).
    ///
    /// `indices` is bound with `vkCmdBindIndexBuffer` at `index.offset`/
    /// `index.ty`, then `vkCmdDrawIndexed(index.count, 1, 0, 0, 0)` is
    /// recorded — the index count IS the draw count, so there is no
    /// `vertex_count`.
    ///
    /// Guards mirror [`Self::draw`] (owner validation, draw arity) and add
    /// `validate_index_range`; all of them run BEFORE any Vulkan command, so
    /// a bad range records nothing. Retention: BOTH buffers and the pipeline
    /// register in the retention registry — an index buffer dropped mid-
    /// recording retires to the graveyard exactly like a vertex buffer.
    pub fn draw_indexed(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
    ) -> Result<()> {
        let Some(frame_index) = frame.peek_index() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            });
        };
        let pipeline_inner =
            // Safety: `raw` was produced by `Box::into_raw::<VulkanPipelineInner>`
            // in `compile_render_pipeline` and is still valid.
            unsafe { &*(pipeline.raw as *const VulkanPipelineInner) };
        // Safety: `raw` was produced by `Box::into_raw<GpuBufferInner>` in
        // `create_buffer` / `import_zunesha_buffer` and is still valid.
        let vertex_inner = unsafe { &*(vertices.raw as *const GpuBufferInner) };
        let index_inner = unsafe { &*(indices.raw as *const GpuBufferInner) };
        // Owner validation (round 10, P1) for BOTH buffers: a destructor
        // consults the registry baked into its inner (the OWNER's) — a
        // foreign handle would register here but never be retained for THIS
        // recording.
        if !Arc::ptr_eq(&vertex_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "vertex buffer belongs to a different backend".into(),
            });
        }
        if !Arc::ptr_eq(&index_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "index buffer belongs to a different backend".into(),
            });
        }
        match &pipeline_inner.retention {
            Some(r) if Arc::ptr_eq(r, &self.buffer_retention) => {}
            _ => {
                return Err(GraphicsError::InvalidDraw {
                    message: "pipeline belongs to a different backend".into(),
                });
            }
        }
        // Draw arity (M3): a pipeline that consumes per-instance data cannot
        // be drawn by the single-stream path — the instance stream would be
        // unbound.
        if pipeline_inner.instance_binding.is_some() {
            return Err(GraphicsError::InvalidDraw {
                message: "pipeline requires instances — it declares an Instance-rate vertex \
                          binding; use draw_indexed_instanced"
                    .into(),
            });
        }
        // Index-range guards (M3′): misalignment / overrun / zero count are
        // refused here, before ANY Vulkan command is recorded.
        validate_index_range(indices, index)?;
        let vertex_buffer = self.zunesha_device.raw_buffer(&vertex_inner.buffer);
        let index_buffer = self.zunesha_device.raw_buffer(&index_inner.buffer);
        {
            // Retain: the pending recording references BOTH buffers and the
            // pipeline — a public drop before completion must retire into the
            // graveyard, and a poisoned (unconfirmable) frame must LEAK them
            // (round 9, P1). Lock order: render (held) → retention — never
            // reversed; the guard is released before the render lock below.
            let mut retention = self.buffer_retention.lock().expect("buffer retention lock");
            retention.bound.insert(vertices.raw as usize);
            retention.bound.insert(indices.raw as usize);
            retention.bound_pipelines.insert(pipeline.raw as usize);
        }

        let render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;
        if !matches!(render.phase, RenderPhase::Open(i) if i == frame_index) {
            return Err(GraphicsError::InvalidDraw {
                message: format!(
                    "frame {frame_index} is not the frame being recorded ({:?})",
                    render.phase
                ),
            });
        }

        unsafe {
            self.device.cmd_bind_pipeline(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.pipeline,
            );
            self.device.cmd_bind_vertex_buffers(
                render.cmd,
                pipeline_inner.vertex_binding.unwrap_or(0),
                std::slice::from_ref(&vertex_buffer),
                &[0],
            );
            self.device.cmd_bind_index_buffer(
                render.cmd,
                index_buffer,
                u64::from(index.offset),
                to_vk_index_type(index.ty),
            );
            self.device
                .cmd_draw_indexed(render.cmd, index.count, 1, 0, 0, 0);
        }
        Ok(())
    }

    /// Record an INDEXED textured draw into `frame` (M3′): the M1 texture set
    /// (set 0) plus the index buffer. Identical guards to
    /// [`Self::draw_indexed`], with the texture's owner check and
    /// bound-registration from [`Self::draw_textured`].
    pub fn draw_indexed_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
        texture: &Texture,
    ) -> Result<()> {
        let Some(frame_index) = frame.peek_index() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            });
        };
        let pipeline_inner =
            // Safety: `raw` was produced by `Box::into_raw::<VulkanPipelineInner>`
            // in `compile_render_pipeline` and is still valid.
            unsafe { &*(pipeline.raw as *const VulkanPipelineInner) };
        // Safety: `raw` was produced by `Box::into_raw<GpuBufferInner>` in
        // `create_buffer` / `import_zunesha_buffer` and is still valid.
        let vertex_inner = unsafe { &*(vertices.raw as *const GpuBufferInner) };
        let index_inner = unsafe { &*(indices.raw as *const GpuBufferInner) };
        // Owner validation (round 10, P1) for BOTH buffers.
        if !Arc::ptr_eq(&vertex_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "vertex buffer belongs to a different backend".into(),
            });
        }
        if !Arc::ptr_eq(&index_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "index buffer belongs to a different backend".into(),
            });
        }
        match &pipeline_inner.retention {
            Some(r) if Arc::ptr_eq(r, &self.buffer_retention) => {}
            _ => {
                return Err(GraphicsError::InvalidDraw {
                    message: "pipeline belongs to a different backend".into(),
                });
            }
        }
        // Draw arity (M3): see `draw` — an instanced pipeline cannot be
        // drawn by a single-stream path.
        if pipeline_inner.instance_binding.is_some() {
            return Err(GraphicsError::InvalidDraw {
                message: "pipeline requires instances — it declares an Instance-rate vertex \
                          binding; use draw_indexed_instanced_textured"
                    .into(),
            });
        }
        // Index-range guards (M3′): before any Vulkan command.
        validate_index_range(indices, index)?;
        // Safety: `raw` was produced by `Box::into_raw::<VulkanTextureInner>`
        // in `create_texture` and is still valid.
        let texture_inner = unsafe { &*(texture.raw as *const VulkanTextureInner) };
        // Foreign textures are rejected (review round 4, P1) — see
        // `draw_textured`. Checked BEFORE the retention inserts so a refused
        // draw changes no registry state.
        if !Arc::ptr_eq(&texture_inner.bindings, &self.texture_bindings) {
            return Err(GraphicsError::InvalidDraw {
                message: "texture was created by a different backend — \ncross-backend texture use is not supported; create the texture with the backend that draws it".into(),
            });
        }
        let vertex_buffer = self.zunesha_device.raw_buffer(&vertex_inner.buffer);
        let index_buffer = self.zunesha_device.raw_buffer(&index_inner.buffer);
        {
            // Retain BOTH buffers + the pipeline (round 9, P1) — same
            // discipline as the other draw paths.
            let mut retention = self.buffer_retention.lock().expect("buffer retention lock");
            retention.bound.insert(vertices.raw as usize);
            retention.bound.insert(indices.raw as usize);
            retention.bound_pipelines.insert(pipeline.raw as usize);
        }

        let render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;
        if !matches!(render.phase, RenderPhase::Open(i) if i == frame_index) {
            return Err(GraphicsError::InvalidDraw {
                message: format!(
                    "frame {frame_index} is not the frame being recorded ({:?})",
                    render.phase
                ),
            });
        }

        unsafe {
            // Texture bound into this recording (review round 1, P1).
            // Lock order: render (held) → bindings — never reversed.
            self.texture_bindings
                .lock()
                .expect("texture bindings lock")
                .bound
                .insert(texture.raw as usize);
            self.device.cmd_bind_pipeline(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.pipeline,
            );
            // Set 0 = the texture set (binding 0 image, binding 1 sampler).
            self.device.cmd_bind_descriptor_sets(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.layout,
                0,
                std::slice::from_ref(&texture_inner.set),
                &[],
            );
            self.device.cmd_bind_vertex_buffers(
                render.cmd,
                pipeline_inner.vertex_binding.unwrap_or(0),
                std::slice::from_ref(&vertex_buffer),
                &[0],
            );
            self.device.cmd_bind_index_buffer(
                render.cmd,
                index_buffer,
                u64::from(index.offset),
                to_vk_index_type(index.ty),
            );
            self.device
                .cmd_draw_indexed(render.cmd, index.count, 1, 0, 0, 0);
        }
        Ok(())
    }

    /// Record an INDEXED instanced draw into `frame` (M3′): the M3 instance
    /// stream plus the index buffer.
    ///
    /// Identical guards to [`Self::draw_instanced`] (an Instance-rate binding
    /// is required, zero instances is refused), plus
    /// `validate_index_range`. Retention covers BOTH streams, the index
    /// buffer, and the pipeline.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_instanced(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        instances: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
        instance_count: u32,
    ) -> Result<()> {
        let Some(frame_index) = frame.peek_index() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            });
        };
        let pipeline_inner =
            // Safety: `raw` was produced by `Box::into_raw::<VulkanPipelineInner>`
            // in `compile_render_pipeline` and is still valid.
            unsafe { &*(pipeline.raw as *const VulkanPipelineInner) };
        // Safety: `raw` was produced by `Box::into_raw<GpuBufferInner>` in
        // `create_buffer` / `import_zunesha_buffer` and is still valid.
        let vertex_inner = unsafe { &*(vertices.raw as *const GpuBufferInner) };
        let instance_inner = unsafe { &*(instances.raw as *const GpuBufferInner) };
        let index_inner = unsafe { &*(indices.raw as *const GpuBufferInner) };
        // Owner validation (round 10, P1) for all three buffers.
        if !Arc::ptr_eq(&vertex_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "vertex buffer belongs to a different backend".into(),
            });
        }
        if !Arc::ptr_eq(&instance_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "instance buffer belongs to a different backend".into(),
            });
        }
        if !Arc::ptr_eq(&index_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "index buffer belongs to a different backend".into(),
            });
        }
        match &pipeline_inner.retention {
            Some(r) if Arc::ptr_eq(r, &self.buffer_retention) => {}
            _ => {
                return Err(GraphicsError::InvalidDraw {
                    message: "pipeline belongs to a different backend".into(),
                });
            }
        }
        // Draw arity (M3): an instanced draw needs an Instance-rate binding
        // to bind `instances` at, and a zero-instance draw records no work.
        let Some(instance_binding) = pipeline_inner.instance_binding else {
            return Err(GraphicsError::InvalidDraw {
                message: "pipeline has no instance binding — draw_indexed_instanced requires an \
                          Instance-rate vertex binding in the pipeline config"
                    .into(),
            });
        };
        if instance_count == 0 {
            return Err(GraphicsError::InvalidDraw {
                message: "instance_count must be non-zero".into(),
            });
        }
        // Index-range guards (M3′): before any Vulkan command.
        validate_index_range(indices, index)?;
        let vertex_buffer = self.zunesha_device.raw_buffer(&vertex_inner.buffer);
        let instance_buffer = self.zunesha_device.raw_buffer(&instance_inner.buffer);
        let index_buffer = self.zunesha_device.raw_buffer(&index_inner.buffer);
        {
            // Retain ALL THREE buffers + the pipeline (round 9, P1).
            let mut retention = self.buffer_retention.lock().expect("buffer retention lock");
            retention.bound.insert(vertices.raw as usize);
            retention.bound.insert(instances.raw as usize);
            retention.bound.insert(indices.raw as usize);
            retention.bound_pipelines.insert(pipeline.raw as usize);
        }

        let render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;
        if !matches!(render.phase, RenderPhase::Open(i) if i == frame_index) {
            return Err(GraphicsError::InvalidDraw {
                message: format!(
                    "frame {frame_index} is not the frame being recorded ({:?})",
                    render.phase
                ),
            });
        }

        unsafe {
            self.device.cmd_bind_pipeline(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.pipeline,
            );
            if let Some(binding) = pipeline_inner.vertex_binding {
                self.device.cmd_bind_vertex_buffers(
                    render.cmd,
                    binding,
                    std::slice::from_ref(&vertex_buffer),
                    &[0],
                );
            }
            self.device.cmd_bind_vertex_buffers(
                render.cmd,
                instance_binding,
                std::slice::from_ref(&instance_buffer),
                &[0],
            );
            self.device.cmd_bind_index_buffer(
                render.cmd,
                index_buffer,
                u64::from(index.offset),
                to_vk_index_type(index.ty),
            );
            self.device
                .cmd_draw_indexed(render.cmd, index.count, instance_count, 0, 0, 0);
        }
        Ok(())
    }

    /// Record an INDEXED instanced TEXTURED draw into `frame` (M3′) — the
    /// complete surface: instance stream + index buffer + the M1 texture set.
    ///
    /// Guards: [`Self::draw_indexed_instanced`]'s arity and index-range rules
    /// plus [`Self::draw_textured`]'s texture owner check. Retention covers all
    /// three buffers, the pipeline, and the texture.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_instanced_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        instances: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
        instance_count: u32,
        texture: &Texture,
    ) -> Result<()> {
        let Some(frame_index) = frame.peek_index() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            });
        };
        let pipeline_inner =
            // Safety: `raw` was produced by `Box::into_raw::<VulkanPipelineInner>`
            // in `compile_render_pipeline` and is still valid.
            unsafe { &*(pipeline.raw as *const VulkanPipelineInner) };
        // Safety: `raw` was produced by `Box::into_raw<GpuBufferInner>` in
        // `create_buffer` / `import_zunesha_buffer` and is still valid.
        let vertex_inner = unsafe { &*(vertices.raw as *const GpuBufferInner) };
        let instance_inner = unsafe { &*(instances.raw as *const GpuBufferInner) };
        let index_inner = unsafe { &*(indices.raw as *const GpuBufferInner) };
        // Owner validation (round 10, P1) for all three buffers.
        if !Arc::ptr_eq(&vertex_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "vertex buffer belongs to a different backend".into(),
            });
        }
        if !Arc::ptr_eq(&instance_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "instance buffer belongs to a different backend".into(),
            });
        }
        if !Arc::ptr_eq(&index_inner.retention, &self.buffer_retention) {
            return Err(GraphicsError::InvalidDraw {
                message: "index buffer belongs to a different backend".into(),
            });
        }
        match &pipeline_inner.retention {
            Some(r) if Arc::ptr_eq(r, &self.buffer_retention) => {}
            _ => {
                return Err(GraphicsError::InvalidDraw {
                    message: "pipeline belongs to a different backend".into(),
                });
            }
        }
        // Draw arity (M3): same two rules as `draw_instanced`.
        let Some(instance_binding) = pipeline_inner.instance_binding else {
            return Err(GraphicsError::InvalidDraw {
                message: "pipeline has no instance binding — draw_indexed_instanced_textured \
                          requires an Instance-rate vertex binding in the pipeline config"
                    .into(),
            });
        };
        if instance_count == 0 {
            return Err(GraphicsError::InvalidDraw {
                message: "instance_count must be non-zero".into(),
            });
        }
        // Index-range guards (M3′): before any Vulkan command.
        validate_index_range(indices, index)?;
        // Safety: `raw` was produced by `Box::into_raw::<VulkanTextureInner>`
        // in `create_texture` and is still valid.
        let texture_inner = unsafe { &*(texture.raw as *const VulkanTextureInner) };
        // Foreign textures are rejected (review round 4, P1) — see
        // `draw_textured`; checked before the retention inserts.
        if !Arc::ptr_eq(&texture_inner.bindings, &self.texture_bindings) {
            return Err(GraphicsError::InvalidDraw {
                message: "texture was created by a different backend — \ncross-backend texture use is not supported; create the texture with the backend that draws it".into(),
            });
        }
        let vertex_buffer = self.zunesha_device.raw_buffer(&vertex_inner.buffer);
        let instance_buffer = self.zunesha_device.raw_buffer(&instance_inner.buffer);
        let index_buffer = self.zunesha_device.raw_buffer(&index_inner.buffer);
        {
            // Retain ALL THREE buffers + the pipeline (round 9, P1).
            let mut retention = self.buffer_retention.lock().expect("buffer retention lock");
            retention.bound.insert(vertices.raw as usize);
            retention.bound.insert(instances.raw as usize);
            retention.bound.insert(indices.raw as usize);
            retention.bound_pipelines.insert(pipeline.raw as usize);
        }

        let render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;
        if !matches!(render.phase, RenderPhase::Open(i) if i == frame_index) {
            return Err(GraphicsError::InvalidDraw {
                message: format!(
                    "frame {frame_index} is not the frame being recorded ({:?})",
                    render.phase
                ),
            });
        }

        unsafe {
            // Texture bound into this recording (review round 1, P1).
            // Lock order: render (held) → bindings — never reversed.
            self.texture_bindings
                .lock()
                .expect("texture bindings lock")
                .bound
                .insert(texture.raw as usize);
            self.device.cmd_bind_pipeline(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                render.cmd,
                vk::PipelineBindPoint::GRAPHICS,
                pipeline_inner.layout,
                0,
                std::slice::from_ref(&texture_inner.set),
                &[],
            );
            if let Some(binding) = pipeline_inner.vertex_binding {
                self.device.cmd_bind_vertex_buffers(
                    render.cmd,
                    binding,
                    std::slice::from_ref(&vertex_buffer),
                    &[0],
                );
            }
            self.device.cmd_bind_vertex_buffers(
                render.cmd,
                instance_binding,
                std::slice::from_ref(&instance_buffer),
                &[0],
            );
            self.device.cmd_bind_index_buffer(
                render.cmd,
                index_buffer,
                u64::from(index.offset),
                to_vk_index_type(index.ty),
            );
            self.device
                .cmd_draw_indexed(render.cmd, index.count, instance_count, 0, 0, 0);
        }
        Ok(())
    }

    /// The present semaphore for `index`'s swapchain image.
    ///
    /// NOT a queue operation and not a lock: it only indexes the per-image
    /// array (the CALLER-LOCKS contract forbids self-locking helpers, not pure
    /// lookups). The array is one-per-image by construction, and `index` comes
    /// from an acquire, so the error arm here is a defence-in-depth
    /// invariant check rather than an expected path.
    fn present_semaphore(&self, index: u32) -> std::result::Result<&vk::Semaphore, GraphicsError> {
        self.render_finished
            .get(index as usize)
            .ok_or_else(|| GraphicsError::InvalidDraw {
                message: format!(
                    "image index {index} has no present semaphore ({} swapchain images)",
                    self.render_finished.len()
                ),
            })
    }

    /// Finish, submit, and display `frame`, then block until it is safe to
    /// acquire the next frame.
    ///
    /// Ends the render pass and command buffer, submits on the graphics queue
    /// (waiting the acquire semaphore, signalling the present semaphore and
    /// the frame fence), presents, and waits the fence — the synchronous
    /// present contract documented on the trait.
    pub fn present(&self, mut frame: Frame) -> Result<()> {
        let index = frame
            .take_index()
            .ok_or_else(|| GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            })?;
        let mut render = self.render.lock().expect("render state lock");
        Self::check_not_broken(&render)?;
        // Present submits and presents — cross-backend queue serialization
        // (round 5 P1). CALLER-LOCKS CONTRACT: ONE whole-body guard covers the
        // submit/present/wait section, the post-present arms, AND the
        // error arm's semaphore-drain submission (round 13 consolidation —
        // rounds 10–12's narrowing/self-locking alternation is gone).
        let _queue = queue_guard();
        let (present_result, submitted) = self.present_locked(&mut render, index)?;

        // OUT_OF_DATE and SURFACE_LOST release the image (the engine
        // consumes it despite the error) — Idle is correct and the caller
        // must recreate. Any other present error was NOT enqueued: the image
        // is still ours, so commit Flushed (submit done, present pending)
        // after draining the stranded render_finished signal — the next
        // acquire's recovery presents it back instead of silently losing it
        // from the pool (rounds 8–9, P1).
        match present_result {
            Ok(_) => {
                render.phase = RenderPhase::Idle;
                self.drain_texture_bindings();
                self.drain_buffer_retention();
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR | vk::Result::ERROR_SURFACE_LOST_KHR) => {
                render.phase = RenderPhase::Idle;
                self.drain_texture_bindings();
                self.drain_buffer_retention();
            }
            Err(e) => {
                // Drain ONLY when this invocation signaled this image's
                // present semaphore (Record/Ended paths): a Flushed-entry
                // present (readback flush already ran) never signaled it —
                // waiting there is an unsignaled-semaphore wait (VUID 03238)
                // that hangs forever (round 10, P1).
                if submitted {
                    // The submit that would have waited render_finished[index]
                    // already ran and signaled it; the failed present never
                    // consumes it. A later submit for THIS image would signal
                    // the STILL-signaled semaphore — VUID 00067 as a permanent
                    // strand, not the back-to-back latency race (round 9, P1).
                    // Per-image semaphores bound the strand to one image's
                    // cycle (no other image can re-signal it), but they do not
                    // remove it: the image comes back to the pool when the
                    // next acquire recovers it, and its next submit would
                    // re-signal a stopped semaphore. So the drain stays —
                    // indexed to this image, which is the only semaphore this
                    // frame is allowed to have signaled. The fence has been
                    // waited, so the signal is complete: an empty submission
                    // waiting on it drains deterministically.
                    // The drain SUBMITS — covered by present's whole-body
                    // guard (round 13 consolidation; the round-12 site was
                    // bare after round 10's narrowing). The poison call in
                    // the error path below runs under the same guard —
                    // queue→retention, the established order.
                    let render_finished = self.present_semaphore(index)?;
                    unsafe {
                        let wait_stages = [vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT];
                        let drain = vk::SubmitInfo::default()
                            .wait_semaphores(std::slice::from_ref(render_finished))
                            .wait_dst_stage_mask(&wait_stages);
                        let drained = self
                            .device
                            .reset_fences(std::slice::from_ref(&render.fence))
                            .and_then(|()| {
                                self.device.queue_submit(
                                    self.graphics_queue,
                                    std::slice::from_ref(&drain),
                                    render.fence,
                                )
                            })
                            .and_then(|()| {
                                self.device.wait_for_fences(
                                    std::slice::from_ref(&render.fence),
                                    true,
                                    u64::MAX,
                                )
                            });
                        if let Err(drain_err) = drained {
                            // The fence may be stranded (reset without a
                            // completing submit) — poison per the round-6
                            // discipline and surface both errors.
                            render.broken = true;
                            self.poison_buffer_retention();
                            return Err(GraphicsError::PresentFailed {
                                message: format!(
                                    "vkQueuePresentKHR: {e}; render_finished drain: {drain_err}"
                                ),
                            });
                        }
                    }
                } // submitted
                render.phase = RenderPhase::Flushed(index);
            }
        }
        present_result
            .map(|_| ())
            .map_err(|e| GraphicsError::PresentFailed {
                message: format!("vkQueuePresentKHR: {e}"),
            })
    }

    /// Read the current frame's pixels back to host memory.
    ///
    /// Verification / screenshot path: flushes the pending recording (the
    /// frame loop submits at [`VulkanBackend::present`], so the rendering is
    /// not yet on the GPU), fence-waits it, then barriers the image to a
    /// transfer layout, copies to a Zunesha staging buffer, and reads it
    /// back. Returns tightly packed `w*h*4` bytes, row-major, in the
    /// swapchain format's channel order (B8G8R8A8 under the preferred UNORM
    /// format).
    ///
    /// Call between [`VulkanBackend::draw`] and
    /// [`VulkanBackend::present`] — **before** presenting. The Vulkan spec
    /// does not guarantee a presented image's contents survive the
    /// presentation operation (the WSI may composite or clobber it), and at
    /// least one current Mesa headless-WSI build rewrites the background as
    /// converted float data — verification must read the rendered image,
    /// not the presented one (ADR 0002). Repeatable: a second call on the
    /// same un-presented frame reads stable contents without re-submitting.
    pub fn read_pixels(&self, frame: &Frame) -> Result<Vec<u8>> {
        let Some(index) = frame.peek_index() else {
            return Err(GraphicsError::InvalidDraw {
                message: "frame has no acquired image (already presented?)".into(),
            });
        };
        // Surfaces without TRANSFER_SRC support got COLOR_ATTACHMENT-only
        // swapchain images — the transfer below would be invalid usage.
        // Refuse instead (review round 2, P1).
        if !self.readback_supported {
            return Err(GraphicsError::Internal(
                "surface does not support TRANSFER_SRC usage on swapchain images; \
                 readback unavailable"
                    .into(),
            ));
        }
        {
            let mut render = self.render.lock().expect("render state lock");
            Self::check_not_broken(&render)?;
            match render.phase {
                RenderPhase::Open(i) if i == index => {
                    // Flush the recording: end the pass, submit (consuming the
                    // acquire semaphore), wait the fence. The image contents
                    // are then stable on the host timeline.
                    // Safety: command buffer is in recording state; fence is
                    // signalled (reset immediately before the submit that
                    // signals it).
                    unsafe {
                        self.device.cmd_end_render_pass(render.cmd);
                        let end = self.device.end_command_buffer(render.cmd);
                        if let Err(e) = end {
                            // The recording is INVALID — it cannot be ended,
                            // submitted, or extended. Reset it away and
                            // commit Acquired (image owned, semaphore
                            // unconsumed): a same-frame retry is rejected,
                            // and recovery presents the image back (round 8,
                            // P1).
                            let _ = self.device.reset_command_buffer(
                                render.cmd,
                                vk::CommandBufferResetFlags::empty(),
                            );
                            render.phase = RenderPhase::Acquired(index);
                            return Err(GraphicsError::Internal(format!("readback end: {e}")));
                        }
                    }
                    // Commit the ended-recording state BEFORE the fallible
                    // fence reset: a failure there must leave a phase the
                    // retry can resume from — re-ending an ended buffer is
                    // invalid usage (round 7, P1).
                    render.phase = RenderPhase::Flushing(index);
                    self.finish_flush(&mut render)?;
                }
                // A flush was interrupted after the recording ended — resume
                // at the submission; the buffer must not be ended twice
                // (round 7, P1).
                RenderPhase::Flushing(i) if i == index => {
                    self.finish_flush(&mut render)?;
                }
                // Already flushed (repeat verification read) — contents stable.
                RenderPhase::Flushed(i) if i == index => {}
                ref other => {
                    return Err(GraphicsError::InvalidDraw {
                        message: format!("frame {index} is not the current frame ({other:?})"),
                    });
                }
            }
        }

        let Some(&image) = self.images.get(index as usize) else {
            return Err(GraphicsError::InvalidDraw {
                message: format!("image index {index} out of range"),
            });
        };
        let width = self.extent.width;
        let height = self.extent.height;
        let size = (width as usize) * (height as usize) * 4;

        // Staging via Zunesha (host-visible path), read via Zunesha. BOTH
        // zunesha calls submit to the shared queue — the ALLOCATION
        // too (device-local staging upload), which round 7 caught racing
        // concurrent uploads — so both run under the QUEUE_LOCK
        // (create_buffer's own internal lock covers only its own path).
        // The staging lives in a `QueueLockedStaging` so its teardown —
        // including error unwinding — also joins the protocol (round 8,
        // P1); the recursion rule (see that type) forbids `?` unwinding
        // it through a queue-guard scope, hence the result-capturing
        // blocks below.
        let (staging, staging_vk) = {
            let _queue = queue_guard();
            let staging = self
                .zunesha_device
                .create_buffer(&vec![0u8; size])
                .map_err(|e| GraphicsError::BufferCreationFailed {
                    message: format!("staging: {e}"),
                })?;
            let staging_vk = self.zunesha_device.raw_buffer(&staging);
            (staging, staging_vk)
        };
        let staging = QueueLockedStaging(std::mem::ManuallyDrop::new(staging));

        // One-shot copy command buffer from the same pool.
        let cb_ci = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&cb_ci) }
            .map_err(|e| GraphicsError::Internal(format!("one-shot allocate: {e}")))?
            .first()
            .copied()
            .ok_or_else(|| GraphicsError::Internal("no one-shot command buffer".into()))?;

        let subresource = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let to_transfer = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .src_access_mask(vk::AccessFlags::MEMORY_READ)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(subresource);
        let to_present = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .new_layout(vk::ImageLayout::PRESENT_SRC_KHR)
            .src_access_mask(vk::AccessFlags::TRANSFER_READ)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(subresource);
        let copy = vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .layer_count(1),
            )
            .image_extent(vk::Extent3D {
                width,
                height,
                depth: 1,
            });

        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .begin_command_buffer(cmd, &begin)
                .map_err(|e| GraphicsError::Internal(format!("one-shot begin: {e}")))?;
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                std::slice::from_ref(&to_transfer),
            );
            self.device.cmd_copy_image_to_buffer(
                cmd,
                image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging_vk,
                std::slice::from_ref(&copy),
            );
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                std::slice::from_ref(&to_present),
            );
            self.device
                .end_command_buffer(cmd)
                .map_err(|e| GraphicsError::Internal(format!("one-shot end: {e}")))?;
            // Capture results INSIDE the queue-guard scope; the `?` comes
            // after release — unwinding the staging buffer (whose drop
            // takes the same lock) through the held guard would deadlock
            // (round 8, P1 recursion rule).
            let oneshot: std::result::Result<(), String> = {
                let _queue = queue_guard();
                let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
                self.device
                    .queue_submit(
                        self.graphics_queue,
                        std::slice::from_ref(&submit),
                        vk::Fence::null(),
                    )
                    .map_err(|e| format!("one-shot submit: {e}"))
                    .and_then(|()| {
                        self.device
                            .queue_wait_idle(self.graphics_queue)
                            .map_err(|e| format!("one-shot wait: {e}"))
                    })
            };
            if let Err(e) = oneshot {
                // The one-shot SUBMISSION is pending on the queue (the
                // submit succeeded; only the wait failed): destroying the
                // staging now is use-after-free (VUID 00922 — destroying a
                // buffer with in-flight GPU work referencing it). LEAK it
                // deliberately with a stderr note — the Zunesha 0.1.2
                // `unconfirmed_submission` discipline, applied to
                // Goldenweek's readback staging (review round 8, P1).
                eprintln!(
                    "goldenweek: readback one-shot wait failed ({e}); leaking the staging buffer rather than destroying in-flight GPU work"
                );
                std::mem::forget(staging);
                return Err(GraphicsError::Internal(e));
            }
            self.device
                .free_command_buffers(self.command_pool, std::slice::from_ref(&cmd));
        }

        // Zunesha's readback transfer SUBMITS to the queue — same
        // protocol as every other queue user (review round 6, P1). Result
        // captured inside the guard; the `?` and the staging's (locked)
        // drop happen after release (round 8 recursion rule).
        let read: std::result::Result<Vec<u8>, String> = {
            let _queue = queue_guard();
            self.zunesha_device
                .read_buffer(&staging.0)
                .map_err(|e| e.to_string())
        };
        let pixels = read.map_err(|e| GraphicsError::Internal(format!("staging readback: {e}")))?;
        drop(staging); // QueueLockedStaging: teardown under the protocol
        Ok(pixels)
    }
}

// ── GraphicsBackend trait impl ────────────────────────────────────

impl crate::GraphicsBackend for VulkanBackend<'_> {
    fn compile_render_pipeline(
        &self,
        vertex_entry: &str,
        vertex_source: &str,
        fragment_entry: &str,
        fragment_source: &str,
        config: &PipelineConfig,
    ) -> Result<RenderPipeline> {
        VulkanBackend::compile_render_pipeline(
            self,
            vertex_entry,
            vertex_source,
            fragment_entry,
            fragment_source,
            config,
        )
    }

    fn create_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<GpuBuffer> {
        VulkanBackend::create_buffer(self, data)
    }

    fn import_zunesha_buffer(
        &self,
        device: &zunesha::vulkan::VulkanDevice,
        buffer: zunesha::Buffer,
    ) -> Result<GpuBuffer> {
        VulkanBackend::import_zunesha_buffer(self, device, buffer)
    }

    fn create_texture(
        &self,
        desc: &TextureDesc,
        data: &[u8],
        filter: FilterMode,
    ) -> Result<Texture> {
        VulkanBackend::create_texture(self, desc, data, filter)
    }

    fn draw_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        vertex_count: u32,
        texture: &Texture,
    ) -> Result<()> {
        VulkanBackend::draw_textured(self, frame, pipeline, vertices, vertex_count, texture)
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_instanced(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        instances: &GpuBuffer,
        vertex_count: u32,
        instance_count: u32,
    ) -> Result<()> {
        VulkanBackend::draw_instanced(
            self,
            frame,
            pipeline,
            vertices,
            instances,
            vertex_count,
            instance_count,
        )
    }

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
    ) -> Result<()> {
        VulkanBackend::draw_instanced_textured(
            self,
            frame,
            pipeline,
            vertices,
            instances,
            vertex_count,
            instance_count,
            texture,
        )
    }

    fn draw_indexed(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
    ) -> Result<()> {
        VulkanBackend::draw_indexed(self, frame, pipeline, vertices, indices, index)
    }

    fn draw_indexed_textured(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        indices: &GpuBuffer,
        index: IndexRange,
        texture: &Texture,
    ) -> Result<()> {
        VulkanBackend::draw_indexed_textured(
            self, frame, pipeline, vertices, indices, index, texture,
        )
    }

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
    ) -> Result<()> {
        VulkanBackend::draw_indexed_instanced(
            self,
            frame,
            pipeline,
            vertices,
            instances,
            indices,
            index,
            instance_count,
        )
    }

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
    ) -> Result<()> {
        VulkanBackend::draw_indexed_instanced_textured(
            self,
            frame,
            pipeline,
            vertices,
            instances,
            indices,
            index,
            instance_count,
            texture,
        )
    }
    fn acquire_frame(&self) -> Result<Frame> {
        VulkanBackend::acquire_frame(self)
    }

    fn draw(
        &self,
        frame: &mut Frame,
        pipeline: &RenderPipeline,
        vertices: &GpuBuffer,
        vertex_count: u32,
    ) -> Result<()> {
        VulkanBackend::draw(self, frame, pipeline, vertices, vertex_count)
    }

    fn present(&self, frame: Frame) -> Result<()> {
        VulkanBackend::present(self, frame)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use std::ffi::c_void;
    use zunesha::InitRequest;

    /// Test context owning the device-lifetime resources. Field order is the
    /// drop order (declaration order): the headless surface must be destroyed
    /// before the device that owns its instance.
    struct TestCtx {
        headless: HeadlessSurface,
        _entry: Entry,
        device: zunesha::vulkan::VulkanDevice,
    }

    fn rig() -> Option<TestCtx> {
        // NVIDIA's proprietary driver does not support headless-surface
        // swapchains (surface caps fail with ERROR_EXTENSION_NOT_PRESENT), so
        // headless tests pin to a driver that does — Intel (Mesa) by default,
        // overridable via GOLDENWEEK_TEST_DEVICE for other hosts.
        let hint = std::env::var("GOLDENWEEK_TEST_DEVICE").unwrap_or_else(|_| "Intel".into());
        let request = InitRequest::prefer_graphics().with_device_hint(hint);
        let device = match zunesha::vulkan::VulkanDevice::init_with(request) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping: no Vulkan device ({e})");
                return None;
            }
        };
        let entry = unsafe { Entry::load() }.expect("Entry::load");
        let instance = device.raw_instance();
        let headless =
            unsafe { HeadlessSurface::new(&entry, &instance) }.expect("headless surface");
        Some(TestCtx {
            headless,
            _entry: entry,
            device,
        })
    }

    impl TestCtx {
        /// Build a backend borrowing this context's device. The backend is a
        /// local in each test, so it drops before the context — the borrow
        /// checker verifies it.
        fn backend(&self) -> VulkanBackend<'_> {
            let surface = SurfaceHandle::VulkanSurface {
                surface: self.headless.handle().as_raw() as usize as *mut c_void,
            };
            VulkanBackend::new(&self.device, surface).expect("VulkanBackend::new")
        }
    }

    /// A flat-triangle vertex layout (vec2<f32> at location 0).
    fn flat_config() -> PipelineConfig {
        PipelineConfig {
            topology: Topology::TriangleList,
            cull_mode: CullMode::None,
            depth: None,
            blend: None,
            vertex_bindings: vec![crate::VertexBindingLayout {
                stride: 8,
                rate: crate::VertexInputRate::Vertex,
                attributes: vec![crate::VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float32x2,
                }],
            }],
        }
    }

    /// The backend constructs with a swapchain, render pass, framebuffers,
    /// and a sane extent.
    #[test]
    #[serial]
    fn backend_constructs_with_swapchain() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        assert!(
            backend.image_count() >= 2,
            "FIFO swapchain needs >= 2 images"
        );
        assert!(backend.extent().width > 0 && backend.extent().height > 0);
        println!(
            "swapchain: {} images, extent = {}x{}",
            backend.image_count(),
            backend.extent().width,
            backend.extent().height
        );
    }

    // ── Swapchain resize/recreate fixtures (increment 7) ────────────────

    /// Recreating the swapchain at a new extent keeps the render pass and
    /// previously compiled pipelines valid, and the frame loop renders +
    /// reads back at the new size.
    #[test]
    #[serial]
    fn recreate_swapchain_renders_at_new_extent() {
        let Some(ctx) = rig() else { return };
        let mut backend = ctx.backend();
        let before = backend.extent();
        let format_before = backend.format();

        // Compile a pipeline BEFORE the resize — it must survive it.
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                DEPTH_VERT,
                "fs_main",
                GREEN_FRAG,
                &depth_config(None),
            )
            .expect("pipeline before recreate");
        // One full frame cycle first.
        let frame = backend.acquire_frame().expect("acquire pre-recreate");
        backend.present(frame).expect("present pre-recreate");

        backend
            .recreate_swapchain(Some((128, 128)))
            .expect("recreate_swapchain");
        let after = backend.extent();
        assert_eq!(
            (after.width, after.height),
            (128, 128),
            "new extent honoured"
        );
        assert_eq!(backend.format(), format_before, "format preserved");
        assert!(backend.image_count() >= 2, "swapchain still multi-image");
        println!(
            "recreated swapchain: {}x{} -> {}x{}",
            before.width, before.height, after.width, after.height
        );

        // Draw + verify with the PRE-recreate pipeline at the new extent.
        let vb = backend
            .create_buffer(&[-1.0f32, -1.0, 0.0, 3.0, -1.0, 0.0, -1.0, 3.0, 0.0])
            .expect("vb");
        let mut frame = backend.acquire_frame().expect("acquire post-recreate");
        backend
            .draw(&mut frame, &pipeline, &vb, 3)
            .expect("draw post-recreate");
        let pixels = backend.read_pixels(&frame).expect("read post-recreate");
        backend.present(frame).expect("present post-recreate");
        let w = after.width as usize;
        let h = after.height as usize;
        assert_eq!(pixels.len(), w * h * 4, "readback sized to the NEW extent");
        let o = (h / 2 * w + w / 2) * 4;
        let centre = [pixels[o], pixels[o + 1], pixels[o + 2], pixels[o + 3]];
        assert!(
            centre[1] == 255 && centre[0] == 0 && centre[2] == 0,
            "pre-recreate pipeline must render green at the new extent, got {centre:?}"
        );
    }

    /// Recreating after a dropped (unpresented) frame is safe — the stale
    /// recording is discarded exactly like the next acquire would, and the
    /// outstanding acquire-semaphore signal is drained.
    #[test]
    #[serial]
    fn recreate_after_dropped_frame_is_safe() {
        let Some(ctx) = rig() else { return };
        let mut backend = ctx.backend();
        let frame = backend.acquire_frame().expect("acquire");
        drop(frame); // unpresented
        backend
            .recreate_swapchain(Some((96, 96)))
            .expect("recreate after dropped frame");
        assert_eq!((backend.extent().width, backend.extent().height), (96, 96));
        let frame = backend.acquire_frame().expect("acquire after recreate");
        backend.present(frame).expect("present after recreate");
    }

    /// Repeatedly dropping unpresented frames recovers each time — every
    /// stale Open frame's acquire-semaphore signal is drained AND its image
    /// is presented back to the pool.
    #[test]
    #[serial]
    fn repeated_dropped_frames_recover() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        for _ in 0..3 {
            let frame = backend.acquire_frame().expect("acquire");
            drop(frame);
        }
        let frame = backend.acquire_frame().expect("acquire after drops");
        backend.present(frame).expect("present after drops");
    }

    /// Dropped readback-FLUSHED frames also return their images: a frame
    /// that was `read_pixels`-flushed (submission done, semaphore consumed)
    /// but never presented still owns a swapchain image — dropping
    /// `image_count()` of them must not exhaust the pool (review round 4,
    /// P1).
    #[test]
    #[serial]
    fn dropped_flushed_frames_return_to_pool() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let n = backend.image_count();
        println!("swapchain has {n} images; flushing + dropping {}", n + 2);
        for _ in 0..n + 2 {
            let frame = backend.acquire_frame().expect("acquire within pool");
            let _ = backend.read_pixels(&frame).expect("readback flush");
            drop(frame); // Flushed, never presented
        }
        let frame = backend.acquire_frame().expect("acquire beyond image_count");
        backend.present(frame).expect("present beyond image_count");
    }

    /// Dropping MORE frames than the swapchain has images must not exhaust
    /// the pool — each recovery returns its image (review round 3, P1:
    /// draining the semaphore alone left the fifth acquire on a four-image
    /// swapchain timing out).
    #[test]
    #[serial]
    fn dropped_images_return_to_pool() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let n = backend.image_count();
        println!("swapchain has {n} images; dropping {}", n + 2);
        for _ in 0..n + 2 {
            let frame = backend.acquire_frame().expect("acquire within pool");
            drop(frame);
        }
        // The pool must not be exhausted: this acquire times out (and the
        // test errors) if any drop leaked its image.
        let frame = backend.acquire_frame().expect("acquire beyond image_count");
        backend.present(frame).expect("present beyond image_count");
    }

    /// The frame lifecycle: acquire → present, repeatedly.
    #[test]
    #[serial]
    fn acquire_present_roundtrip() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        for i in 0..3 {
            let frame = backend.acquire_frame().expect("acquire_frame");
            backend.present(frame).expect("present");
            println!("frame {i} acquired + presented");
        }
    }

    /// Back-to-back present stress — the 00067 window, kept exercised.
    ///
    /// (Named `present_stress_timeline` in the plan contract before amendment
    /// r1 chose the per-image mechanism; the env var and the intent are
    /// unchanged.)
    ///
    /// `GW_PRESENT_STRESS=<N>` presents N frames in a tight acquire → present
    /// loop **without readback** (the fast path — exactly the window in which
    /// frame *n*'s present is still in flight when frame *n+1* is submitted).
    /// Self-skips when the variable is unset, so the default suite's runtime
    /// stays bounded; the layers gate runs it with an explicit N.
    ///
    /// What it exercises now: back-to-back presents cycle the swapchain's
    /// images, and each image's own `render_finished[i]` binary semaphore can
    /// only be re-signalled from image i's *next* submit — which requires
    /// re-acquiring image i, which the WSI only allows after image i's
    /// previous present was processed. N ≥ ~50 walks the whole image cycle
    /// repeatedly, which is precisely the ordering the fix relies on.
    ///
    /// History (the documented RED): with ONE binary `render_finished` for the
    /// single frame slot, this loop could re-signal the semaphore before the
    /// presentation engine consumed the previous signal
    /// (VUID-vkQueueSubmit-pSignalSemaphores-00067) — layer-observable only,
    /// flaky by nature, and the v0.1.0 accepted baseline. The one-semaphore
    /// version still passes here on this rig (the race is narrow and Mesa's
    /// headless WSI consumes quickly), so the test's value is the layer gate:
    /// on the shared-semaphore shape it is the only detector.
    #[test]
    #[serial]
    fn present_stress_per_image() {
        let Some(frames) = std::env::var("GW_PRESENT_STRESS")
            .ok()
            .and_then(|v| v.trim().parse::<u32>().ok())
            .filter(|n| *n > 0)
        else {
            eprintln!("skipping present stress: set GW_PRESENT_STRESS=<N> to run it");
            return;
        };
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        // No draws, no readback: acquire → present is the whole loop, which
        // keeps the present-vs-acquire window as tight as it gets.
        for i in 0..frames {
            let frame = backend
                .acquire_frame()
                .unwrap_or_else(|e| panic!("acquire {i}/{frames}: {e}"));
            backend
                .present(frame)
                .unwrap_or_else(|e| panic!("present {i}/{frames}: {e}"));
        }
        println!("presented {frames} back-to-back frames without readback");
    }

    /// One present semaphore per swapchain image, and each present waits its
    /// OWN image's semaphore.
    ///
    /// `render_finished[i]` signalled by image i's submit and waited by image
    /// i's present is the whole 00067 argument: the semaphore can only be
    /// re-signalled when image i comes back around, and image i only comes
    /// back after its previous present was processed. A single shared
    /// semaphore (the pre-fix shape) is what let two presents in flight
    /// target the same pending signal — so the array's *arity* is the
    /// invariant this test pins, cheaply and without needing layers.
    #[test]
    #[serial]
    fn present_semaphores_are_per_image() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let images = backend.image_count() as usize;
        assert_eq!(
            backend.render_finished.len(),
            images,
            "one present semaphore per swapchain image"
        );
        // Distinct handles: image i's semaphore must not be shared with any
        // other image.
        let mut seen = std::collections::HashSet::new();
        for &sem in &backend.render_finished {
            assert!(
                seen.insert(sem.as_raw()),
                "render_finished entries must be distinct semaphores"
            );
        }
        // Walk more frames than there are images so the loop cycles the
        // whole array (each present waits its own image's semaphore).
        let mut indices = Vec::new();
        for i in 0..(images + 2) {
            let frame = backend.acquire_frame().expect("acquire");
            indices.push(frame.peek_index().expect("frame index"));
            backend.present(frame).expect("present");
            println!("frame {i} presented via render_finished[{:?}]", indices[i]);
        }
        let distinct: std::collections::HashSet<u32> = indices.iter().copied().collect();
        assert!(
            distinct.len() >= 2,
            "expected the loop to cycle images, saw {indices:?}"
        );
    }

    /// Recreating the swapchain rebuilds the per-image present semaphores: the
    /// old array dies with the old images and the new one matches the new
    /// image count, with the frame loop still presenting cleanly afterwards.
    #[test]
    #[serial]
    fn recreate_rebuilds_present_semaphores() {
        let Some(ctx) = rig() else { return };
        let mut backend = ctx.backend();
        let before: Vec<u64> = backend.render_finished.iter().map(|s| s.as_raw()).collect();
        backend
            .recreate_swapchain(Some((96, 96)))
            .expect("recreate_swapchain");
        let after: Vec<u64> = backend.render_finished.iter().map(|s| s.as_raw()).collect();
        assert_eq!(
            after.len(),
            backend.image_count() as usize,
            "one present semaphore per NEW swapchain image"
        );
        assert_eq!(
            after.len(),
            before.len(),
            "same count policy, fresh handles"
        );
        // Fresh handles: the pre-recreate array was destroyed with the old
        // swapchain's images (a reused handle would be a double-own).
        assert!(
            after.iter().all(|h| !before.contains(h)),
            "per-image semaphores must be rebuilt, not reused across swapchains"
        );
        for _ in 0..(backend.image_count() + 1) {
            let frame = backend.acquire_frame().expect("acquire after recreate");
            backend.present(frame).expect("present after recreate");
        }
    }

    /// Dropping an unpresented frame is well-defined: the next acquire works.
    #[test]
    #[serial]
    fn dropping_unpresented_frame_is_safe() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let frame = backend.acquire_frame().expect("acquire_frame");
        drop(frame); // not presented
        let frame = backend.acquire_frame().expect("acquire after drop");
        backend.present(frame).expect("present after drop");
    }

    /// A simple flat-triangle pipeline compiles from WGSL via naga.
    #[test]
    #[serial]
    fn pipeline_compiles_from_flat_triangle_shaders() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &flat_config(),
            )
            .expect("compile_render_pipeline");
        drop(pipeline);
        println!("flat-triangle pipeline compiled + dropped cleanly");
    }

    /// Malformed WGSL is rejected as a vertex CompileFailed with source
    /// location context.
    #[test]
    #[serial]
    fn bad_wgsl_is_rejected_with_stage_context() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let err = backend
            .compile_render_pipeline(
                "vs_main",
                "this is not wgsl at all",
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &PipelineConfig::default(),
            )
            .expect_err("bad source must fail");
        match err {
            GraphicsError::CompileFailed { stage, entry, .. } => {
                assert_eq!(stage, "vertex");
                assert_eq!(entry, "vs_main");
            }
            other => panic!("expected CompileFailed, got {other:?}"),
        }
    }

    /// A missing entry point is caught by naga (PipelineOptions), not the
    /// driver.
    #[test]
    #[serial]
    fn missing_entry_point_is_rejected() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let err = backend
            .compile_render_pipeline(
                "no_such_entry",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &PipelineConfig::default(),
            )
            .expect_err("missing entry must fail");
        assert!(matches!(err, GraphicsError::CompileFailed { .. }));
    }

    /// The complete path: draw a flat triangle, present, and read the pixels
    /// back — proving the triangle actually rendered over the clear color.
    ///
    /// The fragment shader is magenta (1,0,1) and the clear is (0.1,0.1,0.1) —
    /// both channel-order symmetric, so the assertions hold under either
    /// B8G8R8A8 or R8G8B8A8 packing.
    #[test]
    #[serial]
    fn draw_renders_triangle_verified_by_readback() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &flat_config(),
            )
            .expect("pipeline");
        // Triangle spanning much of the viewport in NDC.
        let vertices: [f32; 6] = [-0.5, -0.5, 0.5, -0.5, 0.0, 0.5];
        let vb = backend.create_buffer(&vertices).expect("vertex buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        let _index = frame.peek_index().expect("frame index");
        backend.draw(&mut frame, &pipeline, &vb, 3).expect("draw");
        // Verification reads AFTER the render completes but BEFORE present —
        // presented-image contents are not guaranteed to survive the WSI's
        // presentation (spec) and current Mesa headless WSI mutates them
        // (ADR 0002). `read_pixels` flushes the pending recording itself.
        let pixels = backend
            .read_pixels(&frame)
            .expect("read_pixels pre-present");
        let pixels_twice = backend
            .read_pixels(&frame)
            .expect("read_pixels is idempotent");
        assert_eq!(
            pixels, pixels_twice,
            "second read of an unflushed-but-flushed frame"
        );
        backend.present(frame).expect("present after readback");
        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        assert_eq!(pixels.len(), w * h * 4, "tightly packed w*h*4 bytes");

        let px = |x: usize, y: usize| -> [u8; 4] {
            let o = (y * w + x) * 4;
            [pixels[o], pixels[o + 1], pixels[o + 2], pixels[o + 3]]
        };
        // Inside the triangle (its centroid projects slightly below centre).
        let inside = px(w / 2, h * 7 / 12);
        // A corner far outside the triangle.
        let outside = px(8, 8);
        println!("inside pixel = {inside:?}, outside pixel = {outside:?}");

        // Magenta: (255, 0, 255, 255) — R==B==255, G==0 regardless of channel
        // order. Clear: 0.1 → ~26 for every channel.
        assert!(
            inside[0] == 255 && inside[2] == 255 && inside[1] == 0,
            "inside pixel should be magenta, got {inside:?}"
        );
        assert!(
            outside[0] == outside[1] && outside[1] == outside[2] && (24..=28).contains(&outside[0]),
            "outside pixel should be the 0.1 gray clear, got {outside:?}"
        );

        // Not every pixel is the clear color → something was drawn.
        let magenta_count = pixels
            .chunks_exact(4)
            .filter(|c| c[0] == 255 && c[1] == 0 && c[2] == 255)
            .count();
        println!("magenta pixels: {magenta_count} / {}", w * h);
        assert!(
            magenta_count > 0 && magenta_count < w * h,
            "triangle covers part of the image"
        );
    }

    // ── Depth + blend fixtures (increment 6) ───────────────────────────

    /// Full-frame triangle with per-vertex z — clip-space (x, y, z).
    const DEPTH_VERT: &str = r#"
struct VOut { @builtin(position) pos: vec4<f32> };

@vertex
fn vs_main(@location(0) p: vec3<f32>) -> VOut {
    return VOut(vec4<f32>(p, 1.0));
}
"#;

    /// Solid green fragment.
    const GREEN_FRAG: &str = r#"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(0.0, 1.0, 0.0, 1.0);
}
"#;

    /// Solid red fragment.
    const RED_FRAG: &str = r#"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

    /// Semi-transparent magenta fragment (alpha 0.5) — for blending.
    const HALF_ALPHA_MAGENTA_FRAG: &str = r#"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 1.0, 0.5);
}
"#;

    /// A vec3 (x, y, z) vertex layout for the depth fixtures.
    fn depth_config(depth: Option<crate::DepthState>) -> PipelineConfig {
        PipelineConfig {
            topology: Topology::TriangleList,
            cull_mode: CullMode::None,
            vertex_bindings: vec![crate::VertexBindingLayout {
                stride: 12,
                rate: crate::VertexInputRate::Vertex,
                attributes: vec![crate::VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float32x3,
                }],
            }],
            depth,
            blend: None,
        }
    }

    /// Depth test: the NEAR triangle survives being drawn FIRST — the far
    /// triangle drawn second fails the depth test instead of overwriting it.
    /// A depth-disabled control frame in the same test re-runs the identical
    /// draw order and asserts painter's order (far red wins), proving the
    /// enabled assertion discriminates depth from plain overdraw.
    #[test]
    #[serial]
    fn depth_test_rejects_far_overdraw() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();

        let near = backend
            .compile_render_pipeline(
                "vs_main",
                DEPTH_VERT,
                "fs_main",
                GREEN_FRAG,
                &depth_config(Some(crate::DepthState::default())),
            )
            .expect("near pipeline");
        let far = backend
            .compile_render_pipeline(
                "vs_main",
                DEPTH_VERT,
                "fs_main",
                RED_FRAG,
                &depth_config(Some(crate::DepthState::default())),
            )
            .expect("far pipeline");

        // Full-frame triangles: (-1,-1) (3,-1) (-1,3) covers every pixel,
        // one at z = 0.0 (near), one at z = 0.5 (far).
        let near_vb = backend
            .create_buffer(&[-1.0f32, -1.0, 0.0, 3.0, -1.0, 0.0, -1.0, 3.0, 0.0])
            .expect("near vb");
        let far_vb = backend
            .create_buffer(&[-1.0f32, -1.0, 0.5, 3.0, -1.0, 0.5, -1.0, 3.0, 0.5])
            .expect("far vb");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw(&mut frame, &near, &near_vb, 3)
            .expect("draw near");
        backend
            .draw(&mut frame, &far, &far_vb, 3)
            .expect("draw far");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");

        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        let px = |x: usize, y: usize| -> [u8; 4] {
            let o = (y * w + x) * 4;
            [pixels[o], pixels[o + 1], pixels[o + 2], pixels[o + 3]]
        };
        let centre = px(w / 2, h / 2);
        println!("depth centre pixel = {centre:?}");
        // Green: R==B==0, G==255 regardless of channel order.
        assert!(
            centre[1] == 255 && centre[0] == 0 && centre[2] == 0,
            "near (green) must survive the far (red) overdraw, got {centre:?}"
        );

        // Control (same draw order, depth DISABLED): painter's order wins —
        // the far red overdraws the near green. This pins that depth-off
        // pipelines keep their historical behaviour inside the depth-capable
        // render pass and proves the enabled assertion above discriminates.
        let near_plain = backend
            .compile_render_pipeline(
                "vs_main",
                DEPTH_VERT,
                "fs_main",
                GREEN_FRAG,
                &depth_config(None),
            )
            .expect("near plain pipeline");
        let far_plain = backend
            .compile_render_pipeline(
                "vs_main",
                DEPTH_VERT,
                "fs_main",
                RED_FRAG,
                &depth_config(None),
            )
            .expect("far plain pipeline");
        let mut frame = backend.acquire_frame().expect("acquire control");
        backend
            .draw(&mut frame, &near_plain, &near_vb, 3)
            .expect("draw near plain");
        backend
            .draw(&mut frame, &far_plain, &far_vb, 3)
            .expect("draw far plain");
        let pixels = backend.read_pixels(&frame).expect("read control");
        backend.present(frame).expect("present control");
        let control = {
            let o = (h / 2 * w + w / 2) * 4;
            [pixels[o], pixels[o + 1], pixels[o + 2], pixels[o + 3]]
        };
        println!("depth-off control pixel = {control:?}");
        // Red is channel-order-sensitive ((255,0,0) in RGBA, (0,0,255) in
        // BGRA readback), so assert order-agnostically: green must be absent
        // and exactly one of R/B at full — i.e. the far red won painter order.
        assert!(
            control[1] == 0
                && ((control[0] == 255 && control[2] == 0)
                    || (control[0] == 0 && control[2] == 255))
                && control[3] == 255,
            "depth-off control must keep painter order (far red wins), got {control:?}"
        );
    }

    /// Alpha blending: a 0.5-alpha magenta triangle over the 0.1 gray clear
    /// composites to roughly half-magenta. Exact bytes are driver-dependent
    /// (the observed clear byte is 25 or 26 depending on the device's f32→
    /// unorm conversion of 0.1, and blend result rounding varies with it), so
    /// every assertion carries a ±1 tolerance sized for that variance rather
    /// than claiming exact RNE: R/B ≈ 140.5, G ≈ 12.5–13, A = 0.75 → ≈191.
    #[test]
    #[serial]
    fn alpha_blend_composites_over_clear() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();

        let opaque = backend
            .compile_render_pipeline(
                "vs_main",
                DEPTH_VERT,
                "fs_main",
                HALF_ALPHA_MAGENTA_FRAG,
                &depth_config(None), // depth off; blend default None (control)
            )
            .expect("opaque pipeline");
        let blended = backend
            .compile_render_pipeline(
                "vs_main",
                DEPTH_VERT,
                "fs_main",
                HALF_ALPHA_MAGENTA_FRAG,
                &PipelineConfig {
                    blend: Some(crate::BlendMode::alpha()),
                    ..depth_config(None)
                },
            )
            .expect("blended pipeline");

        let vb = backend
            .create_buffer(&[-1.0f32, -1.0, 0.0, 3.0, -1.0, 0.0, -1.0, 3.0, 0.0])
            .expect("vb");

        // Control frame: no blend → alpha is written raw, colour is full magenta.
        let mut frame = backend.acquire_frame().expect("acquire control");
        backend
            .draw(&mut frame, &opaque, &vb, 3)
            .expect("draw control");
        let control = backend.read_pixels(&frame).expect("read control");
        backend.present(frame).expect("present control");

        // Blended frame: 0.5 * magenta + 0.5 * clear.
        let mut frame = backend.acquire_frame().expect("acquire blended");
        backend
            .draw(&mut frame, &blended, &vb, 3)
            .expect("draw blended");
        let pixels = backend.read_pixels(&frame).expect("read blended");
        backend.present(frame).expect("present blended");

        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        let px = |p: &[u8], x: usize, y: usize| -> [u8; 4] {
            let o = (y * w + x) * 4;
            [p[o], p[o + 1], p[o + 2], p[o + 3]]
        };
        let c = px(&control, w / 2, h / 2);
        let b = px(&pixels, w / 2, h / 2);
        println!("control pixel = {c:?}, blended pixel = {b:?}");
        assert!(
            c[0] == 255 && c[2] == 255 && c[1] == 0,
            "unblended control must be full magenta, got {c:?}"
        );
        // R/B: 0.5 * 255 + 0.5 * clear(25–26) = 140–140.5 → 140 ± 1.
        // G: 0.5 * 0 + 0.5 * clear = 12.5–13 → 13 ± 1.
        assert!(
            (b[0] as i32 - 140).abs() <= 1 && (b[2] as i32 - 140).abs() <= 1,
            "blended R/B ≈ 140, got {b:?}"
        );
        assert!(
            (b[1] as i32 - 13).abs() <= 1,
            "blended G ≈ 12.5–13 (0.5 * clear), got {b:?}"
        );
        // A: with the documented v0.1 rule that alpha mirrors the color
        // factors — 0.5 (src a) * 0.5 + 1.0 (dst a) * 0.5 = 0.75 → 191 ± 1.
        // This pins the alpha-factor wiring: a wrong src/dst alpha factor
        // pair (e.g. ONE/ZERO → raw 0.5 → 128) must fail here.
        assert!(
            (b[3] as i32 - 191).abs() <= 1,
            "blended A ≈ 191 (mirrored alpha factors), got {b:?}"
        );
        // Control wrote the fragment alpha raw: 0.5 → 128 ± 1.
        assert!(
            (c[3] as i32 - 128).abs() <= 1,
            "unblended control A = raw 0.5 → 128, got {c:?}"
        );
    }

    /// Drawing into a frame that is not the one being recorded is rejected —
    /// the frame-lifecycle guard.
    #[test]
    #[serial]
    fn draw_rejects_stale_frame() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &flat_config(),
            )
            .expect("pipeline");
        let vb = backend
            .create_buffer(&[0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0])
            .expect("vb");

        // Acquire a frame, drop it, acquire another — the first frame's index
        // is stale (the second frame is the one being recorded).
        let stale = backend.acquire_frame().expect("acquire");
        let stale_index = stale.peek_index().unwrap();
        drop(stale);
        let _current = backend.acquire_frame().expect("acquire 2");

        // Build a stale Frame manually with the old index.
        let mut stale = Frame::from_inner(FrameInner::Acquired { index: stale_index });
        assert!(matches!(
            backend.draw(&mut stale, &pipeline, &vb, 3),
            Err(GraphicsError::InvalidDraw { .. })
        ));
        // `_current` is dropped unpresented below — safe by design.
    }

    // ── M1: textures & sampled images ───────────────────────────────

    /// Textured vertex shader: `pos` + `uv` in, interpolated `uv` out.
    const TEXTURED_VERT: &str = r#"
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(1) uv: vec2<f32>,
};

@vertex
fn vs_main(@location(0) pos: vec2<f32>, @location(1) uv: vec2<f32>) -> VOut {
    return VOut(vec4<f32>(pos, 0.0, 1.0), uv);
}
"#;

    /// Textured fragment shader. naga emits separate SPIR-V bindings for
    /// WGSL's separate `texture_2d` + `sampler` globals, so the set layout
    /// declares the image at binding 0 and the sampler at binding 1.
    const TEXTURED_FRAG: &str = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@fragment
fn fs_main(@location(1) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, uv);
}
"#;

    /// The four-texel verification palette (RGBA8, row-major, top-left
    /// origin): red, green / blue, yellow.
    const QUAD_TEXELS: [u8; 16] = [
        255, 0, 0, 255, // red
        0, 255, 0, 255, // green
        0, 0, 255, 255, // blue
        255, 255, 0, 255, // yellow
    ];

    /// The fullscreen textured quad (triangle strip, NDC y-up, UV top-left
    /// origin): `(x, y, u, v)` per vertex, matching [`TEXTURED_VERT`].
    const QUAD_VERTICES: [f32; 16] = [
        -1.0, -1.0, 0.0, 1.0, // bottom-left
        1.0, -1.0, 1.0, 1.0, // bottom-right
        -1.0, 1.0, 0.0, 0.0, // top-left
        1.0, 1.0, 1.0, 0.0, // top-right
    ];

    /// Vertex layout for [`TEXTURED_VERT`]: `vec2<f32>` position at loc 0,
    /// `vec2<f32>` uv at loc 1.
    fn textured_config() -> PipelineConfig {
        PipelineConfig {
            topology: Topology::TriangleStrip,
            cull_mode: CullMode::None,
            depth: None,
            blend: None,
            vertex_bindings: vec![crate::VertexBindingLayout {
                stride: 16,
                rate: crate::VertexInputRate::Vertex,
                attributes: vec![
                    crate::VertexAttribute {
                        location: 0,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    },
                    crate::VertexAttribute {
                        location: 1,
                        offset: 8,
                        format: VertexFormat::Float32x2,
                    },
                ],
            }],
        }
    }

    /// Reorder a texel's RGBA bytes into the swapchain readback order
    /// (B8G8R8A8 readback is BGRA; anything else is treated as RGBA).
    fn readback_texel(backend: &VulkanBackend<'_>, texel: [u8; 4]) -> [u8; 4] {
        match backend.format() {
            vk::Format::B8G8R8A8_UNORM | vk::Format::B8G8R8A8_SRGB => {
                [texel[2], texel[1], texel[0], texel[3]]
            }
            _ => texel,
        }
    }

    /// M1: a 2×2 RGBA8 texture drawn as a fullscreen quad samples four
    /// distinct texels in the four quadrants — a binding/layout bug that
    /// samples the wrong texel fails positionally.
    #[test]
    #[serial]
    fn textured_quad_samples_exact_texels() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                TEXTURED_VERT,
                "fs_main",
                TEXTURED_FRAG,
                &textured_config(),
            )
            .expect("textured pipeline");
        let texture = backend
            .create_texture(
                &crate::TextureDesc {
                    width: 2,
                    height: 2,
                },
                &QUAD_TEXELS,
                crate::FilterMode::Nearest,
            )
            .expect("create_texture");
        let vb = backend.create_buffer(&QUAD_VERTICES).expect("quad vb");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_textured(&mut frame, &pipeline, &vb, 4, &texture)
            .expect("draw_textured");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");

        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        let px = |x: usize, y: usize| -> [u8; 4] {
            let o = (y * w + x) * 4;
            [pixels[o], pixels[o + 1], pixels[o + 2], pixels[o + 3]]
        };
        let tl = px(w / 4, h / 4);
        let tr = px(3 * w / 4, h / 4);
        let bl = px(w / 4, 3 * h / 4);
        let br = px(3 * w / 4, 3 * h / 4);
        println!(
            "quadrants: TL={tl:?} TR={tr:?} BL={bl:?} BR={br:?} (format {:?})",
            backend.format()
        );
        // Top-left quadrant samples texel 0 (red), top-right texel 1
        // (green), bottom-left texel 2 (blue), bottom-right texel 3
        // (yellow) — channel-order-aware.
        assert_eq!(
            tl,
            readback_texel(&backend, [255, 0, 0, 255]),
            "TL quadrant must sample the red texel"
        );
        assert_eq!(
            tr,
            readback_texel(&backend, [0, 255, 0, 255]),
            "TR quadrant must sample the green texel"
        );
        assert_eq!(
            bl,
            readback_texel(&backend, [0, 0, 255, 255]),
            "BL quadrant must sample the blue texel"
        );
        assert_eq!(
            br,
            readback_texel(&backend, [255, 255, 0, 255]),
            "BR quadrant must sample the yellow texel"
        );
    }

    /// M1: `draw_textured` shares `draw`'s frame-lifecycle guard — after a
    /// `read_pixels` flush the phase is Flushed, not Open, so a textured
    /// draw must be rejected with `InvalidDraw`.
    #[test]
    #[serial]
    fn draw_textured_rejects_non_open_phase() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                TEXTURED_VERT,
                "fs_main",
                TEXTURED_FRAG,
                &textured_config(),
            )
            .expect("textured pipeline");
        let texture = backend
            .create_texture(
                &crate::TextureDesc {
                    width: 2,
                    height: 2,
                },
                &QUAD_TEXELS,
                crate::FilterMode::Nearest,
            )
            .expect("create_texture");
        let vb = backend.create_buffer(&QUAD_VERTICES).expect("quad vb");

        let mut frame = backend.acquire_frame().expect("acquire");
        // Flush the recording: phase becomes Flushed, so draw_textured must
        // reject the frame.
        let _ = backend.read_pixels(&frame).expect("readback flush");
        assert!(matches!(
            backend.draw_textured(&mut frame, &pipeline, &vb, 4, &texture),
            Err(GraphicsError::InvalidDraw { .. })
        ));
        // `frame` is dropped Flushed but unpresented — safe by design.
    }

    /// M1: a payload whose length is not `w * h * 4` is refused before any
    /// GPU work, as `InvalidArgument`.
    #[test]
    #[serial]
    fn texture_creation_rejects_bad_payload() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        assert!(matches!(
            backend.create_texture(
                &crate::TextureDesc {
                    width: 2,
                    height: 2,
                },
                &[0u8; 15],
                crate::FilterMode::Nearest,
            ),
            Err(GraphicsError::InvalidArgument { .. })
        ));
    }

    // ── M3: instanced batches & the zero-copy import seam ────────────

    /// Per-instance transform: `pos` from the Vertex-rate binding, the
    /// instance offset from the Instance-rate binding.
    const INSTANCED_VERT: &str = r#"
struct VOut { @builtin(position) pos: vec4<f32> };

@vertex
fn vs_main(@location(0) p: vec2<f32>, @location(1) offset: vec2<f32>) -> VOut {
    return VOut(vec4<f32>(p + offset, 0.0, 1.0));
}
"#;

    /// Per-instance transform + per-instance colour, forwarded to the
    /// fragment stage (instanced geometry, per-instance tint).
    const INSTANCED_COLOR_VERT: &str = r#"
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(
    @location(0) p: vec2<f32>,
    @location(1) offset: vec2<f32>,
    @location(2) color: vec4<f32>,
) -> VOut {
    return VOut(vec4<f32>(p + offset, 0.0, 1.0), color);
}
"#;

    /// Per-instance colour passthrough fragment.
    const INSTANCED_COLOR_FRAG: &str = r#"
@fragment
fn fs_main(@location(0) color: vec4<f32>) -> @location(0) vec4<f32> {
    return color;
}
"#;

    /// Glyph-atlas shape: per-vertex `pos` + `uv`, per-instance `offset` +
    /// `uv_offset` (four vertex inputs across two bindings).
    const INSTANCED_TEXTURED_VERT: &str = r#"
struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(4) uv: vec2<f32>,
};

@vertex
fn vs_main(
    @location(0) p: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) offset: vec2<f32>,
    @location(3) uv_offset: vec2<f32>,
) -> VOut {
    return VOut(vec4<f32>(p + offset, 0.0, 1.0), uv + uv_offset);
}
"#;

    /// Instanced textured fragment: samples set 0 at the offset UV.
    const INSTANCED_TEXTURED_FRAG: &str = r#"
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@fragment
fn fs_main(@location(4) uv: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(tex, samp, uv);
}
"#;

    /// A 0.5 × 0.5 quad (triangle strip) with its lower-left corner at the
    /// NDC origin — the per-instance offset places a copy of it.
    /// Vertex stage with NO @location inputs — position from
    /// @builtin(vertex_index). Pairs with empty bindings (07904 exact
    /// match: no shader inputs, no bindings).
    const NO_INPUT_VERT: &str = r#"
struct VOut { @builtin(position) pos: vec4<f32> };

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VOut {
    var p = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return VOut(vec4<f32>(p[vi], 0.0, 1.0));
}
"#;

    const UNIT_QUAD: [f32; 8] = [
        0.0, -0.25, //
        0.5, -0.25, //
        0.0, 0.25, //
        0.5, 0.25, //
    ];

    /// The same quad carrying UVs that span ONE QUARTER of a 2×2 atlas
    /// (`[0, 0.5] × [0, 0.5]`): `(x, y, u, v)` per vertex.
    const UNIT_QUAD_UV: [f32; 16] = [
        0.0, -0.25, 0.0, 0.0, //
        0.5, -0.25, 0.5, 0.0, //
        0.0, 0.25, 0.0, 0.5, //
        0.5, 0.25, 0.5, 0.5, //
    ];

    /// Three instance offsets (`[dx, dy]` per instance, 8-byte stride): the
    /// quads land at x ∈ [-0.9,-0.4], [-0.3,0.2], [0.3,0.8] — distinct, with
    /// visible gaps between the first/second and second/third.
    const INSTANCE_OFFSETS: [f32; 6] = [-0.9, 0.0, -0.3, 0.0, 0.3, 0.0];

    /// The same three offsets with a per-instance colour — red, green, blue
    /// (24-byte stride: `[dx, dy, r, g, b, a]`).
    const INSTANCE_OFFSETS_COLORS: [f32; 18] = [
        -0.9, 0.0, 1.0, 0.0, 0.0, 1.0, //
        -0.3, 0.0, 0.0, 1.0, 0.0, 1.0, //
        0.3, 0.0, 0.0, 0.0, 1.0, 1.0, //
    ];

    /// The same three offsets with a per-instance UV offset into the atlas
    /// (16-byte stride: `[dx, dy, du, dv]`) — top-left, top-right, bottom-left
    /// quadrant respectively.
    const INSTANCE_OFFSETS_UV: [f32; 12] = [
        -0.9, 0.0, 0.0, 0.0, //
        -0.3, 0.0, 0.5, 0.0, //
        0.3, 0.0, 0.0, 0.5, //
    ];

    /// The two-binding transform config: `vec2` position at location 0
    /// (Vertex-rate, stride 8) + `vec2` instance offset at location 1
    /// (Instance-rate, stride 8).
    fn instanced_transform_config() -> PipelineConfig {
        PipelineConfig {
            topology: Topology::TriangleStrip,
            cull_mode: CullMode::None,
            depth: None,
            blend: None,
            vertex_bindings: vec![
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Vertex,
                    attributes: vec![crate::VertexAttribute {
                        location: 0,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Instance,
                    attributes: vec![crate::VertexAttribute {
                        location: 1,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
            ],
        }
    }

    /// The three-binding colour config: position @0 (Vertex), instance
    /// offset @1 (Instance, offset 0), instance colour @2 (Instance, offset
    /// 8) — one Instance-rate binding carrying two attributes.
    fn instanced_color_config() -> PipelineConfig {
        PipelineConfig {
            topology: Topology::TriangleStrip,
            cull_mode: CullMode::None,
            depth: None,
            blend: None,
            vertex_bindings: vec![
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Vertex,
                    attributes: vec![crate::VertexAttribute {
                        location: 0,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
                crate::VertexBindingLayout {
                    stride: 24,
                    rate: crate::VertexInputRate::Instance,
                    attributes: vec![
                        crate::VertexAttribute {
                            location: 1,
                            offset: 0,
                            format: VertexFormat::Float32x2,
                        },
                        crate::VertexAttribute {
                            location: 2,
                            offset: 8,
                            format: VertexFormat::Float32x4,
                        },
                    ],
                },
            ],
        }
    }

    /// The instanced textured config: position @0 + uv @1 (Vertex-rate,
    /// stride 16), instance offset @2 + uv offset @3 (Instance-rate, stride
    /// 16).
    fn instanced_textured_config() -> PipelineConfig {
        PipelineConfig {
            topology: Topology::TriangleStrip,
            cull_mode: CullMode::None,
            depth: None,
            blend: None,
            vertex_bindings: vec![
                crate::VertexBindingLayout {
                    stride: 16,
                    rate: crate::VertexInputRate::Vertex,
                    attributes: vec![
                        crate::VertexAttribute {
                            location: 0,
                            offset: 0,
                            format: VertexFormat::Float32x2,
                        },
                        crate::VertexAttribute {
                            location: 1,
                            offset: 8,
                            format: VertexFormat::Float32x2,
                        },
                    ],
                },
                crate::VertexBindingLayout {
                    stride: 16,
                    rate: crate::VertexInputRate::Instance,
                    attributes: vec![
                        crate::VertexAttribute {
                            location: 2,
                            offset: 0,
                            format: VertexFormat::Float32x2,
                        },
                        crate::VertexAttribute {
                            location: 3,
                            offset: 8,
                            format: VertexFormat::Float32x2,
                        },
                    ],
                },
            ],
        }
    }

    /// Framebuffer x for an NDC x (the y samples are all centred).
    fn ndc_x(ndc: f32, w: usize) -> usize {
        (((ndc + 1.0) * 0.5) * w as f32) as usize
    }

    /// The tightly-packed RGBA8 pixel at `(x, y)`.
    fn pixel_at(pixels: &[u8], w: usize, x: usize, y: usize) -> [u8; 4] {
        let o = (y * w + x) * 4;
        [pixels[o], pixels[o + 1], pixels[o + 2], pixels[o + 3]]
    }

    /// M3 test 2: a pipeline whose shader reads per-instance `@location`
    /// inputs compiles against a two-binding config — and an empty bindings
    /// list keeps the pre-M3 no-vertex-input meaning.
    #[test]
    #[serial]
    fn instanced_pipeline_compiles() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                INSTANCED_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &instanced_transform_config(),
            )
            .expect("two-binding instanced pipeline compiles");
        drop(pipeline);

        // Empty bindings = no vertex input, exactly as before M3 — but
        // the shader must have no inputs either (07904 exact match).
        let no_input = backend
            .compile_render_pipeline(
                "vs_main",
                NO_INPUT_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &PipelineConfig::default(),
            )
            .expect("an empty bindings list still compiles (no vertex input)");
        drop(no_input);
        println!("instanced + no-input pipelines compiled cleanly");
    }

    /// M3 validation rule 1: more than one Vertex-rate binding is the v0.1
    /// draw arity's first refusal.
    #[test]
    #[serial]
    fn bindings_validation_rejects_two_vertex_rate() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let config = PipelineConfig {
            vertex_bindings: vec![
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Vertex,
                    attributes: vec![crate::VertexAttribute {
                        location: 0,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Vertex,
                    attributes: vec![crate::VertexAttribute {
                        location: 1,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
            ],
            ..flat_config()
        };
        let err = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &config,
            )
            .expect_err("two Vertex-rate bindings must be rejected");
        assert!(
            matches!(err, GraphicsError::InvalidArgument { .. }),
            "expected InvalidArgument, got {err:?}"
        );
    }

    /// M3 validation rule 2: more than one Instance-rate binding is rejected
    /// the same way.
    #[test]
    #[serial]
    fn bindings_validation_rejects_two_instance_rate() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let config = PipelineConfig {
            vertex_bindings: vec![
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Vertex,
                    attributes: vec![crate::VertexAttribute {
                        location: 0,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Instance,
                    attributes: vec![crate::VertexAttribute {
                        location: 1,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Instance,
                    attributes: vec![crate::VertexAttribute {
                        location: 2,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
            ],
            ..flat_config()
        };
        let err = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &config,
            )
            .expect_err("two Instance-rate bindings must be rejected");
        assert!(
            matches!(err, GraphicsError::InvalidArgument { .. }),
            "expected InvalidArgument, got {err:?}"
        );
    }

    /// M3 validation rule 3: an attribute location repeated ACROSS bindings is
    /// rejected — WGSL input locations are global.
    #[test]
    #[serial]
    fn bindings_validation_rejects_duplicate_locations_across_bindings() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let config = PipelineConfig {
            vertex_bindings: vec![
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Vertex,
                    attributes: vec![crate::VertexAttribute {
                        location: 0,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
                crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Instance,
                    attributes: vec![crate::VertexAttribute {
                        // Same location as binding 0's attribute.
                        location: 0,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                },
            ],
            ..flat_config()
        };
        let err = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &config,
            )
            .expect_err("a location repeated across bindings must be rejected");
        assert!(
            matches!(err, GraphicsError::InvalidArgument { .. }),
            "expected InvalidArgument, got {err:?}"
        );
    }

    /// M3 validation rule 4: a binding with attributes but stride 0 has no
    /// element layout to describe — rejected.
    #[test]
    #[serial]
    fn bindings_validation_rejects_nonempty_attributes_with_zero_stride() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let config = PipelineConfig {
            vertex_bindings: vec![crate::VertexBindingLayout {
                stride: 0,
                rate: crate::VertexInputRate::Vertex,
                attributes: vec![crate::VertexAttribute {
                    location: 0,
                    offset: 0,
                    format: VertexFormat::Float32x2,
                }],
            }],
            ..flat_config()
        };
        let err = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &config,
            )
            .expect_err("attributes with stride 0 must be rejected");
        assert!(
            matches!(err, GraphicsError::InvalidArgument { .. }),
            "expected InvalidArgument, got {err:?}"
        );
    }

    /// M3 test 6: the draw arity rules, both directions. A pipeline that
    /// declares an Instance-rate binding cannot be drawn by the single-stream
    /// path, and `draw_instanced` cannot draw a pipeline that has no instance
    /// stream.
    #[test]
    #[serial]
    fn draw_arity_mismatches() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let instanced = backend
            .compile_render_pipeline(
                "vs_main",
                INSTANCED_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &instanced_transform_config(),
            )
            .expect("instanced pipeline");
        let flat = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &flat_config(),
            )
            .expect("flat pipeline");
        let vb = backend.create_buffer(&UNIT_QUAD).expect("vertex buffer");
        let instances = backend
            .create_buffer(&INSTANCE_OFFSETS)
            .expect("instance buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        // Case 1: "pipeline requires instances".
        let err = backend
            .draw(&mut frame, &instanced, &vb, 4)
            .expect_err("draw on an instanced pipeline must be rejected");
        assert!(
            matches!(err, GraphicsError::InvalidDraw { .. }),
            "expected InvalidDraw, got {err:?}"
        );
        // Case 2: "pipeline has no instance binding".
        let err = backend
            .draw_instanced(&mut frame, &flat, &vb, &instances, 4, 3)
            .expect_err("draw_instanced on a single-stream pipeline must be rejected");
        assert!(
            matches!(err, GraphicsError::InvalidDraw { .. }),
            "expected InvalidDraw, got {err:?}"
        );
        // `frame` is dropped unpresented — safe by design.
    }

    /// M3 test 9: a zero-instance draw records no work and mirrors the
    /// zero-vertex refusal.
    #[test]
    #[serial]
    fn draw_instanced_rejects_zero_instances() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                INSTANCED_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &instanced_transform_config(),
            )
            .expect("instanced pipeline");
        let vb = backend.create_buffer(&UNIT_QUAD).expect("vertex buffer");
        let instances = backend
            .create_buffer(&INSTANCE_OFFSETS)
            .expect("instance buffer");
        let mut frame = backend.acquire_frame().expect("acquire");
        let err = backend
            .draw_instanced(&mut frame, &pipeline, &vb, &instances, 4, 0)
            .expect_err("instance_count == 0 must be rejected");
        assert!(
            matches!(err, GraphicsError::InvalidDraw { .. }),
            "expected InvalidDraw, got {err:?}"
        );
    }

    /// Assert the three instanced quads landed at their per-instance offsets:
    /// each centre is magenta, and the gaps between the quads are still the
    /// clear colour (an ignored instance stream would leave all three quads
    /// stacked at x ∈ [0, 0.5], failing both halves).
    fn assert_three_offset_quads(backend: &VulkanBackend<'_>, pixels: &[u8]) {
        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        let magenta = readback_texel(backend, [255, 0, 255, 255]);
        for ndc in [-0.65f32, -0.05, 0.55] {
            let p = pixel_at(pixels, w, ndc_x(ndc, w), h / 2);
            assert_eq!(
                p, magenta,
                "the quad offset to NDC x={ndc} must be magenta, got {p:?}"
            );
        }
        for ndc in [-0.35f32, 0.25] {
            let p = pixel_at(pixels, w, ndc_x(ndc, w), h / 2);
            assert!(
                p[0] == p[1] && p[1] == p[2] && (24..=28).contains(&p[0]),
                "the gap at NDC x={ndc} must still be the 0.1 gray clear, got {p:?}"
            );
        }
    }

    /// M3 test 3: three instances, per-instance x offset — the readback shows
    /// three distinct quads at the offsets.
    #[test]
    #[serial]
    fn draw_instanced_renders_per_instance_transforms() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                INSTANCED_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &instanced_transform_config(),
            )
            .expect("instanced pipeline");
        let vb = backend.create_buffer(&UNIT_QUAD).expect("vertex buffer");
        let instances = backend
            .create_buffer(&INSTANCE_OFFSETS)
            .expect("instance buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_instanced(&mut frame, &pipeline, &vb, &instances, 4, 3)
            .expect("draw_instanced");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");
        assert_three_offset_quads(&backend, &pixels);
        println!("three instanced quads verified at their offsets");
    }

    /// M3 test 4: per-instance colour — the readback shows three distinct
    /// colours, one per instance.
    #[test]
    #[serial]
    fn draw_instanced_renders_per_instance_colors() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                INSTANCED_COLOR_VERT,
                "fs_main",
                INSTANCED_COLOR_FRAG,
                &instanced_color_config(),
            )
            .expect("instanced colour pipeline");
        let vb = backend.create_buffer(&UNIT_QUAD).expect("vertex buffer");
        let instances = backend
            .create_buffer(&INSTANCE_OFFSETS_COLORS)
            .expect("instance buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_instanced(&mut frame, &pipeline, &vb, &instances, 4, 3)
            .expect("draw_instanced");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");

        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        let expected = [
            (-0.65f32, [255u8, 0, 0, 255]),
            (-0.05, [0, 255, 0, 255]),
            (0.55, [0, 0, 255, 255]),
        ];
        for (ndc, texel) in expected {
            let p = pixel_at(&pixels, w, ndc_x(ndc, w), h / 2);
            let want = readback_texel(&backend, texel);
            assert_eq!(
                p, want,
                "instance at NDC x={ndc} must carry its own colour ({texel:?}), got {p:?}"
            );
        }
    }

    /// M3 test 5: a glyph-atlas batch — two instances sample DIFFERENT texel
    /// quadrants of a 2×2 atlas because of their per-instance UV offset.
    #[test]
    #[serial]
    fn draw_instanced_textured_samples_per_instance_uv() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                INSTANCED_TEXTURED_VERT,
                "fs_main",
                INSTANCED_TEXTURED_FRAG,
                &instanced_textured_config(),
            )
            .expect("instanced textured pipeline");
        let texture = backend
            .create_texture(
                &crate::TextureDesc {
                    width: 2,
                    height: 2,
                },
                &QUAD_TEXELS,
                crate::FilterMode::Nearest,
            )
            .expect("create_texture");
        let vb = backend.create_buffer(&UNIT_QUAD_UV).expect("vertex buffer");
        let instances = backend
            .create_buffer(&INSTANCE_OFFSETS_UV)
            .expect("instance buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_instanced_textured(&mut frame, &pipeline, &vb, &instances, 4, 3, &texture)
            .expect("draw_instanced_textured");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");

        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        // Quadrant centres: each instance samples its own atlas quadrant.
        let expected = [
            (-0.65f32, [255u8, 0, 0, 255]), // top-left texel: red
            (-0.05, [0, 255, 0, 255]),      // top-right texel: green
            (0.55, [0, 0, 255, 255]),       // bottom-left texel: blue
        ];
        for (ndc, texel) in expected {
            let p = pixel_at(&pixels, w, ndc_x(ndc, w), h / 2);
            let want = readback_texel(&backend, texel);
            assert_eq!(
                p, want,
                "the instance at NDC x={ndc} must sample its own atlas quadrant ({texel:?}), got {p:?}"
            );
        }
    }

    /// M3 test 7: the seam proof — the instance buffer is created by the
    /// shared ZUNESHA device directly (never through Goldenweek's upload),
    /// imported, drawn, and verified by readback. Goldenweek performs no copy.
    #[test]
    #[serial]
    fn import_zunesha_buffer_draws_zero_copy() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                INSTANCED_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &instanced_transform_config(),
            )
            .expect("instanced pipeline");
        let vb = backend.create_buffer(&UNIT_QUAD).expect("vertex buffer");
        // Created on the SHARED device by zunesha itself — the bytes never
        // pass through Goldenweek.
        let foreign = zunesha::Device::create_buffer(&ctx.device, &INSTANCE_OFFSETS)
            .expect("zunesha instance buffer");
        let instances = backend
            .import_zunesha_buffer(&ctx.device, foreign)
            .expect("import_zunesha_buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_instanced(&mut frame, &pipeline, &vb, &instances, 4, 3)
            .expect("draw_instanced from an imported buffer");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");
        assert_three_offset_quads(&backend, &pixels);
        println!("imported zunesha buffer drew its per-instance offsets with no copy");
    }

    /// M3 test 8: an IMPORTED instance buffer dropped between
    /// `draw_instanced` and `present` retires into the graveyard (the r9
    /// regression shape) instead of being destroyed under the pending
    /// recording — no destroy-while-in-use.
    #[test]
    #[serial]
    fn imported_buffer_drop_mid_recording_retires() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                INSTANCED_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &instanced_transform_config(),
            )
            .expect("instanced pipeline");
        let vb = backend.create_buffer(&UNIT_QUAD).expect("vertex buffer");
        let foreign = zunesha::Device::create_buffer(&ctx.device, &INSTANCE_OFFSETS)
            .expect("zunesha instance buffer");
        let instances = backend
            .import_zunesha_buffer(&ctx.device, foreign)
            .expect("import_zunesha_buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_instanced(&mut frame, &pipeline, &vb, &instances, 4, 3)
            .expect("draw_instanced");
        // Drop the imported handle while the recording is still pending.
        drop(instances);
        assert_eq!(
            backend
                .buffer_retention
                .lock()
                .expect("buffer retention lock")
                .graveyard
                .len(),
            1,
            "an imported instance buffer dropped mid-recording must retire into \
             the graveyard, not destroy under the pending recording"
        );

        let pixels = backend.read_pixels(&frame).expect("readback after drop");
        backend
            .present(frame)
            .expect("present drains the graveyard");
        assert!(
            backend
                .buffer_retention
                .lock()
                .expect("buffer retention lock")
                .graveyard
                .is_empty(),
            "the graveyard drains at frame completion"
        );
        // The frame rendered from the buffer that was dropped mid-recording.
        assert_three_offset_quads(&backend, &pixels);
    }

    /// M3 test 10 (import half): the stub's import seam is total too. The
    /// draw-family half lives in `lib.rs` — the opaque handles can be
    /// fabricated without a device there, but a `zunesha::Buffer` cannot.
    #[test]
    #[serial]
    fn stub_import_returns_no_backend() {
        let Some(ctx) = rig() else { return };
        let buffer =
            zunesha::Device::create_buffer(&ctx.device, &[0u32; 4]).expect("zunesha buffer");
        let stub = crate::NoBackendStub;
        let r = crate::GraphicsBackend::import_zunesha_buffer(&stub, &ctx.device, buffer);
        match r {
            // Uniform contract: even the stub returns the buffer.
            Err(GraphicsError::ImportRejected { buffer, .. }) => {
                let _recovered: zunesha::Buffer = buffer;
            }
            other => panic!("stub import must reject with ImportRejected, got {other:?}"),
        }
    }

    /// M3 VERIFY (07904): the pipeline must reject a shader/bindings
    /// location mismatch — the vertex stage's @location inputs must be
    /// exactly the bindings' locations (mirrors
    /// VUID-VkGraphicsPipelineCreateInfo-Input-07904; a spec-invalid
    /// pipeline is UB on strict drivers, and the validation layer flagged
    /// the library accepting one).
    #[test]
    #[serial]
    fn pipeline_rejects_shader_binding_location_mismatch() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        // Shader declares @location(0); bindings are empty.
        let empty = backend.compile_render_pipeline(
            "vs_main",
            crate::kernels::FLAT_TRIANGLE_VERT,
            "fs_main",
            crate::kernels::FLAT_TRIANGLE_FRAG,
            &PipelineConfig::default(),
        );
        assert!(
            matches!(empty, Err(GraphicsError::InvalidArgument { .. })),
            "empty bindings with an input-ful shader must be rejected (07904)"
        );
        // Shader declares @location(0)+@location(1); bindings cover only 0.
        let missing_instance = backend.compile_render_pipeline(
            "vs_main",
            INSTANCED_VERT,
            "fs_main",
            crate::kernels::FLAT_TRIANGLE_FRAG,
            &PipelineConfig {
                vertex_bindings: vec![crate::VertexBindingLayout {
                    stride: 8,
                    rate: crate::VertexInputRate::Vertex,
                    attributes: vec![crate::VertexAttribute {
                        location: 0,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    }],
                }],
                ..instanced_transform_config()
            },
        );
        assert!(
            matches!(missing_instance, Err(GraphicsError::InvalidArgument { .. })),
            "a shader input without a binding must be rejected (07904)"
        );
    }

    /// M3 VERIFY: empty bindings compile when the shader has no vertex
    /// inputs (position generated from @builtin(vertex_index)).
    #[test]
    #[serial]
    fn empty_bindings_compile_with_input_less_shader() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                NO_INPUT_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &PipelineConfig::default(),
            )
            .expect("empty bindings + input-less shader compiles");
        drop(pipeline);
    }

    /// r1 P1-1 (provenance: fix f43418d): struct-member @location inputs
    /// must be reflected — standard WGSL idiom.
    #[test]
    #[serial]
    fn struct_input_shader_locations_are_reflected() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        const STRUCT_VERT: &str = r#"
struct Input {
    @location(0) position: vec2<f32>,
    @location(1) offset: vec2<f32>,
};
struct VOut { @builtin(position) pos: vec4<f32> };
@vertex
fn vs_main(input: Input) -> VOut {
    return VOut(vec4<f32>(input.position + input.offset, 0.0, 1.0));
}
"#;
        // Matching layout compiles (RED today: reflection returned {}).
        let ok = backend.compile_render_pipeline(
            "vs_main",
            STRUCT_VERT,
            "fs_main",
            crate::kernels::FLAT_TRIANGLE_FRAG,
            &instanced_transform_config(),
        );
        assert!(
            ok.is_ok(),
            "struct-input shader with matching bindings must compile: {ok:?}"
        );
        // Mismatch rejected (empty bindings vs {0,1}).
        let bad = backend.compile_render_pipeline(
            "vs_main",
            STRUCT_VERT,
            "fs_main",
            crate::kernels::FLAT_TRIANGLE_FRAG,
            &PipelineConfig::default(),
        );
        assert!(
            matches!(bad, Err(GraphicsError::InvalidArgument { .. })),
            "struct-input shader with empty bindings must be rejected (07904)"
        );
    }

    /// r1 P1-2 (provenance: d3671f4): importing a buffer created on a
    /// DIFFERENT zunesha device must be rejected before any Vulkan
    /// command (VUID-vkCmdBindVertexBuffers-commonparent).
    #[test]
    #[serial]
    fn import_rejects_foreign_device_buffer() {
        let Some(ctx) = rig() else { return };
        let Some(ctx2) = rig() else { return };
        let backend = ctx.backend();
        let foreign = zunesha::Device::create_buffer(&ctx2.device, &INSTANCE_OFFSETS)
            .expect("buffer on the second device");
        match backend.import_zunesha_buffer(&ctx2.device, foreign) {
            Err(GraphicsError::ImportRejected { buffer, .. }) => {
                // r1 P2: rejection is non-consuming — the caller's buffer
                // survives, still usable on the device that owns it.
                ctx2.backend()
                    .import_zunesha_buffer(&ctx2.device, buffer)
                    .expect("recovered buffer imports on its own device");
            }
            other => panic!("expected ImportRejected, got {other:?}"),
        }
    }

    /// zunesha 0.3 `owns_buffer` hardening: the LYING-caller case —
    /// THIS backend's device passed WITH a foreign buffer — is now
    /// rejected by the substrate check (was the documented residual).
    #[test]
    #[serial]
    fn import_rejects_foreign_buffer_with_our_device() {
        let Some(ctx) = rig() else { return };
        let Some(ctx2) = rig() else { return };
        let backend = ctx.backend();
        let foreign = zunesha::Device::create_buffer(&ctx2.device, &INSTANCE_OFFSETS)
            .expect("buffer on the second device");
        // Lie: pass OUR device with the foreign buffer. The identity
        // check passes; `owns_buffer` must catch it.
        match backend.import_zunesha_buffer(&ctx.device, foreign) {
            Err(GraphicsError::ImportRejected { buffer, .. }) => {
                ctx2.backend()
                    .import_zunesha_buffer(&ctx2.device, buffer)
                    .expect("recovered buffer imports on its own device");
            }
            other => panic!("expected ImportRejected, got {other:?}"),
        }
    }

    // ── M3′: indexed drawing (the M3 follow-on) ─────────────────────

    /// Full-viewport quad (triangle list): four SHARED vertices — the
    /// sprite shape indexed drawing exists for.
    const INDEXED_QUAD: [f32; 8] = [
        -1.0, -1.0, // 0: bottom-left
        1.0, -1.0, // 1: bottom-right
        -1.0, 1.0, // 2: top-left
        1.0, 1.0, // 3: top-right
    ];

    /// The six triangle-list indices over [`INDEXED_QUAD`] — two triangles
    /// sharing the 0–1–2–3 vertex set (the 4-vertices/6-indices quad).
    const QUAD_INDICES_U16: [u16; 6] = [0, 1, 2, 2, 1, 3];

    /// The same six indices as `u32`.
    const QUAD_INDICES_U32: [u32; 6] = [0, 1, 2, 2, 1, 3];

    /// Two per-instance x offsets (`[dx, dy]`, 8-byte stride): the indexed
    /// quad (x ∈ [0, 0.5]) lands at x ∈ [-0.75, -0.25] and [0.25, 0.75]
    /// with a visible gap over the origin.
    const TWO_INSTANCE_OFFSETS: [f32; 4] = [-0.75, 0.0, 0.25, 0.0];

    /// Left half of the viewport (`x ∈ [-1, 0]`), every vertex carrying the
    /// UV of the atlas's TOP-LEFT texel centre.
    const LEFT_HALF_UV: [f32; 16] = [
        -1.0, -1.0, 0.25, 0.25, //
        0.0, -1.0, 0.25, 0.25, //
        -1.0, 1.0, 0.25, 0.25, //
        0.0, 1.0, 0.25, 0.25, //
    ];

    /// Right half of the viewport (`x ∈ [0, 1]`), every vertex carrying the
    /// UV of the atlas's TOP-RIGHT texel centre.
    const RIGHT_HALF_UV: [f32; 16] = [
        0.0, -1.0, 0.75, 0.25, //
        1.0, -1.0, 0.75, 0.25, //
        0.0, 1.0, 0.75, 0.25, //
        1.0, 1.0, 0.75, 0.25, //
    ];

    /// The triangle-list index range the quad fixtures use (fresh offset 0,
    /// six `u16` indices).
    fn quad_range_u16() -> crate::IndexRange {
        crate::IndexRange {
            ty: crate::IndexType::U16,
            offset: 0,
            count: 6,
        }
    }

    /// M3′ test 1 (RED first): the 4-vertex/6-index quad draws by index alone
    /// — the readback is FULL coverage (every pixel magenta), so a dropped or
    /// mis-bound index buffer cannot pass.
    #[test]
    #[serial]
    fn draw_indexed_renders_quad() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &flat_config(),
            )
            .expect("pipeline");
        let vb = backend.create_buffer(&INDEXED_QUAD).expect("vertex buffer");
        let ib = backend
            .create_buffer(&QUAD_INDICES_U16)
            .expect("index buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_indexed(&mut frame, &pipeline, &vb, &ib, quad_range_u16())
            .expect("draw_indexed");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");

        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        let magenta = readback_texel(&backend, [255, 0, 255, 255]);
        let magenta_count = pixels
            .chunks_exact(4)
            .filter(|c| c[0..4] == magenta)
            .count();
        println!("indexed quad: {magenta_count} / {} pixels magenta", w * h);
        assert_eq!(
            magenta_count,
            w * h,
            "the indexed full-viewport quad must cover every pixel"
        );
    }

    /// M3′ test 2: the same quad with `u32` indices — pins the index-type
    /// mapping (a `u16` bind over `u32` data reads garbage and fails the
    /// coverage assertion).
    #[test]
    #[serial]
    fn draw_indexed_u32_renders_quad() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &flat_config(),
            )
            .expect("pipeline");
        let vb = backend.create_buffer(&INDEXED_QUAD).expect("vertex buffer");
        let ib = backend
            .create_buffer(&QUAD_INDICES_U32)
            .expect("u32 index buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_indexed(
                &mut frame,
                &pipeline,
                &vb,
                &ib,
                crate::IndexRange {
                    ty: crate::IndexType::U32,
                    offset: 0,
                    count: 6,
                },
            )
            .expect("draw_indexed (u32)");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");

        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        let magenta = readback_texel(&backend, [255, 0, 255, 255]);
        let magenta_count = pixels
            .chunks_exact(4)
            .filter(|c| c[0..4] == magenta)
            .count();
        assert_eq!(
            magenta_count,
            w * h,
            "the u32-indexed full-viewport quad must cover every pixel"
        );
    }

    /// M3′ test 3: one indexed call, two instances — the shared 4+6 geometry
    /// lands at both per-instance offsets, and the gap between them stays the
    /// clear colour.
    #[test]
    #[serial]
    fn draw_indexed_instanced_two_instances() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let config = PipelineConfig {
            topology: Topology::TriangleList,
            ..instanced_transform_config()
        };
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                INSTANCED_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &config,
            )
            .expect("indexed instanced pipeline");
        let vb = backend.create_buffer(&UNIT_QUAD).expect("vertex buffer");
        let instances = backend
            .create_buffer(&TWO_INSTANCE_OFFSETS)
            .expect("instance buffer");
        let ib = backend
            .create_buffer(&QUAD_INDICES_U16)
            .expect("index buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_indexed_instanced(
                &mut frame,
                &pipeline,
                &vb,
                &instances,
                &ib,
                quad_range_u16(),
                2,
            )
            .expect("draw_indexed_instanced");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");

        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        let magenta = readback_texel(&backend, [255, 0, 255, 255]);
        for ndc in [-0.5f32, 0.5] {
            let p = pixel_at(&pixels, w, ndc_x(ndc, w), h / 2);
            assert_eq!(
                p, magenta,
                "the indexed instance quad at NDC x={ndc} must be magenta, got {p:?}"
            );
        }
        let gap = pixel_at(&pixels, w, ndc_x(0.0, w), h / 2);
        assert!(
            gap[0] == gap[1] && gap[1] == gap[2] && (24..=28).contains(&gap[0]),
            "the gap between the instances must still be the 0.1 gray clear, got {gap:?}"
        );
    }

    /// M3′ test 4: two indexed TEXTURED draws over one atlas, each sampling a
    /// distinct texel quadrant — the indexed path plus the per-draw descriptor
    /// set bind (set 0 must be re-bound for the second draw).
    #[test]
    #[serial]
    fn draw_indexed_textured_quads() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let config = PipelineConfig {
            topology: Topology::TriangleList,
            ..textured_config()
        };
        let pipeline = backend
            .compile_render_pipeline("vs_main", TEXTURED_VERT, "fs_main", TEXTURED_FRAG, &config)
            .expect("indexed textured pipeline");
        let texture = backend
            .create_texture(
                &crate::TextureDesc {
                    width: 2,
                    height: 2,
                },
                &QUAD_TEXELS,
                crate::FilterMode::Nearest,
            )
            .expect("create_texture");
        let left = backend.create_buffer(&LEFT_HALF_UV).expect("left vb");
        let right = backend.create_buffer(&RIGHT_HALF_UV).expect("right vb");
        let ib = backend
            .create_buffer(&QUAD_INDICES_U16)
            .expect("index buffer");

        let mut frame = backend.acquire_frame().expect("acquire");
        backend
            .draw_indexed_textured(
                &mut frame,
                &pipeline,
                &left,
                &ib,
                quad_range_u16(),
                &texture,
            )
            .expect("draw_indexed_textured (left)");
        backend
            .draw_indexed_textured(
                &mut frame,
                &pipeline,
                &right,
                &ib,
                quad_range_u16(),
                &texture,
            )
            .expect("draw_indexed_textured (right)");
        let pixels = backend.read_pixels(&frame).expect("read_pixels");
        backend.present(frame).expect("present");

        let w = backend.extent().width as usize;
        let h = backend.extent().height as usize;
        let left_px = pixel_at(&pixels, w, w / 4, h / 2);
        let right_px = pixel_at(&pixels, w, 3 * w / 4, h / 2);
        println!("indexed atlas: left={left_px:?} right={right_px:?}");
        assert_eq!(
            left_px,
            readback_texel(&backend, [255, 0, 0, 255]),
            "the left indexed quad must sample the atlas's red texel"
        );
        assert_eq!(
            right_px,
            readback_texel(&backend, [0, 255, 0, 255]),
            "the right indexed quad must sample the atlas's green texel"
        );
    }

    /// M3′ test 5a: an index offset that is not a multiple of the index type's
    /// size is refused before any Vulkan command.
    #[test]
    #[serial]
    fn draw_indexed_rejects_misaligned_offset() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &flat_config(),
            )
            .expect("pipeline");
        let vb = backend.create_buffer(&INDEXED_QUAD).expect("vertex buffer");
        let ib = backend
            .create_buffer(&QUAD_INDICES_U16)
            .expect("index buffer");
        let mut frame = backend.acquire_frame().expect("acquire");
        for (ty, offset) in [(crate::IndexType::U16, 1u32), (crate::IndexType::U32, 2)] {
            let err = backend
                .draw_indexed(
                    &mut frame,
                    &pipeline,
                    &vb,
                    &ib,
                    crate::IndexRange {
                        ty,
                        offset,
                        count: 3,
                    },
                )
                .expect_err("a misaligned index offset must be rejected");
            assert!(
                matches!(err, GraphicsError::InvalidDraw { .. }),
                "expected InvalidDraw for {ty:?} offset {offset}, got {err:?}"
            );
        }
    }

    /// M3′ test 5b: an index range that runs past the end of the index buffer
    /// is refused before any Vulkan command.
    #[test]
    #[serial]
    fn draw_indexed_rejects_index_overrun() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &flat_config(),
            )
            .expect("pipeline");
        let vb = backend.create_buffer(&INDEXED_QUAD).expect("vertex buffer");
        let ib = backend
            .create_buffer(&QUAD_INDICES_U16)
            .expect("index buffer");
        let mut frame = backend.acquire_frame().expect("acquire");
        // 12 bytes of indices: u16 offset 8 + 6 indices = 20; u32 count 4 = 16.
        for (ty, offset, count) in [
            (crate::IndexType::U16, 8u32, 6u32),
            (crate::IndexType::U32, 0, 4),
        ] {
            let err = backend
                .draw_indexed(
                    &mut frame,
                    &pipeline,
                    &vb,
                    &ib,
                    crate::IndexRange { ty, offset, count },
                )
                .expect_err("an index range past the buffer end must be rejected");
            assert!(
                matches!(err, GraphicsError::InvalidDraw { .. }),
                "expected InvalidDraw for {ty:?} offset {offset} count {count}, got {err:?}"
            );
        }
    }

    /// M3′ test 5c: a zero-index draw records no work and is refused.
    #[test]
    #[serial]
    fn draw_indexed_rejects_zero_indices() {
        let Some(ctx) = rig() else { return };
        let backend = ctx.backend();
        let pipeline = backend
            .compile_render_pipeline(
                "vs_main",
                crate::kernels::FLAT_TRIANGLE_VERT,
                "fs_main",
                crate::kernels::FLAT_TRIANGLE_FRAG,
                &flat_config(),
            )
            .expect("pipeline");
        let vb = backend.create_buffer(&INDEXED_QUAD).expect("vertex buffer");
        let ib = backend
            .create_buffer(&QUAD_INDICES_U16)
            .expect("index buffer");
        let mut frame = backend.acquire_frame().expect("acquire");
        let err = backend
            .draw_indexed(
                &mut frame,
                &pipeline,
                &vb,
                &ib,
                crate::IndexRange {
                    ty: crate::IndexType::U16,
                    offset: 0,
                    count: 0,
                },
            )
            .expect_err("index count == 0 must be rejected");
        assert!(
            matches!(err, GraphicsError::InvalidDraw { .. }),
            "expected InvalidDraw, got {err:?}"
        );
    }

    /// M3′ test 6: the index-type mapping (the `to_vk_input_rate` precedent).
    /// Device-free — this is a pure mapping.
    #[test]
    fn index_type_maps_to_vulkan_index_type() {
        assert_eq!(
            to_vk_index_type(crate::IndexType::U16),
            vk::IndexType::UINT16
        );
        assert_eq!(
            to_vk_index_type(crate::IndexType::U32),
            vk::IndexType::UINT32
        );
    }
}

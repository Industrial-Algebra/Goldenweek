// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

// Mirrors the cfg of `goldenweek::vulkan` (not macOS).
#![cfg(all(feature = "vulkan", not(target_os = "macos")))]

//! Goldenweek's indexed-drawing example (M3′, the M3 follow-on), in runnable
//! form: four SHARED vertices and six `u16` indices describe a full-viewport
//! quad, drawn with `draw_indexed` and *verified by pixel readback* — every
//! pixel must be magenta.
//!
//! The quad is the sprite shape the indexed path exists for: the vertex
//! stream is geometry only, and the index stream says which vertex each
//! triangle corner uses. `IndexRange` carries the element width, the byte
//! offset (0 here), and the index count — the index count IS the draw count,
//! which is why the indexed calls take no `vertex_count`.
//!
//! Run (feature-gated; see ADR 0002 for the driver matrix and pinning
//! rationale):
//!
//! ```sh
//! cargo run --features vulkan --example indexed
//! # Pin a specific device (default "Intel" — the headless-capable path):
//! GOLDENWEEK_TEST_DEVICE=intel cargo run --features vulkan --example indexed
//! ```

use std::process::ExitCode;

use ash::Entry;
use ash::vk::Handle;
use goldenweek::kernels::{FLAT_TRIANGLE_FRAG, FLAT_TRIANGLE_VERT};
use goldenweek::vulkan::{HeadlessSurface, VulkanBackend};
use goldenweek::{
    CullMode, IndexRange, IndexType, PipelineConfig, SurfaceHandle, Topology, VertexAttribute,
    VertexBindingLayout, VertexFormat, VertexInputRate,
};
use zunesha::InitRequest;

/// The four shared vertices of a full-viewport quad (`x, y` per vertex,
/// NDC). The quad is TWO triangles over the SAME four vertices — the reason
/// an index buffer exists at all.
const QUAD_VERTICES: [f32; 8] = [
    -1.0, -1.0, // 0: bottom-left
    1.0, -1.0, // 1: bottom-right
    -1.0, 1.0, // 2: top-left
    1.0, 1.0, // 3: top-right
];

/// Six indices: triangles (0, 1, 2) and (2, 1, 3) — 6 indices for 4 vertices
/// (a non-indexed draw of the same quad needs 12 vertex slots).
const QUAD_INDICES: [u16; 6] = [0, 1, 2, 2, 1, 3];

fn main() -> ExitCode {
    // Same pin convention as the test rig (ADR 0002): default to the
    // headless-capable Mesa path; skip — not fail — when there is no device.
    let hint = std::env::var("GOLDENWEEK_TEST_DEVICE").unwrap_or_else(|_| "Intel".into());
    let request = InitRequest::prefer_graphics().with_device_hint(hint);
    let device = match zunesha::init_with(request) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("indexed: no Vulkan device ({e}) — nothing to do on this host");
            return ExitCode::SUCCESS;
        }
    };

    // Headless surface over the device's instance. Locals drop in reverse
    // declaration order, so the surface dies before the device (the instance
    // must outlive the surface).
    let entry = unsafe { Entry::load() }.expect("vulkan loader");
    let surface = match unsafe { HeadlessSurface::new(&entry, &device.raw_instance()) } {
        Ok(s) => s,
        Err(e) => {
            eprintln!("indexed: headless surface unavailable ({e}) — see ADR 0002");
            return ExitCode::SUCCESS;
        }
    };

    let handle = SurfaceHandle::VulkanSurface {
        surface: surface.handle().as_raw() as usize as *mut std::ffi::c_void,
    };
    let backend = match VulkanBackend::new(&device, handle) {
        Ok(b) => b,
        Err(e) => {
            eprintln!(
                "indexed: backend init failed ({e}) — driver may stub headless swapchains (ADR 0002)"
            );
            return ExitCode::SUCCESS;
        }
    };

    // The flat pipeline: passthrough vec2 positions, flat magenta output. The
    // INDEX buffer is not a vertex binding — the config still describes the
    // vertex stream only (binding 0, stride 8).
    let config = PipelineConfig {
        topology: Topology::TriangleList,
        cull_mode: CullMode::None,
        depth: None,
        blend: None,
        vertex_bindings: vec![VertexBindingLayout {
            stride: 8,
            rate: VertexInputRate::Vertex,
            attributes: vec![VertexAttribute {
                location: 0,
                offset: 0,
                format: VertexFormat::Float32x2,
            }],
        }],
    };
    let pipeline = match backend.compile_render_pipeline(
        "vs_main",
        FLAT_TRIANGLE_VERT,
        "fs_main",
        FLAT_TRIANGLE_FRAG,
        &config,
    ) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("indexed: pipeline compile failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    let vertices = match backend.create_buffer(&QUAD_VERTICES) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("indexed: vertex buffer failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    let indices = match backend.create_buffer(&QUAD_INDICES) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("indexed: index buffer failed: {e}");
            return ExitCode::FAILURE;
        }
    };

    let mut frame = match backend.acquire_frame() {
        Ok(f) => f,
        Err(e) => {
            eprintln!("indexed: acquire failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    // Six `u16` indices from byte offset 0 — the index count is the draw count.
    let index = IndexRange {
        ty: IndexType::U16,
        offset: 0,
        count: QUAD_INDICES.len() as u32,
    };
    if let Err(e) = backend.draw_indexed(&mut frame, &pipeline, &vertices, &indices, index) {
        eprintln!("indexed: draw_indexed failed: {e}");
        return ExitCode::FAILURE;
    }

    // Verify BEFORE presenting: presented-image contents are not guaranteed
    // to survive the WSI (ADR 0002) — read_pixels flushes the render itself.
    let pixels = match backend.read_pixels(&frame) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("indexed: readback failed: {e}");
            return ExitCode::FAILURE;
        }
    };
    if let Err(e) = backend.present(frame) {
        eprintln!("indexed: present failed: {e}");
        return ExitCode::FAILURE;
    }
    let w = backend.extent().width as usize;
    let h = backend.extent().height as usize;
    assert_eq!(pixels.len(), w * h * 4, "tightly packed w*h*4 bytes");

    // Magenta is channel-order-symmetric (ADR 0002), so the assertion holds
    // under both B8G8R8A8 and R8G8B8A8 swapchains.
    let magenta = pixels
        .chunks_exact(4)
        .filter(|c| c[0] == 255 && c[1] == 0 && c[2] == 255)
        .count();
    println!("indexed: {magenta} / {} pixels magenta", w * h);
    if magenta != w * h {
        eprintln!(
            "indexed: the full-viewport indexed quad covered {magenta} of {} pixels — verification FAILED",
            w * h
        );
        return ExitCode::FAILURE;
    }
    println!("indexed: verified — 4 vertices + 6 u16 indices covered the whole {w}x{h} frame");
    ExitCode::SUCCESS
}

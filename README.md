# Goldenweek

[![CI](https://github.com/Industrial-Algebra/Goldenweek/actions/workflows/ci.yml/badge.svg)](https://github.com/Industrial-Algebra/Goldenweek/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](./LICENSE)

Thin GPU **graphics** abstraction for the Industrial Algebra ecosystem.

> Render pipelines, frames, and presentation. Compute stays in
> [`borsalino`](https://crates.io/crates/borsalino).

## Documentation

- **[docs/architecture.md](docs/architecture.md)** — purpose, the graphics surface, and relationship to Zunesha.
- **[docs/adr/0001 — Graphics surface and scope](docs/adr/0001-graphics-surface-and-scope.md)** — the v0.1 refusal list and rationale.

## Documentation

- **[Book](book/src/SUMMARY.md)** (deployed at release) — concepts, guide, API map, design, examples.
- **[docs/architecture.md](docs/architecture.md)** — purpose, the graphics surface, and relationship to Zunesha.
- **[ADR 0001 — Graphics surface and scope](docs/adr/0001-graphics-surface-and-scope.md)** — the v0.1 refusal list and rationale.
- **[ADR 0002 — Headless verification and device pinning](docs/adr/0002-headless-verification-and-device-pinning.md)** — how the examples verify themselves.
- **[Roadmap](docs/ROADMAP.md)** and **[Critique](book/src/design/critique.md)** — what v0.1.0 delivers and what is honestly weak.

## Examples

```bash
cargo run --features vulkan --example triangle   # magenta triangle, verified by readback
cargo run --features vulkan --example textured   # textured quad, 4 distinct quadrant texels
cargo run --features vulkan --example instanced  # one draw call, 4 per-instance quads
```

Every example *verifies itself* by pixel readback (ADR 0002) — no
"it probably rendered" exits.

## Feature flags

| Feature | Effect | Platform |
|---|---|---|
| *(default: none)* | trait + opaque handles + `NoBackendStub` — every operation returns `NoBackend` | all |
| `vulkan` | the complete Vulkan backend (via `ash` FFI over the shared Zunesha device) | Linux, Windows |
| `metal` | 🚧 M0–M1′ landed — frame loop + verified readback, pipeline compile + vertex buffers; draw M2′ | macOS |

The zero-copy import seam requires **zunesha ≥ 0.3** (substrate-side
`owns_buffer` provenance check).

Goldenweek is the graphics sibling of
[Borsalino](https://github.com/Industrial-Algebra/Borsalino). Where Borsalino
is a minimal, synchronous **compute** abstraction over Metal and Vulkan,
Goldenweek applies the same discipline to **rendering**:

- Author WGSL vertex + fragment shaders.
- Compile a render pipeline.
- Acquire a frame, draw into it, present it to a surface.
- No windowing. No scene graph. No materials. No async runtime.

The graphics surface is necessarily stockier than compute's — presentation,
render passes, and pipeline state are irreducible — but the *philosophy* is
Borsalino's: opaque-handle backend isolation, WGSL-first via
[naga](https://github.com/gfx-rs/wgpu/tree/trunk/naga), synchronous by default,
and a documented refusal list that defines the scope.

## Quick Start

```rust,ignore
// cfg(feature = "vulkan") — construction borrows the shared Zunesha device
// (ADR 0001: one device, shared with Borsalino's compute).
let device = zunesha::vulkan::VulkanDevice::init_with(
    zunesha::InitRequest::prefer_graphics(),
)?;

// Caller provides the platform surface (see SurfaceHandle docs) —
// Goldenweek never owns a window.
let gpu = goldenweek::init(&device, surface)?;

let pipeline = gpu.compile_render_pipeline(
    "vs_main", goldenweek::kernels::FLAT_TRIANGLE_VERT,
    "fs_main", goldenweek::kernels::FLAT_TRIANGLE_FRAG,
    &PipelineConfig::default(),
)?;

let vertices = gpu.create_buffer(&[
    0.0f32, 0.5,   // top
   -0.5f32, -0.5,  // bottom-left
    0.5f32, -0.5,  // bottom-right
])?;

let mut frame = gpu.acquire_frame()?;
gpu.draw(&mut frame, &pipeline, &vertices, 3)?;
gpu.present(frame)?;
```

## Relation to Borsalino

| | Borsalino | Goldenweek |
|---|---|---|
| **Domain** | GPU compute | GPU graphics |
| **Shader stages** | `@compute` | `@vertex` + `@fragment` |
| **Surface** | n/a (no presentation) | `SurfaceHandle` (caller-owned) |
| **Backends** | Metal (`objc` FFI), Vulkan (`ash`) | Metal (`objc` FFI), Vulkan (`ash`) |
| **Translation** | WGSL → MSL / SPIR-V via naga | WGSL → MSL / SPIR-V via naga |
| **Device model** | borrows the shared Zunesha device | borrows the shared Zunesha device |
| **Default** | synchronous dispatch | synchronous frame loop |

The two are **parallel** render/compute libraries over the **same shared
substrate** — compute→render interop (a buffer Borsalino filled bound as a
Goldenweek vertex buffer, zero-copy) falls out of the shared device, not
out of a bridge — see [Architecture](#architecture) and
[Zunesha ADR 0001](https://github.com/Industrial-Algebra/Zunesha/blob/develop/docs/adr/0001-shared-device-substrate.md).

## Backends

| Backend | Platform | Feature | Status |
|---|---|---|---|
| Metal | macOS (Apple Silicon) | `metal` | 🚧 M1′: pipeline compile + vertex buffers (`MTL_SHADER_VALIDATION=1` clean); draw pending (M2′) |
| Vulkan | Linux, Windows | `vulkan` | ✅ v0.1 — swapchain, pipeline, draw, verified readback |
| Stub | Any | (none) | ✅ `NoBackendStub` — safe fallback |

v0.1 ships the trait, opaque handle types, and the stub. Both backends hand-roll
their FFI (no `wgpu`) to match Borsalino's auditability — a deliberate choice
that accepts graphics' larger raw-FFI surface in exchange for full control and
character fidelity.

## Design refusals (v0.1)

Goldenweek follows IA Design Principle 4 (Architectural Refusal) — each refusal
collapses complexity and is reversible only via a documented ADR:

| # | Refusal | Rationale |
|---|---|---|
| 1 | **No windowing.** Accept an external `SurfaceHandle`. | Keeps Goldenweek a pure device library; the caller owns the window. |
| 2 | **No `wgpu` dependency.** Hand-roll Metal/Vulkan FFI. | Maximum auditability; true Borsalino lineage. |
| 3 | **No scene graph, no materials, no text/font.** | Those belong to Miriami (the framework layer). Goldenweek is the dumb device layer. |
| 4 | **No async-by-default.** Synchronous `acquire → draw → present`. | Matches Borsalino's dispatch model and the WASM-host story in Baedeker. |
| 5 | **No stencil or multisample at v0.1** — depth testing and color blending ship via `PipelineConfig::depth` / `PipelineConfig::blend` (increment 6). | Depth + blending landed with hardware-verified tests; stencil/MSAA remain for later increments. |
| 6 | **No textures at v0.1.** | Grow by proven need. |

> **v0.1.0 status update:** refusals 5 and 6 have since been reversed by
> proven need through the ADR process — textures and sampled images (M1)
> and depth/blending shipped; instanced draws and the zero-copy import
> seam (M3) landed with the same discipline. The refusal *table* stays:
> each reversal is a recorded decision, not a scope drift. Stencil/MSAA
> and windowing remain refused.

## Architecture

```
GraphicsBackend trait
    │
    ├── (v0.2) MetalBackend     (metal.rs)
    │   ├── naga WGSL → MSL translation (vertex + fragment)
    │   └── objc_msgSend FFI
    │
    ├── (v0.2) VulkanBackend    (vulkan.rs)
    │   ├── naga WGSL → SPIR-V translation (vertex + fragment)
    │   └── ash FFI (Vulkan 1.3): swapchain + render pass + graphics pipeline
    │
    └── NoBackendStub           (lib.rs) — returns NoBackend for all ops
```

Opaque handle types (`RenderPipeline`, `GpuBuffer`, `Frame`) carry raw pointers
and backend-specific drop functions — no coupling between `lib.rs` and the
backend modules, exactly as in Borsalino.

### Ecosystem placement

```
                 ┌─────────────┐
                 │   Miriami   │  trans-graphical rendering framework (future)
                 └──────┬──────┘
                        │ GraphicsBackend (lowers onto)
              ┌─────────┴─────────┐
              │                   │
       ┌──────┴──────┐     ┌──────┴──────┐
       │  Baedeker   │     │ (native app)│
       │  (WASM host)│     └─────────────┘
       └──────┬──────┘
              │ adapter crate + host trait + WASM ABI
              │   (mirrors baedeker-borsalino / baedeker-gpu)
   ┌──────────┴──────────┐
   │                     │
┌──┴────────┐     ┌──────┴──────┐
│ Borsalino │     │  Goldenweek │
│ (compute) │     │  (graphics) │
└───────────┘     └─────────────┘
```

## License

Apache-2.0. Copyright (C) 2026 Industrial Algebra.

Contributors must sign the [CLA](https://github.com/Industrial-Algebra/.github/blob/main/CLA.md).

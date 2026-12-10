# API Reference

The public surface in one page — rustdocs are the authority
(`cargo doc --open`); this is the map.

## Types

| Type | Role |
|---|---|
| `GraphicsBackend` | the trait every backend implements |
| `VulkanBackend` | the Vulkan implementation (feature `vulkan`, Linux/Windows) |
| `NoBackendStub` | the null backend — every operation returns `NoBackend` |
| `RenderPipeline` | compiled pipeline (opaque handle) |
| `GpuBuffer` | vertex / index / instance data (opaque handle) |
| `Texture` | immutable sampled RGBA8 image (opaque handle) |
| `Frame` | exclusive recording grant until present |
| `SurfaceHandle` | caller-owned surface, raw platform handle inside |

## Configuration

- `PipelineConfig` — topology, cull mode, `vertex_bindings: Vec<VertexBindingLayout>`
- `VertexBindingLayout` — `{ stride, rate, attributes }`; rate is
  `VertexInputRate::{Vertex, Instance}`
- `VertexAttribute` — `{ location, offset, format }`
- `IndexRange` — `{ ty: IndexType, offset, count }` for an indexed draw;
  `IndexType::{U16, U32}`, `offset` in bytes, `count` in indices
- `TextureDesc`, `FilterMode`

## Operations

- `init(&device, &surface)` — borrow both, own neither
- `compile_render_pipeline(vs_entry, vs_src, fs_entry, fs_src, &config)`
- `create_buffer(&data)` / `create_texture(&desc, &data, filter)`
- `import_zunesha_buffer(&device, buffer)` (feature `vulkan`)
- `acquire_frame()` / `draw` × 8 / `present(frame)` — the 2×2×2 draw matrix
  (plain/instanced × untextured/textured × non-indexed/indexed)
- `recreate_swapchain(...)` — format-stable resize; refuses on format
  change with a full explanation

## Errors

`GraphicsError`: `NoBackend`, `InitFailed`, `SurfaceUnavailable`,
`RecreateRefused`, `InvalidArgument`, `ShaderCompilation`, ... and
`ImportRejected { message, buffer }` — the non-consuming import
rejection (vulkan feature only).

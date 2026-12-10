# M1′ — MetalBackend: pipeline compile + vertex buffers + validation (generation contract)

**Status: RECORD.** This file is the generation contract for milestone M1′ of the
Metal arc (`docs/plans/2026-11-29-metal-arc-handoff.md`). The implementer (a
deepseek dispatch) receives this file **and nothing else about intent**: every
decision is settled here, every FFI constant is probed here. Deviations are
findings, not improvements.

M0 (`docs/plans/2026-11-30-metal-m0-frame-readback.md`, PR #22, merged) proved
the frame loop and readback. M1′ proves that a WGSL vertex/fragment pair
compiles into a `MTLRenderPipelineState` with the **same validation semantics
as Vulkan**, and that the validation layer is **one shared module**, not two
copies that drift.

## What M1′ proves

1. `compile_render_pipeline` on Metal returns a [`RenderPipeline`] whose
   `raw` is a `MTLRenderPipelineState` (+1, released by `drop_fn`), produced
   from `PipelineOptions::entry_point: Some((stage, name))` MSL.
2. The three validation rules — **locations exact-set, arity, stride** — are
   byte-for-byte the same rules Vulkan enforces, because they are the **same
   functions**, extracted from `src/vulkan.rs` into `src/reflect.rs`.
3. `create_buffer` returns a [`GpuBuffer`] whose `raw` is a `MTLBuffer` with
   the bytes actually resident (`contents()` memcmp round-trip), because a
   pipeline with nothing to draw is unverifiable and M2′'s examples need it.
4. `MTL_SHADER_VALIDATION=1` produces **zero** validation findings — the
   M1′ gate that corresponds to M0's `MTL_DEBUG_LAYER=1` gate.

Not in M1′: `draw` (M2′ — needs the render encoder, depth, blend), textures
(M3′), instancing (M4′). The `draw*` stubs stay `Err(NoBackend) // M2′`.

## Probed facts (Hantaro, 2026-12-01 — do not re-derive; trust these)

> **RECORD — corrections found in Phase B (verified by header; see PR #25).**
> The enum tables, the naga-27 API shape, the `@location → [[attribute(N)]]`
> identity, the NSString trap, and "no padding" below WERE observed and
> stand. The **object-model** claims were NOT — they were written from
> memory under this same heading, and five were wrong:
> `MTLVertexAttributeDescriptor` has **no `attributeIndex` property** (the
> array slot is the index); the layout/attribute descriptors have **no class
> factories** (their arrays vend them via `objectAtIndexedSubscript:`, and
> take `setObject:atIndexedSubscript:`, not `atIndex:`); **`cullMode` is
> render-encoder state**, not pipeline-descriptor state (M2′'s `draw`);
> `inputPrimitiveTopology` takes **`MTLPrimitiveTopologyClass`** (0–3), not
> `MTLPrimitiveType`; and class factories are **+0** (pool-owned — releasing
> one SIGSEGVs at drain), which M0's code already relied on. Also,
> `BufferCreationFailed`'s `#[error]` was already correct at this base. The
> implementation follows the headers. Lesson recorded as invariant 6 in the
> arc handoff: every selector and property named as a fact gets grepped from
> the header first. The Phase B code blocks below are kept as the record of
> what was dispatched, **not** as a reference — read `src/metal.rs`.

Established by `/tmp/m1probe` (naga 27.0.3 + objc 0.2 against the M5's Metal
3.1 device) **before** this contract. The enum/API/identity items were
observed, not inferred.

### naga 27 MSL writer — the exact API (it differs from older naga)

- `naga::back::msl::write_string(module, info, options, pipeline_options)`
  takes **4 arguments** and **returns** `Result<(String, TranslationInfo), Error>`.
  There is no `&mut String` out-param and no `Option<&PipelineOptions>`.
- `msl::Options { lang_version: (u8, u8), ..Default::default() }` — the
  version is a **tuple** `(3, 1)`; there is no `msl::LanguageVersion` enum.
- `msl::PipelineOptions { entry_point: Some((stage, name)), ..Default::default() }`
  — `entry_point` is `Option<(ShaderStage, String)>`. **Render MSL needs it
  set** (it is what makes naga emit `[[vertex]]`/`[[fragment]]`). Borsalino
  passes `PipelineOptions::default()` because compute has no entry attributes;
  copying Borsalino here would be wrong.

### What naga emits for a render pair (observed output)

For WGSL `struct Vin { @location(0) pos: vec2<f32>, @location(1) col: vec3<f32> }`
as the `@vertex` argument, naga emits:

```metal
struct vs_mainInput {
    metal::float2 pos [[attribute(0)]];
    metal::float3 col [[attribute(1)]];
};
vertex vs_mainOutput vs_main(vs_mainInput varyings [[stage_in]]) { … }
```

- **`@location(N)` → `[[attribute(N)]]` is the identity map.** Metal's own
  reflection confirms it: `MTLFunction.vertexAttributes` reports
  `attributeIndex=0 name=pos`, `attributeIndex=1 name=col`. So
  `MTLVertexAttributeDescriptor.attributeIndex = attribute.location` — **no
  remapping table, no per-stage map.** Set `attributeIndex` to the WGSL
  location directly.
- **Entry names are preserved** (`vs_main`, `fs_main`): `functionNames` on the
  compiled `MTLLibrary` lists exactly the entry name. `newLibraryWithSource:`
  → `newFunctionWithName:` with the entry name finds it.
- `@builtin(position)` → `[[position]]`; fragment `@location(0)` →
  `[[color(0)]]`; varyings → `[[user(locN), center_perspective]]`. The
  rasteriser's stage in/out linking is naga-consistent across the pair.
- **naga also emits a padded internal struct** (`struct Vin { float2 pos;
  char _pad1[8]; float3 col; }`) for the *function-body* value. This is NOT
  the vertex-buffer layout. **Never infer stride or offsets from it** —
  they come from `VertexBindingLayout` (`stride`, `attributes[].offset`),
  exactly as on Vulkan.
- **The MSL compiles through `MTLLibrary` as-is.** No fixup is needed for the
  render path. Borsalino's `naga_msl_fixup()` exists for *compute* MSL
  (`device type_N&` buffer references, `_mslBufferSizes`); a pipeline with no
  buffers-in-shader does not trigger it. **Do not port the fixup.** If a
  future milestone's shader makes `MTLLibrary` reject naga output, that is a
  new probed fact and a new contract decision — not licence to add the fixup
  speculatively here.

### The NSString trap (cost one probe round; will cost the dispatch one too)

`msg_send![class!(NSString), stringWithUTF8String: s.as_ptr()]` on a Rust
`&str` **reads past the end of the slice** — Rust string literals are not
NUL-terminated, and the ObjC factory reads until a NUL. Observed symptom:
`newFunctionWithName:` returned **null** for a name `functionNames` had just
listed, because the NSString was actually `"vs_main\nstruct Fin { …"` glued
to the next static. **Every** `&str` crossing into ObjC goes through
`CString::new(s)` first (and a NUL inside is a `CompileFailed`, as Vulkan
already does for entry names). This applies to entry names **and** to the
shader source passed to `newLibraryWithSource:`.

### FFI constants (from the Metal framework headers, `MTLVertexDescriptor.h`,
### `MTLRenderCommandEncoder.h`, `MTLRenderPipeline.h`)

| Constant | Value |
|---|---|
| `MTLVertexFormatFloat2` | 29 |
| `MTLVertexFormatFloat3` | 30 |
| `MTLVertexFormatFloat4` | 31 |
| `MTLPrimitiveTypePoint` | 0 |
| `MTLPrimitiveTypeLine` | 1 |
| `MTLPrimitiveTypeLineStrip` | 2 |
| `MTLPrimitiveTypeTriangle` (= TriangleList) | 3 |
| `MTLPrimitiveTypeTriangleStrip` | 4 |
| `MTLCullModeNone` | 0 |
| `MTLCullModeFront` | 1 |
| `MTLCullModeBack` | 2 |
| `MTLVertexStepFunctionConstant` | 0 |
| `MTLVertexStepFunctionPerVertex` | 1 |
| `MTLVertexStepFunctionPerInstance` | 2 |
| `MTLStorageModeShared` (`options: 0`) | 0 |

**Careful with `MTLVertexStepFunction`: `Constant` is 0, `PerVertex` is 1** —
the obvious "PerVertex = 0" is wrong (the first draft of this contract had
it; the headers caught it). A wrong value here is a *silently wrong draw*
(every vertex reading element 0), not a crash.

These are `NS_ENUM` (`NSInteger`/`NSUInteger`) — passed by value as `usize`
in `msg_send!`, like the enum arguments M0 already passes. `MTLCreateSystemDefaultDevice`
is a **C function**, not a class — but M1′ never calls it (the device is
borrowed from Zunesha, per the device model); noted only so nobody
`class!`-loads it.

### Object lifecycle (same rules M0 established)

- `newLibraryWithSource:options:error:` returns **+1** (it is a `new*` method).
  Release it after `newFunctionWithName:` has produced the vertex and fragment
  functions (those are also +1 each).
- `newRenderPipelineStateWithDescriptor:options:error:` returns **+1**.
- `newBufferWithLength:options:` returns **+1**.
- `[[MTLVertexDescriptor vertexDescriptor]]`, `[[MTLVertexAttributeDescriptor attributeDescriptor]]`,
  `[[MTLRenderPipelineDescriptor renderPipelineDescriptor]]` (`new*`/class
  factories) return **+1** in objc 0.2's manual accounting. Release what you
  do not hand to a longer-lived owner. The **pipeline state is the only +1
  that outlives the function** — it is what `RenderPipeline.raw` carries.
- `MTLStorageModeShared` for the vertex buffer: its `contents` must be
  directly writable and readable from the CPU (that is what makes the
  `memcmp` round-trip test possible). Drawables are `Private` (M0); buffers
  for M1′ are `Shared`.

## Design decisions (settled — do not re-litigate)

**D1 — Shared validation module, extracted by move.** The three functions
`vertex_stage_input_locations`, `collect_struct_locations`,
`validate_vertex_bindings` move **verbatim** from `src/vulkan.rs` to a new
`src/reflect.rs` (always compiled, no feature gate — it depends only on
`naga`, `GraphicsError`, and std). `vulkan.rs` imports them from
`crate::reflect`. This is the handoff's "reflection helper extracted to
shared module (coordinate with Rindler)" item, and it is **Phase A** of this
contract: a separate, tiny PR so the Rindler session (which owns
`vulkan.rs`) sees exactly a move-and-import diff with zero semantic change.
Metal's `compile_render_pipeline` calls the **same** functions — the
"exact-set" rule cannot drift because there is one copy.

**D2 — Validation order mirrors Vulkan exactly.** `validate_vertex_bindings`
first (arity/stride/duplicates), then `vertex_stage_input_locations` and the
exact-set comparison, then — and only then — any Metal work. Mismatch →
`GraphicsError::InvalidArgument { message }` with Vulkan's message text
minus its `(VUID Input-07904)` suffix — the Metal message ends at the binding
set. (Review r2 of Phase A, P3: the suffix goes not merely because it cites
another API's spec, but because the exact-set check is **stricter than that
VUID** — 07904 forbids a shader input the bindings don't describe; the
converse half, a binding with no shader input, is Goldenweek's own dead-data
rule. Metal has no named equivalent either way. State the rule as ours, not
as a spec citation.) Checked before any GPU work, so a bad pipeline costs no
compilation.

**D3 — Vertex descriptor from the bindings, never from the shader.**
`MTLVertexDescriptor.layouts[i]` ← `stride` from `VertexBindingLayout` (the
binding list index is the Metal buffer index), `.attributes[N]` ←
`{ attributeIndex: location, bufferIndex: i, offset, format }`. The
attribute→format table is `Float32x2/3/4 → 29/30/31` — the only three
formats `VertexFormat` has; an exhaustive `match` with no wildcard.

**D4 — Pipeline descriptor is the flat-triangle slice.** `vertexFunction`,
`fragmentFunction`, `vertexDescriptor`, `colorAttachments[0].pixelFormat =
MTLPixelFormatBGRA8Unorm (80)`, and `inputPrimitiveTopology`/`cullMode` from
`PipelineConfig`. **Depth and blend are not set** (M2′): a `PipelineConfig`
with `depth.is_some()` or `blend.is_some()` is **rejected** with
`InvalidArgument("depth/blend state is M2′ on Metal — not yet supported")`
rather than silently ignored — a dropped depth test is a correctness bug, not
a missing feature. (Vulkan's M0-era behaviour for the same inputs is the
precedent: refuse, don't ignore.)

**D5 — `RenderPipeline` and `GpuBuffer` keep their shapes.** Both are already
`{ raw, drop_fn }` opaque handles in `lib.rs`. Metal populates them; **no
change to `lib.rs`'s handle types**. `drop_fn` is `release` (objc 0.2,
`msg_send![obj, release]`) — a plain `fn(*mut c_void)`, no generics.

**D6 — Vertex buffers are `MTLStorageModeShared` + `memcpy` on create.**
`newBufferWithLength:options:` with `options: 0` (which **is** `Shared` /
default cache on Apple Silicon — probed: `contents` is directly writable), then
`memcpy(contents, data)`. No `didModifyRange:` (that is for `Managed`);
`Shared` is CPU-coherent. Length is exactly `data.len() * size_of::<T>()`.
**Do not round up to a multiple of 4** — probed on the M5: `newBufferWithLength:
1` returns a buffer whose `length` is 1 and whose `contents` accepts a
1-byte write. (A draft of this contract asserted a multiple-of-4 rule; it is
not in the headers and is false on this device. Padding would make `len()`
lie about the allocation for no benefit.)

**D7 — Pipeline compile errors are `CompileFailed` for shader faults and
`PipelineFailed` for descriptor faults**, same split as Vulkan: `MTLLibrary`
error → `CompileFailed { stage, entry, message }` with the `NSError`
`localizedDescription`; `newRenderPipelineStateWithDescriptor` error →
`PipelineFailed { message }`.

## Files

| File | Change |
|---|---|
| `src/reflect.rs` | **New (Phase A).** The three functions, verbatim, with their doc comments; `pub(crate)`. Plus their own unit tests (they had none — they were tested only through Vulkan pipeline tests; moving them is the moment to give them a direct contract). |
| `src/vulkan.rs` | **Phase A only.** Delete the three functions; add `use crate::reflect::{validate_vertex_bindings, vertex_stage_input_locations};`. Nothing else. |
| `src/lib.rs` | `mod reflect;` (not `pub` — internal). No other change. |
| `src/metal.rs` | **Phase B.** `compile_render_pipeline`, `create_buffer`, the `drop` for both handles, the vertex-descriptor and pipeline-descriptor builders, the MSL emit, the enum tables. |
| `src/frame.rs` | No change. `FrameInner::Metal { drawable, cmd }` is unchanged; `draw` is M2′. |
| `.github/workflows/ci.yml` | macOS job: add `MTL_SHADER_VALIDATION: 1` alongside `MTL_DEBUG_LAYER`. |
| `README.md`, `CHANGELOG.md` | Metal section: M1′ line; `### Added — Metal backend, M1′`. |

## Phase A — `src/reflect.rs` (exact; separate PR, Rindler-visible)

`src/reflect.rs` begins with the Apache-2.0 SPDX header and this crate-level
doc, then the three functions copied **byte-for-byte** from `vulkan.rs`
lines **78–145** (reflection) and **219–282** (validation) (including their existing doc comments), with the
signature visibility changed from private to `pub(crate)`:

```rust
// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral shader reflection and vertex-layout validation.
//!
//! Extracted from `vulkan.rs` (where it was written and review-hardened
//! through the Vulkan M3 rounds) so the Metal backend enforces the **same**
//! rules with the **same** code: the exact-set location check
//! (VUID-VkGraphicsPipelineCreateInfo-Input-07904 on Vulkan; an
//! `MTLRenderPipelineState` validation failure on Metal — opaque, which is
//! precisely why the pre-check earns its keep on both). Depends on nothing
//! but `naga`, `GraphicsError`, and std.

use crate::error::{GraphicsError, Result};
use crate::{VertexBindingLayout, VertexInputRate};
```

The three functions follow unchanged. **The ranges are exact at `develop` `77b664b`: 78–145 ends at
`collect_struct_locations`'s closing brace; line 147 is `compile_stage`, which
emits SPIR-V and is Vulkan's — it does NOT move. 219–282 is
`validate_vertex_bindings` from its doc comment to its closing brace; 284 is
`to_vk_compare`.** **The only edits permitted during the move:** `fn` →
`pub(crate) fn`, and the `use` lines above. If a function
needs any other change to compile in the new location, **stop** — that is a
finding, not a move.

Tests to add in `src/reflect.rs` (RED first; the move is where they are born):

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{VertexAttribute, VertexFormat};

    fn bindings(list: &[(u32, VertexInputRate, &[u32])]) -> Vec<VertexBindingLayout> {
        list.iter().map(|(stride, rate, locs)| VertexBindingLayout {
            stride: *stride,
            rate: *rate,
            attributes: locs.iter().map(|l| VertexAttribute { location: *l, offset: 0, format: VertexFormat::Float32x2 }).collect(),
        }).collect()
    }

    #[test]
    fn direct_location_arguments_are_collected() {
        let src = "@vertex fn vs_main(@location(0) p: vec3<f32>, @location(2) q: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }";
        assert_eq!(vertex_stage_input_locations("vs_main", src).unwrap(), [0, 2].into_iter().collect());
    }

    #[test]
    fn struct_input_locations_are_flattened_including_nested() {
        let src = r#"
            struct Inner { @location(3) a: f32, }
            struct Vin { @location(0) p: vec2<f32>, inner: Inner, @location(1) q: vec3<f32> }
            @vertex fn vs_main(v: Vin) -> @builtin(position) vec4<f32> { return vec4<f32>(v.p, 0.0, 1.0); }"#;
        assert_eq!(vertex_stage_input_locations("vs_main", src).unwrap(), [0, 1, 3].into_iter().collect());
    }

    #[test]
    fn builtin_inputs_are_not_locations() {
        let src = "@vertex fn vs_main(@builtin(vertex_index) i: u32, @location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 0.0, 1.0); }";
        assert_eq!(vertex_stage_input_locations("vs_main", src).unwrap(), [0].into_iter().collect());
    }

    #[test]
    fn missing_entry_is_an_empty_set_not_an_error() {
        // Parsing succeeds; no entry matches → empty. The exact-set check
        // then rejects (bindings non-empty vs shader empty) — the error is
        // reported there, with both sets in the message.
        let src = "@vertex fn other(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 0.0, 1.0); }";
        assert_eq!(vertex_stage_input_locations("vs_main", src).unwrap(), std::collections::BTreeSet::new());
    }

    #[test]
    fn malformed_wgsl_is_compile_failed() {
        let err = vertex_stage_input_locations("vs_main", "this is not wgsl").unwrap_err();
        assert!(matches!(err, GraphicsError::CompileFailed { stage, .. } if stage == "vertex"));
        assert!(err.to_string().contains("vs_main"));
    }

    #[test]
    fn validate_rejects_two_vertex_rate_bindings() {
        let e = validate_vertex_bindings(&bindings(&[(8, VertexInputRate::Vertex, &[0]), (8, VertexInputRate::Vertex, &[1])])).unwrap_err();
        assert!(matches!(e, GraphicsError::InvalidArgument { .. }));
        assert!(e.to_string().contains("at most one"));
    }

    #[test]
    fn validate_rejects_two_instance_rate_bindings() {
        let e = validate_vertex_bindings(&bindings(&[(16, VertexInputRate::Instance, &[0]), (16, VertexInputRate::Instance, &[1])])).unwrap_err();
        assert!(e.to_string().contains("at most one instance stream"));
    }

    #[test]
    fn validate_rejects_duplicate_locations_across_bindings() {
        let e = validate_vertex_bindings(&bindings(&[(8, VertexInputRate::Vertex, &[0]), (16, VertexInputRate::Instance, &[0])])).unwrap_err();
        assert!(e.to_string().contains("more than once"));
    }

    #[test]
    fn validate_rejects_zero_stride_with_attributes() {
        let e = validate_vertex_bindings(&bindings(&[(0, VertexInputRate::Vertex, &[0])])).unwrap_err();
        assert!(e.to_string().contains("stride 0"));
    }

    #[test]
    fn validate_accepts_one_vertex_one_instance_and_empty() {
        assert!(validate_vertex_bindings(&bindings(&[(8, VertexInputRate::Vertex, &[0]), (16, VertexInputRate::Instance, &[1])])).is_ok());
        assert!(validate_vertex_bindings(&[]).is_ok());
    }
}
```

`src/vulkan.rs`: delete the three functions (lines **78–145** (reflection) and **219–282** (validation) at
`develop` `77b664b`), add the `use` line. **Nothing else.** The existing
Vulkan tests (`bindings_validation_rejects_*`,
`pipeline_rejects_shader_binding_location_mismatch`,
`empty_bindings_compile_with_input_less_shader`) must pass **unchanged** —
they are the proof the move is behaviour-preserving.

Phase A gate: `cargo test --features vulkan,metal` on macOS (22+9 tests),
`cargo test` default, the 4-config Linux cross-check, fmt, clippy
`-D warnings`, doc `-D warnings`. **Zero** diff in `vulkan.rs` beyond the
deletion + import (verify: `git diff --stat` shows `vulkan.rs` net-negative;
`git diff src/vulkan.rs | grep '^+' | grep -v '^+++'` shows only the `use`).

## Phase B — `src/metal.rs` (the M1′ implementation)

### Enum tables (exhaustive, no wildcards)

```rust
/// `VertexFormat` → `MTLVertexFormat` (NS_ENUM values from the headers).
fn to_mtl_vertex_format(f: crate::VertexFormat) -> usize {
    match f {
        crate::VertexFormat::Float32x2 => 29, // MTLVertexFormatFloat2
        crate::VertexFormat::Float32x3 => 30, // MTLVertexFormatFloat3
        crate::VertexFormat::Float32x4 => 31, // MTLVertexFormatFloat4
    }
}

fn to_mtl_topology(t: crate::Topology) -> usize {
    match t {
        crate::Topology::PointList => 0,       // MTLPrimitiveTypePoint
        crate::Topology::LineList => 1,        // MTLPrimitiveTypeLine
        crate::Topology::LineStrip => 2,       // MTLPrimitiveTypeLineStrip
        crate::Topology::TriangleList => 3,    // MTLPrimitiveTypeTriangle
        crate::Topology::TriangleStrip => 4,   // MTLPrimitiveTypeTriangleStrip
    }
}

fn to_mtl_cull_mode(c: crate::CullMode) -> usize {
    match c {
        crate::CullMode::None => 0,  // MTLCullModeNone
        crate::CullMode::Front => 1, // MTLCullModeFront
        crate::CullMode::Back => 2,  // MTLCullModeBack
    }
}
```

### MSL emit

```rust
/// WGSL → MSL via naga, for one stage. The entry point is passed through
/// `PipelineOptions` — that is what makes naga emit `[[vertex]]` /
/// `[[fragment]]` and the `[[attribute(N)]]` mapping (probed: identity).
fn compile_stage_to_msl(
    entry: &str,
    source: &str,
    stage: naga::ShaderStage,
) -> Result<String> {
    let mut frontend = naga::front::wgsl::Frontend::new();
    let module = frontend.parse(source).map_err(|e| GraphicsError::CompileFailed {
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
    let options = naga::back::msl::Options { lang_version: (3, 1), ..Default::default() };
    let pipeline_options = naga::back::msl::PipelineOptions {
        entry_point: Some((stage, entry.to_string())),
        ..Default::default()
    };
    let (msl, _) = naga::back::msl::write_string(&module, &info, &options, &pipeline_options)
        .map_err(|e| GraphicsError::CompileFailed {
            stage: stage_name(stage),
            entry: entry.into(),
            message: format!("MSL lowering: {e:?}"),
        })?;
    Ok(msl)
}

fn stage_name(stage: naga::ShaderStage) -> &'static str {
    match stage {
        naga::ShaderStage::Vertex => "vertex",
        naga::ShaderStage::Fragment => "fragment",
        _ => "compute",
    }
}
```

### Vertex descriptor (D3)

```rust
/// Build an `MTLVertexDescriptor` (+1) from the bindings. Binding list
/// index == Metal buffer index; `attributeIndex` == WGSL location (probed
/// identity). Stride and offsets come from the bindings, NEVER from the
/// shader's internal struct (naga pads that; it is not the buffer layout).
unsafe fn build_vertex_descriptor(bindings: &[crate::VertexBindingLayout]) -> *mut c_void {
    let desc: *mut Object = msg_send![class!(MTLVertexDescriptor), vertexDescriptor];
    for (i, binding) in bindings.iter().enumerate() {
        let layout: *mut Object = msg_send![class!(MTLVertexBufferLayoutDescriptor), vertexBufferLayoutDescriptor];
        let () = msg_send![layout, setStride: binding.stride as u64];
        // Per-instance bindings advance once per instance, not per vertex.
        // (MTLVertexStepFunction: Constant=0, PerVertex=1, PerInstance=2.)
        let step: u64 = match binding.rate {
            crate::VertexInputRate::Vertex => 1,     // MTLVertexStepFunctionPerVertex
            crate::VertexInputRate::Instance => 2,   // MTLVertexStepFunctionPerInstance
        };
        let () = msg_send![layout, setStepFunction: step];
        let layouts: *mut Object = msg_send![desc, layouts];
        let () = msg_send![layouts, setObject: layout atIndex: i];
        let () = msg_send![layout, release];
        for attr in &binding.attributes {
            let a: *mut Object = msg_send![class!(MTLVertexAttributeDescriptor), attributeDescriptor];
            let () = msg_send![a, setFormat: to_mtl_vertex_format(attr.format)];
            let () = msg_send![a, setOffset: attr.offset as u64];
            let () = msg_send![a, setBufferIndex: i];
            let () = msg_send![a, setAttributeIndex: attr.location as u64];
            let attrs: *mut Object = msg_send![desc, attributes];
            let () = msg_send![attrs, setObject: a atIndex: attr.location as usize];
            let () = msg_send![a, release];
        }
    }
    desc as *mut c_void
}
```

### `compile_render_pipeline` (D2, D4, D7)

Order, exactly:

1. `if config.depth.is_some() || config.blend.is_some()` → `InvalidArgument`
   (D4).
2. `validate_vertex_bindings(&config.vertex_bindings)?` (D2).
3. `let shader_locations = vertex_stage_input_locations(vertex_entry, vertex_source)?;`
   collect `binding_locations`; compare; mismatch → `InvalidArgument` with
   Vulkan's text minus the VUID suffix (D2).
4. Entry names → `CString` (NUL inside → `CompileFailed`, as Vulkan).
5. `compile_stage_to_msl` ×2.
6. `newLibraryWithSource:` ×2 with a **real `NSError**`** out-param (a null
   error pointer on failure = uncaught ObjC exception = SIGABRT; M0's
   lesson). On error: read `localizedDescription`, release it, return
   `CompileFailed { stage, entry, message }` (D7). Release the library after
   `newFunctionWithName:` (the functions are +1).
7. Build the vertex descriptor (D3); build the pipeline descriptor:
   `setVertexFunction:`, `setFragmentFunction:`, `setVertexDescriptor:`,
   `colorAttachments[0]` → `setPixelFormat: 80` (`BGRA8Unorm`, M0's fact),
   `setInputPrimitiveTopology:` + `setCullMode:` (D4 tables), **no depth /
   blend keys**.
8. `newRenderPipelineStateWithDescriptor:options:error:` with a real error
   pointer → on error `PipelineFailed { message: localizedDescription }`.
   On success: the state is +1 and is `RenderPipeline.raw`; `drop_fn` is
   `release_state` (a `fn(*mut c_void)` that `release`s). Release the
   descriptor, vertex descriptor, and both functions.

### `create_buffer` (D6)

```rust
fn create_buffer<T: bytemuck::Pod>(&self, data: &[T]) -> Result<crate::GpuBuffer> {
    let bytes = bytemuck::cast_slice(data);
    // options: 0 == MTLStorageModeShared on Apple Silicon (probed: any
    // NON-ZERO length up to maxBufferLength is accepted and `contents` is
    // directly writable; do NOT pad. Zero AND oversized lengths both make the
    // validation layer assert → SIGABRT; both are rejected up front (review
    // r1/r2 P1). The RECORD banner above lists the other corrections.)
    let buf: *mut Object = unsafe { msg_send![self.raw_device, newBufferWithLength: bytes.len() as u64, options: 0] };
    if buf.is_null() {
        return Err(GraphicsError::BufferCreationFailed { message: "newBufferWithLength returned null".into() });
    }
    unsafe {
        let dst: *mut u8 = msg_send![buf, contents];
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
    }
    Ok(crate::GpuBuffer { raw: buf as *mut c_void, len: bytes.len(), drop_fn: release_buffer })
}
```

`GpuBuffer::len()` reports the **payload** length — which is now also the
allocation length, since no padding happens.

**Exact error-variant fields at `develop` `77b664b` (no lookup needed):**
`CompileFailed { stage: &'static str, entry: String, message: String }`,
`PipelineFailed { message: String }`, `BufferCreationFailed { message: String }`,
`InvalidArgument { message: String }`. Hence `stage_name()` returns
`&'static str` (the `stage` field demands it).

**One pre-existing bug to fix in Phase B (one word, same PR, called out in
its body):** `BufferCreationFailed`'s `#[error(...)]` on `develop` reads
*"frame acquisition failed: {message}"* — a copy-paste from `AcquireFailed`.
Phase B constructs this variant for the first time on Metal
(`newBufferWithLength returned null`), and "frame acquisition failed" would
mislead. Change the attribute text to `"buffer creation failed: {message}"`.
No other variant is touched.

## `.github/workflows/ci.yml` (exact — in the macOS job's `env:`)

```yaml
          MTL_DEBUG_LAYER: "1"
          MTL_SHADER_VALIDATION: "1"
```

## Tests (TDD — RED first, GPU tests `#[serial]`, rig-pinned; in `src/metal.rs`'s `tests` module)

The WGSL fixtures — same shape as the probe, one pair, reused:

```rust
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
```

Bindings that match (location set `{0, 1}`): one Vertex-rate binding, stride
20, `pos @0 offset 0 Float32x2`, `col @1 offset 8 Float32x3`.

Device-free (no rig; run on Linux CI too):

1. `compile_stage_to_msl_vertex_emits_attribute_per_location` — MSL for
   `TRIANGLE_VS` contains `[[attribute(0)]]` and `[[attribute(1)]]` and
   `vertex ` and `vs_main(`.
2. `compile_stage_to_msl_fragment_emits_color0` — `[[fragment]]`-form
   (`fragment ` keyword) and `[[color(0)]]`.
3. `to_mtl_*_tables_are_exhaustive` — spot-check the three tables for every
   variant (a `match` with a wildcard would not compile against these
   asserts' exhaustiveness intent; the test documents the values).
4. `compile_stage_to_msl_rejects_bad_wgsl` — `CompileFailed` with the entry
   name in the message.
5. `compile_render_pipeline_rejects_depth_state` / `_blend_state` — `InvalidArgument`
   mentioning M2′, **without a rig** (step 1 precedes all GPU work, so a
   backend is not needed: construct via the stub path? No — `MetalBackend`
   needs a device. **These two are GPU-gated `#[serial]` tests instead**;
   listed here only to keep the rule inventory together.)

GPU (`#[serial]`, `GOLDENWEEK_REQUIRE_METAL=1` must show 0 skipped):

6. `compile_render_pipeline_succeeds_for_matching_bindings` — returns a
   `RenderPipeline` with non-null `raw`.
7. `compile_render_pipeline_rejects_location_mismatch` — bindings `{0}` vs
   shader `{0, 1}` → `InvalidArgument`, message contains `{0, 1}` and `{0}`.
8. `compile_render_pipeline_rejects_depth_state` and
   `compile_render_pipeline_rejects_blend_state` — `InvalidArgument`
   containing `M2′`.
9. `compile_render_pipeline_rejects_missing_entry` — entry `"nope"` →
   `InvalidArgument` from the exact-set check (shader set empty ≠ bindings).
10. `compile_render_pipeline_rejects_malformed_wgsl` — `CompileFailed`.
11. `compiled_pipeline_releases_its_plus_one` — build one, drop it, assert
    `retainCount` **delta** of −1 on the underlying state (M0's r2 rule:
    deltas, not absolutes): capture `retainCount` before drop via a
    `std::mem::forget`-free path (read `raw`'s count, drop the handle, read
    again through a retained alias — retain once, drop handle, assert
    alias shows −1, release alias).
12. `create_buffer_round_trips_bytes` — `create_buffer(&[1.0f32, 2.0, 3.0,
    4.0])`, `contents()` memcmp == the input; `GpuBuffer::len() == 4`.
13. `create_buffer_accepts_odd_byte_lengths` — `&[0u8; 1]` (via a `Pod`
    wrapper) → `len() == 1`, no error, `MTLBuffer.length == 1` — this pins
    the probed "no padding" fact as a test, so a future "round to 4"
    change goes RED (and the comment on D6 explains why).
14. `create_buffer_releases_its_plus_one` — delta −1 on drop.
15. `pipeline_state_retains_functions_until_release` — after
    `compile_render_pipeline` returns, the `MTLFunction`s are released
    (retainCount delta on each alias = −1) while the state is alive.

Every GPU test uses M0's `Rig` (Zunesha `MetalDevice` + headless
`CAMetalLayer`) and `MetalBackend::new`. Mutation proof for each
sensitivity claim (as M0's review loop required): break the rule, watch the
test go RED, restore.

## Constraints

- No new crates. `naga` is already a dependency with `msl-out` **enabled**
  (`Cargo.toml` line 26 — verified; do not re-add).
- `src/reflect.rs` has **no feature gate** and **no `vk::`/`objc::` import**.
  If it needs either, the extraction went wrong.
- `MTL_SHADER_VALIDATION=1` with zero findings is the M1′ gate (alongside
  `MTL_DEBUG_LAYER=1`). A pipeline that compiles but logs a validation
  finding is **not** done.
- The four-config matrix (default / metal / vulkan / vulkan,metal) must stay
  irrefutable — `reflect.rs` being ungated is what makes that easy.
- Apache-2.0 SPDX header on `src/reflect.rs`.
- Tool timeouts are SECONDS (cargo ≤ 600). Pipe outputs.

## Completion (run all on macOS; pipe outputs)

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --features metal -- -D warnings
cargo clippy --all-targets --features vulkan,metal -- -D warnings   # macOS only
cargo test                                               # default
GOLDENWEEK_REQUIRE_METAL=1 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --features metal 2>&1 | tee /tmp/m1-gpu.log
grep -ciE "validation|error" /tmp/m1-gpu.log   # must be 0 findings (grep -v test names)
cargo doc --no-deps --features metal -- -D warnings
# Linux cross-check (4 configs), on a Linux box or CI:
cargo check --target x86_64-unknown-linux-gnu
cargo check --target x86_64-unknown-linux-gnu --features metal
cargo check --target x86_64-unknown-linux-gnu --features vulkan
cargo check --target x86_64-unknown-linux-gnu --features vulkan,metal
```

Phase A and Phase B are **two PRs**. Phase A merges first (Rindler-visible,
tiny). Phase B is dispatched after Phase A is on `develop`.

## Out of scope (fences)

- `draw`, the render command encoder, `MTLRenderPassDescriptor` — M2′.
- Depth (`DepthState`) and blend (`BlendMode`) — M2′; **rejected** here (D4).
- Textures, samplers — M3′.
- Instancing (`draw_instanced`), `import_zunesha_buffer` — M4′ (waits on
  Zunesha #24 + a release).
- Borsalino's `naga_msl_fixup` — not needed for the render path (probed);
  do not port.
- Any change to `lib.rs`'s handle types, `frame.rs`, or `vulkan.rs` beyond
  Phase A's move.

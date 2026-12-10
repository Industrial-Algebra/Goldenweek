# Indexed drawing (the M3 follow-on) — plan contract

**Arc:** indexed draws over the generalized-bindings surface. This is the
M3-adjacent increment Justin greenlit 2026-12-10. **Numbering honesty:**
the ROADMAP's M4 is *multi-surface* — this arc is NOT M4; it gets its own
ROADMAP line ("Indexed drawing — M3 follow-on") and M4 keeps its meaning.
Branch: `feature/m4-indexed-drawing` off develop `a659143`.

## Why

Miriami's DrawOp diff batches (the M3 story) are sprite-style quads: 4
shared vertices, 6 indices, per-instance transforms. Indexed drawing is
the missing half of that path — `GpuBuffer`'s own doc has said "vertex /
**index** / uniform data" since increment 1. This closes the gap without
touching the settled bindings model.

## API (additive; four new trait methods mirroring the existing 2×2)

```rust
pub enum IndexType { U16, U32 }

/// Index-buffer view for an indexed draw. `offset` is in BYTES from the
/// buffer start (converted per backend: Vulkan binds it directly as the
/// bind-offset; Metal uses it as indexBufferOffset). `count` is the
/// number of indices.
pub struct IndexRange { pub ty: IndexType, pub offset: u32, pub count: u32 }

fn draw_indexed(&self, frame, pipeline, vertices: &GpuBuffer,
                indices: &GpuBuffer, index: IndexRange) -> Result<()>;
fn draw_indexed_textured(..., texture: &Texture) -> Result<()>;
fn draw_indexed_instanced(&self, frame, pipeline, vertices, instances: &GpuBuffer,
                          indices: &GpuBuffer, index: IndexRange,
                          instance_count: u32) -> Result<()>;
fn draw_indexed_instanced_textured(..., texture) -> Result<()>;
```

- **No `vertex_count` on indexed methods** — the index count IS the draw
  count (Vulkan's drawIndexed takes index_count). `IndexRange` groups the
  three index params so arg counts stay at the existing surface's level
  (the largest is 8, matching `draw_instanced_textured`'s 7 + one).
- **No vertex_offset / first_instance / base-vertex** — YAGNI line; add
  when a consumer asks. Zero values internally.
- `pipeline.vertex_bindings` still describes the VERTEX buffer only; the
  index buffer is NOT a vertex binding and is INVISIBLE to reflection
  (exact-set rule unchanged — `src/reflect.rs` must not be touched
  except, if needed, doc lines saying index buffers don't participate).
- Arg order convention: texture LAST, indices+IndexRange after
  vertices/instances (matches the existing surface's texture-last habit).

## Vulkan implementation shape

Mirror `draw_instanced`'s site (~src/vulkan.rs:3470-3510):
retention-registry inserts (vertices, instances, **indices**, pipeline),
render-lock + `check_not_broken` + RenderPhase::Open(i) match, then in
the unsafe block: bind pipeline, bind vertex buffer(s) as today, then
`cmd_bind_index_buffer(render.cmd, index_buffer, index.offset, ty)`, then
`cmd_draw_indexed(render.cmd, index.count, instance_count, 0, 0, 0)`.
Textured variants additionally bind the descriptor set as today.
`to_vk_index_type(ty)`: U16 → VK_INDEX_TYPE_UINT16, U32 →
VK_INDEX_TYPE_UINT32 (a small mapping fn + test, the
`to_vk_input_rate` precedent).

## API guards (BEFORE any Vulkan command — the imported-buffer precedent)

Return `GraphicsError::InvalidDraw` (or the closest existing variant —
`BufferTooSmall`/`InvalidDraw` per what the file already uses) with a
message naming buffer + numbers, when:
1. `index.offset % elem_size(ty) != 0` (misaligned),
2. `index.offset as u64 + count*elem_size > indices buffer byte size`
   (out of bounds),
3. `index.count == 0`.
The index buffer's device provenance rides the existing GpuBuffer
registry checks (cmd_bind_index_buffer carries the same commonparent
VUID family as the vertex bind — the imported-buffer guard story applies
unchanged).

## Stub backend

Four methods returning `GraphicsError::NoBackend`, mirroring the other
draw stubs.

## Metal backend

Four stub impls returning `GraphicsError::NoBackend` annotated
`// M2′ (indexed)` — their draws milestone. **Trait-surface announcement
rides this PR** (the coordination rule): the Metal session sees the four
signatures + `IndexRange`/`IndexType` now, implements in M2′.

## Invariants (ALL standing, from the 13-round + 2-round loops)

1. CALLER-LOCKS: no new locks; the draw path holds no lock while calling
   Vulkan commands except the render lock exactly as today.
2. BufferRetention: `indices` raw handle inserted into `retention.bound`
   at the same site as vertices/instances (it is consumed by the draw).
3. RenderPhase: only `Open(frame_index)` records; the arm matches today's.
4. Import provenance: foreign-device indices rejected by the existing
   registry identity checks — nothing new.
5. `image_available`/`render_finished` per-image sync: UNTOUCHED (PR #23).
6. No changes to `src/frame.rs`, `src/reflect.rs` logic, retention
   registry shape, tombstone/poison protocols, `GraphicsBackend` existing
   method signatures.
7. Docs only ride if behavior changed: CHANGELOG Unreleased entry,
   ROADMAP new line, book pages only if their API tables need the four
   methods (guide/getting-started API table — check and update).

## TDD order (RED first; `#[serial]` GPU tests; `skip_no_device`)

1. **RED** `draw_indexed_renders_quad`: 4 vertices + 6 indices (u16),
   full-coverage readback — fails to compile first (methods absent),
   then the layer-clean pass is the GREEN.
2. `draw_indexed_u32_renders_quad`: same quad, u32 indices.
3. `draw_indexed_instanced_two_instances`: shared 4+6 geometry, 2
   instances with per-instance offsets — both instances' regions covered.
4. `draw_indexed_textured_quads`: two atlas regions sampled distinctly
   (M1 readback pattern) — indexed + descriptor set ordering.
5. Guard tests (no GPU command issued): misaligned offset;
   offset+count overrun; count=0 — each returns the named error.
6. `to_vk_index_type` mapping unit test.
7. **Layer gate**: the whole suite under
   VK_LAYER_KHRONOS_validation — accepted baseline is **05137 leak
   observables ONLY** (00067 is gone; any other VUID = finding). The
   index path must add zero.
8. Example `examples/indexed.rs`: the quad, readback-verified
   (triangle.rs's pattern), declared in Cargo.toml; docs example page
   mention.

## Non-goals

No vertex_offset/base-vertex/first_index API, no indirect draws, no
u8/INVALID index types, no MultiDraw, no Metal implementation (stub +
announcement only), no reflect changes, no renumbering of ROADMAP
milestones.

## Verification (implementer runs; orchestrator re-runs all)

- `source /etc/set-environment`; layers per the stale-glob recipe
  (`VLP=$(nix build nixpkgs/nixos-24.11#vulkan-validation-layers
  --no-link --print-out-paths)/share/vulkan/explicit_layer.d`);
  `VK_LAYER_PATH=$VLP VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation
  cargo test --features vulkan` — expect ~63+7 vulkan, 11+? stub, zero
  findings beyond 05137.
- `GW_PRESENT_STRESS=500` unchanged and passing.
- clippy ×3 configs (`{}`, `--features vulkan`, `--all-features`, all
  `--all-targets` — the zs#20 lesson), doc ×2 (`-D warnings`), fmt,
  examples ×4 (now incl. indexed), mdbook build clean.
- Repro copies: FRESH `CARGO_TARGET_DIR` per /tmp tree.
- Report: commits, per-gate evidence, invariant per-site arguments,
  contract-vs-code conflicts (rule 7 — reality wins, recorded),
  ambiguities. Nothing about "timeline" — that arc is closed.

## Driver floor

None new — index buffers are core Vulkan 1.0. No Zunesha dependency, no
[patch.crates-io], registry zunesha 0.3.0 as-is.

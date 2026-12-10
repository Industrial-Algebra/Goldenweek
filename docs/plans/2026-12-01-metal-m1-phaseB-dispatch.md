# Dispatch — M1′ Phase B: Metal `compile_render_pipeline` + `create_buffer`

You are implementing **Phase B** of a settled contract. You receive **the
contract file** and this dispatch sheet. Do not re-design; every decision is
in the contract. Deviations are findings to report, not improvements to make.

## Unit

One PR on branch `feature/metal-m1-pipeline` (already exists — it carries the
contract; rebase it onto `develop` first so it sits on top of Phase A, PR #24).
Base: `develop` with `src/reflect.rs` present (Phase A merged).

## Spec (authoritative — read it in full before writing a line)

`docs/plans/2026-12-01-metal-m1-pipeline-validation.md`, sections:
**Probed facts**, **Design decisions D1–D7**, **Phase B — `src/metal.rs`**,
**`.github/workflows/ci.yml`**, **Tests**, **Constraints**, **Completion**.

The contract contains the code for every piece. Where it gives code, that code
was compiled and tested in a probe — **copy it, do not paraphrase it.** Where
it gives a rule (D2 order, D4 rejection, D6 no-padding), the rule is the test.

## Exact edits

### `src/metal.rs`
1. Replace the two `Err(GraphicsError::NoBackend) // M1′` stub bodies
   (`compile_render_pipeline`, `create_buffer`) with the contract's Phase B
   implementations. Leave every `// M2′` stub untouched.
2. Add the contract's enum tables, `compile_stage_to_msl`, `stage_name`,
   `build_vertex_descriptor` (emit exactly ONE `setStride` call — the
   contract's code block has a deliberate duplicate with a note; read it).
3. `drop_fn` for both handles: **`release_objc`** already exists in this file
   (`pub(crate) fn release_objc(ptr: *mut c_void)`, no-op on null) — its
   signature is already `fn(*mut c_void)`. Use it directly. Do NOT write a
   new release helper.
4. Remove the three `#[cfg_attr(feature = "metal", allow(dead_code))] // Phase A interim; Phase B removes`
   lines from **`src/reflect.rs`** — this PR is the one that adds the Metal
   caller, so the interim expires here (contract: "Phase B deletes it in the
   same commit it adds `use crate::reflect`"). Add
   `use crate::reflect::{validate_vertex_bindings, vertex_stage_input_locations};`
   to `metal.rs`.
5. Add every test in the contract's **Tests** section, in `src/metal.rs`'s
   existing `mod tests`. Use M0's established pattern verbatim:
   - GPU tests: `#[test] #[serial]`, first line
     `let Some(rig) = Rig::new() else { return };`, then `let backend = rig.backend();`.
   - `use crate::GraphicsBackend;` is already imported in the test module
     (trait methods). `use super::*;` brings `Rig`.
   - Device-free tests (MSL emission, enum tables): plain `#[test]`, no rig.
   - Retain-count tests assert **deltas**, never absolutes (contract rule,
     learned in M0 review r2): retain an alias, drop the handle, assert the
     alias's `retainCount` fell by exactly 1, release the alias.
6. The WGSL fixtures `TRIANGLE_VS` / `TRIANGLE_FS` and the matching bindings
   (stride 20; `pos @0 offset 0 Float32x2`, `col @1 offset 8 Float32x3`) are
   in the contract — copy them.

### `src/error.rs` (one pre-existing bug, called out in the PR body)
`BufferCreationFailed`'s `#[error(...)]` reads `"frame acquisition failed: {message}"`
— a copy-paste from `AcquireFailed`. Change to `"buffer creation failed: {message}"`.
Nothing else in the file.

### `.github/workflows/ci.yml`
In the macOS job's `env:`, add `MTL_SHADER_VALIDATION: "1"` next to the
existing `MTL_DEBUG_LAYER: "1"`.

### `README.md`, `CHANGELOG.md`
Metal section: one M1′ line. `CHANGELOG.md` under `## [Unreleased]`, above
existing entries: `### Added — Metal backend, M1′ (pipeline compile + vertex buffers)`,
3–5 lines, same voice as the M0 entry directly below it.

## Verification (run ALL; pipe outputs; cargo timeouts are seconds, ≤600)

TDD order is mandatory: **write the tests first, see them RED** against the
stubs (they will fail with `NoBackend`), **then** implement, then GREEN.
Report the RED run's output in your result.

```sh
cargo fmt --all -- --check
cargo clippy --all-targets --features metal -- -D warnings
cargo clippy --all-targets --features vulkan,metal --target x86_64-unknown-linux-gnu -- -D warnings
cargo check --target x86_64-unknown-linux-gnu
cargo check --target x86_64-unknown-linux-gnu --features metal
cargo check --target x86_64-unknown-linux-gnu --features vulkan
cargo check --target x86_64-unknown-linux-gnu --features vulkan,metal
cargo test --lib
GOLDENWEEK_REQUIRE_METAL=1 MTL_DEBUG_LAYER=1 MTL_SHADER_VALIDATION=1 cargo test --features metal --lib 2>&1 | tee /tmp/m1b-gpu.log
grep -ciE "validation|failed|error" /tmp/m1b-gpu.log   # must be 0 (excluding test names)
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --features metal
```

Expected: `cargo test --lib` = 11 (unchanged); `--features metal --lib` =
**32 + 15 = 47** (22 M0 + 10 reflect + 15 new), **0 skipped** under
`GOLDENWEEK_REQUIRE_METAL=1`, **zero** Metal validation findings.
The `unused dependency naga` warning under metal is pre-existing — ignore.
The `vulkan,metal`-on-macOS example `E0601` is pre-existing — ignore.

**Mutation proof** (required for every "this test catches X" claim): for
each of {location mismatch, depth rejection, no-padding, +1 release on
pipeline}, break the rule (e.g. skip the exact-set compare; return Ok on
depth; pad the length; forget to set drop_fn), confirm the specific test goes
RED, restore, confirm GREEN. Report each as `mutation → RED test name → restored`.

## Commit / PR

- Commit message: `feat(metal): M1′ — compile_render_pipeline + create_buffer over shared validation` with a body that states the gate numbers above and the mutation-proof table. End with:
  `[provenance: ia-moment M1′ Phase B dispatch, contract docs/plans/2026-12-01-metal-m1-pipeline-validation.md]`
- Push to `origin feature/metal-m1-pipeline`. **Do not open a PR** — the orchestrating session opens it after in-session verify.
- **Do not merge anything. Do not touch `src/vulkan.rs`, `src/frame.rs`, or any handle type in `src/lib.rs`.**

## Fences

- `draw` and the `draw*` family stay `// M2′` stubs. No render encoder, no
  `MTLRenderPassDescriptor`, no depth, no blend (D4: **reject** depth/blend
  configs with `InvalidArgument`, do not ignore them).
- No textures, samplers, instancing, `import_zunesha_buffer`.
- **Do not port Borsalino's `naga_msl_fixup`** — probed not needed for the render path.
- No new crates. `naga` already has `msl-out`.
- Every `&str` crossing into ObjC goes through `CString::new` (probed fact:
  the NSString trap). This includes the shader source and both entry names.

## Report back (your result is read by the orchestrating session)

1. The RED run output (tests vs stubs).
2. Final gate: every command above with its result line.
3. The mutation-proof table.
4. The `GOLDENWEEK_REQUIRE_METAL=1` summary line + the validation-findings count.
5. Any contract deviation you had to make, with the reason — or "none".
6. The commit SHA.

# Metal Arc Handoff — Goldenweek on Hantaro (M5)

**For:** a fresh agent session on **Hantaro** (Apple Silicon M5, macOS).
**Written from:** the Rindler session that shipped v0.1.0 (2026-11-29).
**Concurrent work:** the Rindler session continues on
`vulkan.rs`-internal work (timeline semaphores / the 00067 present-latency
baseline). **Coordination rule: you do not touch `src/vulkan.rs`; the Rindler
session does not touch `src/metal.rs`. Trait-surface changes are additive and
announced on your PR.**

## Mission

Implement `MetalBackend`: the macOS half of the `GraphicsBackend` trait,
over the Zunesha-Metal substrate, mirroring Borsalino's metal backend for
FFI discipline and naga WGSL→MSL translation. This is the v0.1 refusal
reversal recorded in the ROADMAP — *Metal lands post-v0.1, substrate-first*
— and the substrate half (Zunesha-Metal) **is done**.

**Non-goals:** windowing (still refused), scene graph, async, and any change
to the Vulkan backend. Do not re-litigate settled decisions — the ADRs and
the review-loop history are the record.

## State of the substrate (verified 2026-11-29)

- **Zunesha `MetalDevice`** — `pub mod metal` behind
  `cfg(all(feature = "metal", target_os = "macos"))`; `Send + Sync`;
  exposes `raw_device()` (MTLDevice), `raw_buffer(&Buffer)` (MTLBuffer),
  `command_queue()` (MTLCommandQueue); `create_buffer` via the `Device`
  trait. Read Zunesha **ADR 0004** (Metal backend) — especially §4: the
  command queue is **documented thread-safe** (no vulkan-style QUEUE_LOCK
  needed; the queue discipline differs and must be designed, not copied).
- **GAP — no `MetalDevice::owns_buffer`.** The v0.1 import seam validates
  provenance via `VulkanDevice::owns_buffer` (zunesha 0.3, drop-fn
  discriminant + device-handle compare). The Metal import tier needs the
  equivalent substrate addition — a small Zunesha PR of its own (mirror
  the vulkan one; the discriminant is the same drop-fn trick, the
  comparison is MTLDevice pointer identity via `raw_device`). **File it
  early** — the Goldenweek import test can't be written without it.
- **Borsalino `src/metal.rs`** is the FFI template: `objc_msgSend` /
  `msg_send!` patterns, ARC discipline (the backend owns ObjC references
  explicitly — Rust `Drop` releases them), WGSL→MSL via naga
  (`compile`, `compile_cached` with a pipeline cache), and the
  `raw_device`→library→pipeline construction sequence. **Mirror it; do not
  improvise FFI.**

## The surface to implement (v0.1.0, already shipped on Vulkan)

The trait contract is in `src/lib.rs`; the reference implementation is
`src/vulkan.rs` (read it for *semantics*, not for structure — Metal is
structurally different). The full list:

- `compile_render_pipeline` — WGSL vertex+fragment via naga `msl-out`;
  `PipelineConfig` maps topology/cull/depth/blend to MTL
  render-pipeline-state and `VertexBindingLayout` to MTLVertexDescriptor
  (attribute [[attribute(n)]] indices replace Vulkan `@location` — the
  naga MSL writer handles the mapping; the *validation* must be
  re-derived, see below).
- `create_buffer` / `create_texture` (M1: immutable RGBA8, `MTLTexture`
  with `newTextureWithDescriptor`, bytes via `replaceRegion`);
  `FilterMode` → MTLSamplerState.
- `acquire_frame` / `draw` × 4 (the 2×2 matrix) / `present` — offscreen
  `CAMetalLayer` (the caller-owned `SurfaceHandle` wraps a
  `CAMetalLayer*`; there is no VkSurface equivalent — see ADR 0002 for
  the headless story), `MTLCommandBuffer` +
  `MTLRenderCommandEncoder` per frame, `CAMetalDrawable` presentation.
- `read_pixels` — the ADR 0002 verification primitive:
  drawable's `MTLTexture`, `getBytes` on the frame's region. **Every
  example self-verifies by readback** on Vulkan; the Metal arc is done
  when `triangle`/`textured`/`instanced` self-verify on the M5 the same
  way.
- `import_zunesha_buffer` — the zero-copy seam (needs the substrate gap
  above; rejection stays **non-consuming**
  `GraphicsError::ImportRejected { message, buffer }`).

## The invariants that must port (paid for in review-loop rounds)

These are the M1/M3 loop's hard-won correctness machinery. They are
**semantic requirements** — the Metal implementation may satisfy them
differently, but each must be satisfied and *tested*:

1. **Opaque-handle owner validation** — a handle minted by one backend is
   rejected by another (Arc::ptr_eq equivalent). Test: fabricate a
   vulkan-side handle on a machine that has both? (You don't — Hantaro
   has no Vulkan. The Metal-side test is stub-vs-metal: the stub's
   rejection test pattern carries over; cross-backend tests stay on CI
   machines that can't run either GPU path, so they cfg-skip. Owner
   validation is still *implemented*, not assumed.)
2. **No public operation destroys a resource the GPU may still read.**
   Metal makes this easier — ARC refcounts keep MTL objects alive while
   the encoder references them — but the *retention registry's other
   job* remains: the backend must observe teardown (device lost, poison)
   and document its drain semantics. Design the Metal equivalent of the
   bound/graveyard/leak registry **on paper first**, note where ARC makes
   each arm trivial, and implement what remains.
3. **Compile-time pipeline validation** — the Vulkan side reflects the
   vertex stage's `@location` set from naga IR and requires an exact-set
   match with the bindings (`vertex_stage_input_locations` in
   vulkan.rs; the 07904 guard, including struct-member locations —
   the reflection helper is platform-independent **naga IR**, so it
   should lift out of vulkan.rs into a shared module; coordinate that
   extraction with the Rindler session, it is the one file overlap).
4. **Non-consuming import rejection** — the error carries the buffer
   back; recovery roundtrip test.
5. **Caller-locks / queue discipline** — Metal queues are thread-safe per
   Zunesha ADR 0004 §4; the discipline to design is the *frame*
   lifecycle: one encoder live at a time, `Frame` grants exclusivity,
   present commits. Do not invent locks you don't need; document why.

### Learned on the Metal side (M0–M1′; add to this list, do not relearn)

6. **"Probed" means observed, and the object model is not the enum table.**
   M1′'s contract verified every enum constant against the headers and
   then wrote the factories/properties/selectors from memory under the same
   "probed" heading — five of them were wrong (`setAttributeIndex:` does
   not exist; the layout/attribute descriptors have no class factories and
   are vended by their arrays; `cullMode` is render-encoder state, not
   pipeline state; `inputPrimitiveTopology` takes `MTLPrimitiveTopologyClass`,
   not `MTLPrimitiveType`; class factories are +0). Each would have crashed
   or silently no-op'd. **Every selector and property the contract names
   gets grepped out of the header before it is called a fact.** The
   generation dispatch caught them by probing and stopping — which is the
   contract's own instruction — but the contract should not have needed it.

7. **Retain counts are runtime-dependent under the debug layer.** The same
   `build_pipeline_state` call leaves `MTLFunction` retainCounts unchanged
   on the production `MTLDevice` and +1 on each under `MTLDebugDevice`
   (`MTL_DEBUG_LAYER=1`, which the gate sets). A test asserting a count
   across a build fails in exactly one of the two modes. M0 r2 taught
   "assert deltas, not absolutes"; this is the next level: **when the count
   is runtime-dependent, assert the PROPERTY the product relies on**
   (the compile path releases exactly its own +1; the functions survive via
   an alias; the state outlives the functions) — never a count across a
   LIVE build. Exact deltas ARE observable on the success path too, with
   the right order (M1′ review r1 P2 → r2 P3): **release the returned state
   first** — that removes the debug device's ownership of the inputs — then
   exactly one reference per function must remain (yours), in both modes.
   Measure after the state is gone, never while it is alive.

8. **A leak with no external observable is an untested leak.** Each
   `compile_render_pipeline` call mints a fresh library + functions, so
   leaking them passed 47/47 — found only by mutation (M1′ in-session
   verify). The fix is the M0 D1 pattern one level down: factor the owning
   step into a function whose contract is "consumes these +1s on every
   path" (`state_from_plus_one_functions`), so a test can hand it aliases
   it controls. **Every ownership transfer gets a function boundary a test
   can stand on.** And run the mutation before believing the test.

9. **A test that stops executing looks like a passing suite.** Replacing a
   test's body can swallow its `#[test]`/`#[serial]` (M1′ verify: one test
   silently vanished; clippy's "never used" caught it). **Count `#[test]`
   explicitly after any edit to a test module**; a green run with the
   wrong count is a RED.

10. **`vulkan.rs` is invisible to every local gate on Hantaro** (not
    compiled on macOS in any config). The Phase A r1 P2 existed only in a
    config no local command could see. Any PR touching that file adds
    `cargo clippy --all-targets --features vulkan,metal --target
    x86_64-unknown-linux-gnu -- -D warnings` to its local gate.

11. **Reports are not results.** Both M0 and M1′ generation dispatches
    reported green on trees that were not (M1′: one test failed 6/6 on the
    committed HEAD). The in-session verify re-runs every gate command and
    every mutation itself; the generator's report is a list of claims.

## Verification discipline (this is the house style — keep it)

- **Metal API validation**: `MTL_SHADER_VALIDATION=1` and Metal API
  validation (the env-var form works headless; Borsalino's metal tests
  run with it on Hantaro — copy their setup). Zero findings is the gate;
  document the accepted baseline honestly if one appears.
- **Readback proofs** — ADR 0002's rule: no "it probably rendered"
  exits. Every example verifies itself.
- **Serial GPU tests** (`#[serial]`) — device creation is not
  concurrency-safe on Metal either.
- **Gate matrix both configs** (default, `--features metal`), clippy
  `--all-targets --all-features -- -D warnings`, doc `-D warnings`, fmt,
  examples. **Run clippy all-features locally before every push** — a
  newer CI toolchain has caught us twice.
- **The full review loop on your PR**: findings-only (never merge, never
  push), reproduce every finding RED before adopting it, disposition
  inline with `[provenance: original | fix (rN)]` tags, convergence =
  zero P1/P2 in a fresh round, breaker n = 12. Three consecutive
  fix-provenance findings → stop and run tail diagnosis (consolidate /
  keep-patching / stop) before burning more rounds. The loop's tally and
  closure comment land on the PR; the operator (Justin) merges.

## Process (non-negotiable, from AGENTS.md + operator rules)

- **IA gitflow**: `feature/metal-*` branches off `develop` → PR → CI →
  **Justin merges** (nobody else ever merges). Release-only commits live
  on `release/*` branches. Backmerges are merge commits, never squash.
- **Dispatch routing** (operator 2026-11-24): implementation/generation
  → `deepseek` (deepseek-flash); reviews → `gpt-6.2-sol`. `/moment smoke`
  before the first real dispatch after idle. The orchestrator AUTHORS
  (a plan contract in docs/plans/), DISPATCHES, VERIFIES in-session
  (including what the contract omitted — the 07904 catch came from the
  verifier re-running the validation gate the implementer's environment
  silently skipped), then runs the review loop.
- **Harness pitfalls** (all bit us): fresh `CARGO_TARGET_DIR` per /tmp
  tree (shared dirs reuse stale binaries → phantom reds); rsync the
  CURRENT working tree when building repro copies; env-gated tests must
  self-skip without their env (a hung cv-wait kills the suite).
- **Memory**: session start should search the org wall (the review-ingest
  CI lands PR review threads there) and `memory_search` for the Golden
  0.1.0 arc — the key memories: caller-locks consolidation, retention
  registry, provenance-tagged loops, non-consuming rejection.

## Machine notes (Hantaro)

- macOS + Apple GPU; no Vulkan — `--features vulkan` doesn't build
  there by design (`not(target_os = "macos"))` gates).
- `GOLDENWEEK_TEST_DEVICE` pinning: Metal tier is "Apple" (the discrete
  GPU naming doesn't exist on M5 — single device, but keep the env var
  honored for future multi-GPU Macs).
- **CI**: Zunesha's "Test (macOS Apple Silicon, self-hosted)" runs on
  Hantaro's GitHub runner (Holmberg's darwin github-runner module).
  Goldenweek's ci.yml has no macOS job yet — **adding one is part of
  this arc** (mirror Zunesha's job config; the runner is already
  registered to the org).
- The dev shell: Holmberg's vulkan-dev profile is Rindler-side; Hantaro
  needs the darwin equivalent (Borsalino's tests already run there —
  their environment is the recipe).

## Milestone ladder (mirror the v0.1 increments)

| M | Gate | Notes |
|---|---|---|
| M0 | device borrow + `SurfaceHandle`(CAMetalLayer) + frame acquire/present; triangle drawn | readback primitive lands here — ADR 0002's Metal section |
| M1′ | pipeline compile + validation (locations exact-set, arity, stride) | reflection helper extracted to shared module (coordinate with Rindler) |
| M2′ | draw ×4, depth, blend; all three examples self-verify | the 2×2 matrix |
| M3′ | textures + sampling | MTLTexture + sampler; `textured` example green |
| M4′ | instanced + import | needs Zunesha `MetalDevice::owns_buffer` (file early); `instanced` example green + recovery roundtrip tests |
| M5′ | CI macOS job + book Metal pages update + CHANGELOG "Metal backend" entry | the arc closes with the same release-polish discipline |

Each milestone: plan contract → dispatch (deepseek) → verify in-session →
review loop to convergence → Justin merges. Do not batch the whole arc
into one PR.

## Start here

1. `git switch develop && git pull`; read this file, `AGENTS.md`,
   `docs/adr/0001` + `0002`, Zunesha `docs/adr/0004`, Borsalino
   `src/metal.rs` (the template), Goldenweek `src/vulkan.rs` (the
   semantics), `docs/plans/2026-11-24-m3-instanced-batches.md` (the
   contract format).
2. File the Zunesha `MetalDevice::owns_buffer` PR (small, review round,
   Justin merges) — unblocks M4′.
3. Author the M0 plan contract, dispatch, verify, review-loop.

Good hunting. The Vulkan side took 13 rounds to learn its lessons; the
Metal side inherits every one of them — that is the point.

# Plan Contract — Timeline Semaphores (the 00067 fix)

**Arc:** vulkan.rs-internal sync refactor; Rindler session. Concurrent Metal
arc on Hantaro owns `src/metal.rs` — this contract touches **only
`src/vulkan.rs`**, the book/critique/ROADMAP baseline notes, and tests.
**Zero trait-surface changes. Zero `lib.rs` changes.**

## Mission

Replace the `render_finished` **binary** semaphore with a **timeline
semaphore**, structurally eliminating the VUID-vkQueueSubmit-pSignalSemaphores-00067
back-to-back present latency race — the last open item of the v0.1.0
accepted baseline.

## The defect, precisely

`render_finished` is one binary semaphore per frame-slot (currently one
in-flight frame). The submit signals it; the presentation engine consumes
it at `vkQueuePresentKHR`. The presentation engine's consumption is
**asynchronous** and unobservable from the host (the fence waits the queue,
not the present). Back-to-back presents in a tight loop can re-signal the
semaphore (submit #2) before the presentation engine consumed the previous
signal (present #1) — a validation-layer observable, flaky by nature.

The r9/r12 machinery exists *because* binary semaphores have a
"signaled-but-unconsumed" pending state at all:
- **Round 9 P1:** a failed present strands a signaled `render_finished`;
  a later present re-signaling it = 00067 as a *permanent* strand. Fix: the
  error-arm drain — an empty submission waiting the stranded signal.
- **Round 10 P1:** the drain must not run when the present didn't submit
  (Flushed path) — waiting an unsignaled semaphore is VUID 03238, a hang.
- **Round 12 P1:** the drain submission itself ran bare (no queue lock).

**With a timeline semaphore none of these states exist.** A timeline is a
monotonically increasing u64 counter: each frame signals a **new value**;
each present waits **that frame's value**. "Signaled before consumed" is
not a representable state — the counter just advances. The strand, the
drain, and the 00067 VUID are all structurally gone.

## Amendment r1 — the mechanism is per-image binary (supersedes r0 and §1–§7 below)

The dispatch's second blocker is layer-proven and spec-fundamental:
**`vkQueuePresentKHR` pWaitSemaphores are BINARY-ONLY** (VUID
vkQueuePresentKHR-pWaitSemaphores-03267; `VkPresentInfoKHR` has no
wait-value member — verified against ash 0.38's member list). Timelines
cannot be waited at present AT ALL. The design below is retained as the
historical record of the superseded timeline mechanism; the OPERATIVE
design is:

1. **`render_finished: Vec<vk::Semaphore>` — ONE binary semaphore per
   swapchain image**, created in swapchain init and rebuilt in
   `recreate_swapchain` (the original §1 phrase "in swapchain init +
   recreate's rebuild" was correct for THIS design — it was a fossil of
   it).
2. Submit signals `render_finished[index]`; present waits
   `render_finished[index]` — binary, no values.
3. **The structural 00067 argument**: sem[i] can only be re-signaled
   from image i's next submit; image i is only re-acquired after its
   previous present was processed (WSI does not return an image whose
   present wait is unsatisfied — that's the acquire/present contract);
   therefore "signal sem[i] while its previous signal is pending" is
   **unreachable by construction**. No device feature required; no
   driver floor; the r0 floor decision and Zunesha PR #25 dissolve
   (parked).
4. **§5 is INVERTED**: the strand is a binary-semaphore property and
   per-image binary semaphores still have it — a FAILED present still
   strands sem[index]. **The r9/r10/r12 drain machinery is RETAINED and
   INDEXED per image** (the drain waits `render_finished[index]`, the
   `submitted` gating stays, the queue-guard stays). The strand cannot
   re-signal the SAME semaphore within one image's cycle, but a later
   present of image i must not re-signal a stranded sem[i] — the drain
   remains load-bearing exactly as before, with the array indexed by the
   frame's image index.
5. `signal_value` bookkeeping (§2) is DELETED — the image index IS the
   discriminator.
6. The Flushed (`NeedsSubmit::No`) path: unchanged. `image_available`
   stays binary (unchanged from the original contract).
7. The stress test (`GW_PRESENT_STRESS`) now tests the per-image
   argument: back-to-back presents cycle images through the swapchain,
   exercising exactly the re-acquire-after-present ordering.

Everything else in this contract stands (invariants, gates, docs
updates, non-goals) with "timeline" read as "per-image binary" and the
r0 amendment's floor/substrate dependency struck.

### Historical design (SUPERSEDED by amendment r1)

### What changes (superseded)

1. **Creation** (in swapchain init + `recreate_swapchain`'s rebuild):
   `render_finished` becomes a timeline semaphore —
   `SemaphoreCreateInfo` + `SemaphoreTypeCreateInfo { semaphore_type:
   TIMELINE, initial_value: 0 }`. Destruction is unchanged
   (`destroy_semaphore` — same handle type).

2. **Value bookkeeping**: `FrameInner` gains `signal_value: u64`. The
   frame-slot's acquisition (where the slot's semaphores are (re)created
   or reused) mints the next value from a backend counter starting at 1.
   The value rides the `FrameInner`/render bookkeeping the state machine
   already carries — the `RenderPhase` arms are **unchanged**.

3. **Submit** (the `needs_submit` arm of the present chain, and only
   there — `read_pixels`' flush does NOT signal `render_finished` today
   and must not start): `SubmitInfo::signal_semaphores` stays the same
   list, gains `signal_semaphore_values(&[value])`.

4. **Present** (the same arm): `PresentInfoKHR::wait_semaphores` stays,
   gains `wait_semaphore_values(&[value])` (timeline waits in present are
   core Vulkan 1.2 / `VK_KHR_timeline_semaphore`).

5. **The error-arm drain is REMOVED.** With timelines, a failed present
   leaves value N signaled and unconsumed — which is legal and inert: the
   next frame signals N+1 and waits N+1. No 03238 (a wait on a
   known-signaled value returns immediately — and nothing waits stale
   values anyway), no strand (values are never re-signaled), no bare
   submission (there is no submission). **The r10 `submitted` tracking
   that gated the drain stays only if some other arm uses it — otherwise
   it goes with the drain.** The poison/retention/queue-order behavior of
   the error arm is untouched.

6. **`NeedsSubmit::No` (Flushed) path**: unchanged — present without
   waits; the flush already fence-waited.

7. **`image_available` STAYS BINARY.** Rationale (settled, not to
   re-litigate in dispatch): its consumption is serialized by the fence
   wait each frame — no observed race; and timeline-in-acquire has spec
   subtleties (the acquire signal value) that belong to the multi-frame
   in-flight arc, which this is not. The book note says so.

### What must NOT change

- **CALLER-LOCKS**: present's whole-body queue guard structure, the
  lock order (render → queue → retention), pure-fence-waits-need-no-lock.
  The drain removal removes a submission *inside* the already-held guard —
  the guard itself stays exactly as the r13 consolidation left it.
- The retention registry, owner validation, tombstone/poison protocols.
- The `Frame`/`RenderPhase` state machine arms and their error contracts.
- `wait_for_fences` after present (the synchronous frame-loop contract).
- Anything in `lib.rs`, the trait, `metal.rs`, examples' public behavior.

## Validation gates (dispatch must run; the verifier re-runs)

- Full gate BOTH configs; fmt; doc ×2; clippy ×2
  (`--all-targets --all-features` — a newer CI toolchain has caught
  locally-green pushes twice).
- Validation layers, recipe: `VLP=$(nix build
  nixpkgs/nixos-24.11#vulkan-validation-layers --no-link
  --print-out-paths)/share/vulkan/explicit_layer.d`;
  `VK_LAYER_PATH=$VLP VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`.
- **NEW accepted baseline: 00067 is GONE.** The old pair's absence was
  "fine (flaky)"; now its *presence* is a finding. Remaining accepted
  baseline: the 05137 deliberate-leak observables only.
- All three examples self-verify (`triangle`, `textured`, `instanced`).

## Test plan

1. **`present_stress_timeline` (new, env-gated, self-skipping without
   env — the harness rule)**: `GW_PRESENT_STRESS=<N>` (default: skip).
   Presents N back-to-back frames *without readback* (the fast path —
   exactly the race window), under validation layers in the gate. The
   00067 window is structural: any N ≥ ~50 exercises re-signal timing.
   Assert: all presents succeed; layers clean. (RED adaptation: the old
   code's 00067 was flaky-observable — the stress test documents the
   structural argument + layer enforcement; the historical RED is the
   documented baseline, cited in the test's doc comment.)
2. **Failed-present recovery (updated)**: the error-path suite (surface
   loss / OOD arms) must stay green with the drain removed — the
   recovery present path must not depend on drain bookkeeping. If any
   existing test encoded drain behavior, update it to the new contract
   and say so in the PR.
3. **Value monotonicity (new, cheap)**: acquire→present cycles advance
   the counter strictly; assert via the exposed behavior (present loop
   of 3 frames with distinct values, no 03238-style hangs — a hang
   failure mode is caught by the suite's timeout).
4. Full existing suite green (50 vulkan + 11 stub) — no regressions in
   the readback/flush paths that share the submit chain.

## Amendment (r0, operator decisions after the dispatch's blocker report)

The dispatch found a real substrate boundary (03252: Zunesha 0.3.0 never
enabled `timelineSemaphore`; lenient drivers silently allow the creation —
local-green/distant-red). Resolutions:

1. **Zunesha enablement (PR #25, `feat/timeline-semaphore-support`)**
   enables the feature when the physical device reports it; rides a
   **zunesha 0.3.1** release. The registry window `"0.3"` already covers
   it; only the lockfile moves.
2. **Driver floor (operator decision, 2026-11-30): REQUIRE timeline
   support.** One sync path. `VulkanBackend::new` queries
   `PhysicalDeviceVulkan12Features.timeline_semaphore` on the physical
   device; unsupported → `InitFailed` with a message naming the driver
   floor. No binary fallback path — the dual-path surface is exactly the
   r9–r12 churn the 13-round loop burned on, and the baseline stays
   unambiguous.
3. **Verification while 0.3.1 is unpublished**: `[patch.crates-io]`
   scratch pointing at
   `/home/lucien/working/industrial-algebra/Zunesha`
   (checked out on `feat/timeline-semaphore-support`) — the adoption-PR
   pattern. The registry gate re-runs before the PR; the PR's CI needs
   0.3.1 published.

## Non-goals

- Multi-frame in-flight (per-frame overlap) — separate arc.
- Converting `image_available` to timeline (multi-frame arc's work).
- Present-mode changes (FIFO stays the v0.1 contract).
- Cross-queue anything (M2 / Zunesha ADR 0005 Phase 2).

## Docs to update (same PR)

- `book/src/design/verification.md` + `critique.md`: the accepted
  baseline drops 00067; critique's "honestly weak" present-latency bullet
  moves to the addressed list.
- `docs/ROADMAP.md` + the `render_finished` source comment: the
  sync-hardening follow-up resolves.
- CHANGELOG Unreleased entry.

## Completion report (dispatch)

Report: commits, gate evidence (both configs, layers, stress with N),
which r9/r10/r12 sites were touched and why each is safe under timelines,
any rule-7 conflicts (contract vs. code reality), and the ambiguity list.

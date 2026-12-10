# Drawing

The draw matrix is 2×2×2 — plain/instanced × untextured/textured ×
non-indexed/indexed:

| | untextured | textured |
|---|---|---|
| **per-vertex** | `draw(frame, pipeline, vertices, vertex_count)` | `draw_textured(..., texture)` |
| **per-instance** | `draw_instanced(..., vertices, instances, vertex_count, instance_count)` | `draw_instanced_textured(..., texture)` |
| **indexed** | `draw_indexed(..., indices, index)` | `draw_indexed_textured(..., texture)` |
| **indexed + instanced** | `draw_indexed_instanced(..., indices, index, instance_count)` | `draw_indexed_instanced_textured(..., texture)` |

The indexed form replaces `vertex_count` with an [`IndexRange`]:

```rust,ignore
let index = IndexRange { ty: IndexType::U16, offset: 0, count: 6 };
gpu.draw_indexed(&mut frame, &pipeline, &vertices, &indices, index)?;
```

- `offset` is in **bytes** from the buffer start (Vulkan binds it as the
  index-buffer offset); it must be a multiple of the index type's size
  (2 for `U16`, 4 for `U32`).
- `count` is the number of **indices** — the index count is the draw
  count, so the indexed methods carry no `vertex_count`.
- The index buffer is **not** a vertex binding:
  `PipelineConfig::vertex_bindings` still describes the vertex stream
  only, and index buffers are invisible to shader-input reflection.

The sprite-batch shape is the point: four shared vertices and six
indices per quad, with per-instance transforms
(`draw_indexed_instanced`) and one atlas  (`…_textured`).

## Recording, not submitting

All eight methods **record** into the frame's command buffer. Submission
happens at `present`. The draw methods are the only public surface that
touches the queue indirectly — and they never take the queue lock
themselves (caller-locks discipline).

## Ownership and lifetime

Every draw registers its **pipeline and all its buffers** in the
retention registry:

- A buffer or pipeline minted by **another backend** is rejected
  (owner check before any Vulkan command).
- Dropping a registered resource mid-frame **retires** it — the
  graveyard destroys it at the next idle drain, fence-confirmed. Public
  drops are safe at any point; destroying an in-flight resource is not
  a thing callers can do by accident.
- Draw **arity** is checked at record time: the pipeline's binding count
  must match the draw's arguments (`draw_instanced` needs the pipeline
  to have an Instance-rate binding), instance_count 0 is rejected.
- Indexed draws additionally validate the **index range** before any
  Vulkan command: a misaligned `offset`, a range past the end of the
  buffer, and a zero `count` are all refused with `InvalidDraw`.

# Example: Indexed

The M3 follow-on — the sprite shape, drawn by index:

```bash
cargo run --features vulkan --example indexed
```

Four **shared** vertices and six `u16` indices describe a full-viewport
quad (two triangles over the same vertex set), drawn with
`draw_indexed` and verified by readback: every pixel of the frame must be
magenta, so a dropped or mis-bound index buffer cannot pass.

```rust,ignore
let index = IndexRange { ty: IndexType::U16, offset: 0, count: 6 };
gpu.draw_indexed(&mut frame, &pipeline, &vertices, &indices, index)?;
```

The index count is the draw count (no `vertex_count`), and the index
buffer is not a vertex binding — the pipeline config still describes the
vertex stream only. The instanced and textured variants
(`draw_indexed_instanced`, `draw_indexed_textured`,
`draw_indexed_instanced_textured`) compose this with the M3 instance
stream and the M1 texture set; see
[Drawing](../guide/drawing.md).

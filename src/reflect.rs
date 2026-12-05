// Copyright (C) 2026 Industrial Algebra
// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral shader reflection and vertex-layout validation.
//!
//! Extracted from `vulkan.rs` (where it was written and review-hardened
//! through the Vulkan M3 rounds) so the Metal backend enforces the **same**
//! rules with the **same** code. The location check is an **exact set** match,
//! which is deliberately STRICTER than the Vulkan spec:
//! VUID-VkGraphicsPipelineCreateInfo-Input-07904 requires only that every
//! shader input location is described by a vertex attribute (no input left
//! undescribed). The converse half — a binding with no shader input is dead
//! data — is Goldenweek's own rule, not the VUID's. Metal has no equivalent
//! named requirement at all: an `MTLRenderPipelineState` validation failure
//! is opaque, which is precisely why the explicit pre-check earns its keep on
//! both backends. Depends on nothing but `naga`, `GraphicsError`, and std.

// Phase A of M1′ ships this module with only the Vulkan backend calling it;
// under `--features metal` (macOS) the Metal caller is Phase B (one PR later).
// The per-function `cfg_attr(dead_code)` below is scoped to the three
// functions and expires with Phase B, which deletes it in the same commit
// it adds `use crate::reflect` to `metal.rs`.

use crate::error::{GraphicsError, Result};
use crate::{VertexBindingLayout, VertexInputRate};

/// The @location inputs of a vertex stage, parsed via naga (VERIFY fix
/// for VUID-VkGraphicsPipelineCreateInfo-Input-07904, which forbids a shader
/// input the vertex bindings do not describe — plus our stricter converse,
/// a binding with no shader input, which is dead data: the exact-set match
/// below enforces both halves; the validation layer only checks the first).
#[cfg_attr(feature = "metal", allow(dead_code))] // Phase A interim; Phase B removes
pub(crate) fn vertex_stage_input_locations(
    entry: &str,
    source: &str,
) -> Result<std::collections::BTreeSet<u32>> {
    let mut frontend = naga::front::wgsl::Frontend::new();
    let module = frontend
        .parse(source)
        .map_err(|e| GraphicsError::CompileFailed {
            stage: "vertex",
            entry: entry.into(),
            message: e.emit_to_string(source),
        })?;
    let mut locations = std::collections::BTreeSet::new();
    for ep in &module.entry_points {
        if ep.stage != naga::ShaderStage::Vertex || ep.name != entry {
            continue;
        }
        for arg in ep.function.arguments.iter() {
            match &arg.binding {
                // Directly bound argument: `@location(0) p: vec2<f32>`.
                Some(naga::Binding::Location { location, .. }) => {
                    locations.insert(*location);
                }
                // Struct-input argument (standard WGSL idiom): the
                // locations live on the struct's members — recursive,
                // nested structs included (r1 P1-1).
                None => collect_struct_locations(
                    &module,
                    arg.ty,
                    &mut locations,
                    &mut std::collections::HashSet::new(),
                ),
                // @builtin(...) inputs are not vertex attributes.
                Some(naga::Binding::BuiltIn(_)) => {}
            }
        }
    }
    Ok(locations)
}

/// Collects @location bindings from a (possibly nested) struct type's
/// members. `seen` guards against cyclic type references (naga validates
/// against these, but reflection stays defensive).
#[cfg_attr(feature = "metal", allow(dead_code))] // Phase A interim; Phase B removes
pub(crate) fn collect_struct_locations(
    module: &naga::Module,
    ty: naga::Handle<naga::Type>,
    out: &mut std::collections::BTreeSet<u32>,
    seen: &mut std::collections::HashSet<naga::Handle<naga::Type>>,
) {
    if !seen.insert(ty) {
        return;
    }
    if let naga::TypeInner::Struct { members, .. } = &module.types[ty].inner {
        for member in members {
            match &member.binding {
                Some(naga::Binding::Location { location, .. }) => {
                    out.insert(*location);
                }
                _ => collect_struct_locations(module, member.ty, out, seen),
            }
        }
    }
}

/// Validate a pipeline's vertex-input bindings (M3).
///
/// The rules `compile_render_pipeline` enforces BEFORE any GPU work, as
/// `InvalidArgument`:
///
/// - at most ONE `Vertex`-rate and at most ONE `Instance`-rate binding —
///   the v0.1 draw arity (one vertex stream + one instance stream per
///   draw); the list TYPE is the future multi-stream surface;
/// - attribute `location`s unique across the whole list — WGSL input
///   locations are global, not per binding;
/// - a binding that declares attributes must declare a non-zero `stride`
///   (an element layout has no meaning without an element size).
///
/// An empty list keeps the historical no-vertex-input meaning (the
/// stride-0 pipelines from before M3).
#[cfg_attr(feature = "metal", allow(dead_code))] // Phase A interim; Phase B removes
pub(crate) fn validate_vertex_bindings(bindings: &[VertexBindingLayout]) -> Result<()> {
    let mut vertex_rate = 0usize;
    let mut instance_rate = 0usize;
    let mut locations = std::collections::HashSet::new();
    for (index, binding) in bindings.iter().enumerate() {
        match binding.rate {
            VertexInputRate::Vertex => vertex_rate += 1,
            VertexInputRate::Instance => instance_rate += 1,
        }
        if binding.stride == 0 && !binding.attributes.is_empty() {
            return Err(GraphicsError::InvalidArgument {
                message: format!(
                    "vertex binding {index} declares {} attribute(s) but stride 0 — \
                     a binding with no element size cannot describe an attribute layout",
                    binding.attributes.len()
                ),
            });
        }
        for attribute in &binding.attributes {
            if !locations.insert(attribute.location) {
                return Err(GraphicsError::InvalidArgument {
                    message: format!(
                        "vertex attribute location {} is declared more than once — \
                         WGSL input locations are global across bindings",
                        attribute.location
                    ),
                });
            }
        }
    }
    if vertex_rate > 1 {
        return Err(GraphicsError::InvalidArgument {
            message: format!(
                "{vertex_rate} Vertex-rate vertex bindings declared — v0.1 draw arity \
                 allows at most one (the bindings list is the future multi-stream surface)"
            ),
        });
    }
    if instance_rate > 1 {
        return Err(GraphicsError::InvalidArgument {
            message: format!(
                "{instance_rate} Instance-rate vertex bindings declared — v0.1 draw arity \
                 allows at most one instance stream per draw"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{VertexAttribute, VertexFormat};

    fn bindings(list: &[(u32, VertexInputRate, &[u32])]) -> Vec<VertexBindingLayout> {
        list.iter()
            .map(|(stride, rate, locs)| VertexBindingLayout {
                stride: *stride,
                rate: *rate,
                attributes: locs
                    .iter()
                    .map(|l| VertexAttribute {
                        location: *l,
                        offset: 0,
                        format: VertexFormat::Float32x2,
                    })
                    .collect(),
            })
            .collect()
    }

    #[test]
    fn direct_location_arguments_are_collected() {
        let src = "@vertex fn vs_main(@location(0) p: vec3<f32>, @location(2) q: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }";
        assert_eq!(
            vertex_stage_input_locations("vs_main", src).unwrap(),
            [0, 2].into_iter().collect()
        );
    }

    #[test]
    fn struct_input_locations_are_flattened_including_nested() {
        let src = r#"
            struct Inner { @location(3) a: f32, }
            struct Vin { @location(0) p: vec2<f32>, inner: Inner, @location(1) q: vec3<f32> }
            @vertex fn vs_main(v: Vin) -> @builtin(position) vec4<f32> { return vec4<f32>(v.p, 0.0, 1.0); }"#;
        assert_eq!(
            vertex_stage_input_locations("vs_main", src).unwrap(),
            [0, 1, 3].into_iter().collect()
        );
    }

    #[test]
    fn builtin_inputs_are_not_locations() {
        let src = "@vertex fn vs_main(@builtin(vertex_index) i: u32, @location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 0.0, 1.0); }";
        assert_eq!(
            vertex_stage_input_locations("vs_main", src).unwrap(),
            [0].into_iter().collect()
        );
    }

    #[test]
    fn missing_entry_is_an_empty_set_not_an_error() {
        // Parsing succeeds; no entry matches → empty. The exact-set check
        // then rejects (bindings non-empty vs shader empty) — the error is
        // reported there, with both sets in the message.
        let src = "@vertex fn other(@location(0) p: vec2<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 0.0, 1.0); }";
        assert_eq!(
            vertex_stage_input_locations("vs_main", src).unwrap(),
            std::collections::BTreeSet::new()
        );
    }

    #[test]
    fn malformed_wgsl_is_compile_failed() {
        let err = vertex_stage_input_locations("vs_main", "this is not wgsl").unwrap_err();
        assert!(matches!(err, GraphicsError::CompileFailed { stage, .. } if stage == "vertex"));
        assert!(err.to_string().contains("vs_main"));
    }

    #[test]
    fn validate_rejects_two_vertex_rate_bindings() {
        let e = validate_vertex_bindings(&bindings(&[
            (8, VertexInputRate::Vertex, &[0]),
            (8, VertexInputRate::Vertex, &[1]),
        ]))
        .unwrap_err();
        assert!(matches!(e, GraphicsError::InvalidArgument { .. }));
        assert!(e.to_string().contains("at most one"));
    }

    #[test]
    fn validate_rejects_two_instance_rate_bindings() {
        let e = validate_vertex_bindings(&bindings(&[
            (16, VertexInputRate::Instance, &[0]),
            (16, VertexInputRate::Instance, &[1]),
        ]))
        .unwrap_err();
        assert!(e.to_string().contains("at most one instance stream"));
    }

    #[test]
    fn validate_rejects_duplicate_locations_across_bindings() {
        let e = validate_vertex_bindings(&bindings(&[
            (8, VertexInputRate::Vertex, &[0]),
            (16, VertexInputRate::Instance, &[0]),
        ]))
        .unwrap_err();
        assert!(e.to_string().contains("more than once"));
    }

    #[test]
    fn validate_rejects_zero_stride_with_attributes() {
        let e =
            validate_vertex_bindings(&bindings(&[(0, VertexInputRate::Vertex, &[0])])).unwrap_err();
        assert!(e.to_string().contains("stride 0"));
    }

    #[test]
    fn validate_accepts_one_vertex_one_instance_and_empty() {
        assert!(
            validate_vertex_bindings(&bindings(&[
                (8, VertexInputRate::Vertex, &[0]),
                (16, VertexInputRate::Instance, &[1])
            ]))
            .is_ok()
        );
        assert!(validate_vertex_bindings(&[]).is_ok());
    }
}

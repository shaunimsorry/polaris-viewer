// Copyright 2026 Shaun Ansari
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The composite of the Lit renderer (view modes design, sections 2.1 and 3.5): one full-screen triangle that reads the resolved HDR target and writes the
// picture. A shader module is look.wgsl and shading.wgsl (`toneCurve`), edges.wgsl (`wireInk`), the `types` section of scene.wgsl (for `outputTransform`),
// this file's declarations, then aoread.wgsl (`aoAt`). The HDR target holds the exposed radiance (the exposure was applied, and the clamp to
// `LOOK_HDR_MAX`, in the main pass). The steps, in order:
//   1. the ambient occlusion scales the sky light's share of each pixel (the target's alpha): `rgb * (1 - (1 - ao) * share)`, so a pixel lit by the
//      sun alone is not darkened;
//   2. the tone curve (`toneCurve`, shading.wgsl: a filmic curve, mid-grey 0.18 to 0.258, highlights that roll off), then the output encoding;
//   3. the wire overlay, in the pipeline made with `WIRE`: the alpha of the target is then the line's coverage (see lit.wgsl) and the ink is mixed into
//      the encoded colour, as edges.wgsl asks. The sky share is not in the target in such a frame, so step 1 is skipped.
// The output is encoded in the target's own format, as Flat writes it.
//
// For J6 (ambient occlusion): this pass has no uniform of its own. `aoAt(pixel)` is given the pixel only; an AO that needs the view (the inverse
// view-projection to turn a depth into a position, its own flags) binds the Lit uniform it was made for (`packLit`, `LIT_UNIFORM_BYTES`, `invertMat4`
// and `shadingText` are exported by render/lit/index.js) as one of its group-0 entries from `ao.layoutEntries()` / `ao.resources(f)`. A frame with the
// wire overlay on has no sky share in the target and takes no AO.

override WIRE: bool = false; // the pipeline of a frame with the wire overlay: alpha is the coverage of the lines

@group(0) @binding(0) var hdr: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)); // (0, 0), (2, 0), (0, 2): one triangle that covers the picture
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let pixel = vec2u(pos.xy);
  let c = textureLoad(hdr, pixel, 0);
  let ao = aoAt(pixel);
  var rgb = c.rgb;
  if (!WIRE) { rgb = c.rgb * (1.0 - (1.0 - ao) * c.a); }
  var out = outputTransform(toneCurve(rgb), 1.0);
  if (WIRE) { out = mix(out, wireInk(out), clamp(c.a, 0.0, 1.0)); }
  return vec4f(out, 1.0);
}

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

// The sky background of the Lit renderer (view modes design, section 3.6). A shader module is look.wgsl, shading.wgsl, then this file (it uses nothing of
// scene.wgsl). One full-screen triangle at the depth the target was cleared to, drawn at the end of the last main pass with the depth test "equal" and
// no depth write: only the samples nothing was drawn on pass it, so the sky is exact per sample at the silhouettes and never over geometry. The pixel
// is shaded once (the disc's edge is smoothed here, `skyDisc`).
//
// With `TERM_SKY_BACKGROUND` on the colour is the gradient normalised to the look's sky illuminance (shading.wgsl `skyBudget`: a deeper-coloured zenith,
// a horizon three times as bright), the sun's aureole and its disc; off, the flat sky colour. The sky is NOT hazed: the gradient is already the
// atmosphere (at the horizon it is the colour the haze of the ground takes, so the ground fades into it). The result goes through `toHdr` like every
// colour of the target. Alpha 0: no sky light in it, nothing for the AO to darken, no wire coverage.

override DEPTH_CLEAR: f32 = 0.0; // the depth the target is cleared to (the depth convention's `clear`)

@group(0) @binding(0) var<uniform> litu: LitUniform;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)); // (0, 0), (2, 0), (0, 2): one triangle that covers the picture
  return vec4f(p * 2.0 - 1.0, DEPTH_CLEAR, 1.0);
}

@fragment
fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let look = litu.look;
  let ndc = ndcOf(pos.xy, litu.view.size.xy);
  let ray = pixelRay(litu.view.invVp, ndc);
  let pixelAngle = length(fwidth(ray.dir)); // the angle one pixel covers; taken in uniform control flow, before any branch
  var radiance = skyFlatRadiance(look);
  if (lookTerm(look, TERM_SKY_BACKGROUND)) { radiance = skyRadiance(look, ray.dir, pixelAngle); }
  return vec4f(toHdr(radiance, look.exposure.x), 0.0);
}

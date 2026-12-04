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

// The selection outline (view modes design, section 6.2), two passes after the renderer's last pass, each with its own module. The file is cut
// into the sections below by the "// #section" lines (src/core/shadertext.js `section`).
//
//   mask   the selected work items, listed on the CPU, are drawn into a one-sample r8unorm mask. A fragment writes a level that says
//          whether it is the active object (the one selected last) or another selected object, and whether it is in front of what the
//          renderer drew (a manual depth test against sample 0 of the stored depth, which may be multisampled; the type of the
//          texture is the text DEPTH_TEXTURE, set by outline.js) or behind it. The blend is "max", so a visible fragment beats a hidden
//          one and the active object beats the others at the same pixel, and the faces of an object need no ordering. The module is the
//          sections `types`, `frame`, `pool`, `pull`, `bindings` and `vertex` of scene.wgsl followed by this section.
//   edge   a full-screen triangle that draws, over the picture, a line 2 pixels wide round the mask: a pixel outside the mask with a mask
//          pixel within 2 pixels. The colour is light orange for the active object and darker orange for the others; where the object
//          is hidden behind others the line is fainter.

// #section mask
const OUTLINE_SKIP_DEPTH: u32 = 1u;   // flag: no depth test (planted break `outline-ignores-depth`)

// the levels written to the mask: 0 is nothing; the edge pass reads them back with the same numbers
const LEVEL_HIDDEN_OTHER: f32 = 0.1;
const LEVEL_HIDDEN_ACTIVE: f32 = 0.25;
const LEVEL_VISIBLE_OTHER: f32 = 0.6;
const LEVEL_VISIBLE_ACTIVE: f32 = 1.0;

struct OutlineParams { activeFrom: u32, flags: u32, pad0: u32, pad1: u32 }

@group(2) @binding(0) var<storage, read> list: array<u32>;       // the work items to draw
@group(2) @binding(1) var<uniform> params: OutlineParams;        // activeFrom: the first instance that belongs to the active object
@group(2) @binding(2) var sceneDepth: DEPTH_TEXTURE;             // what the renderer left in the depth buffer (reversed: 1 near, 0 far)

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) @interpolate(flat) isActive: u32,
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var o: VOut;
  o.pos = vec4f(2.0, 2.0, 2.0, 1.0); // outside the clip volume: the triangle is dropped (a hidden node is dropped by clusterVertex)
  o.isActive = 0u;
  let cv = clusterVertex(list[ii], vi);
  if (!cv.ok) { return o; }
  o.pos = frame.vp * vec4f(cv.rel, 1.0);
  o.isActive = select(0u, 1u, ii >= params.activeFrom);
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) f32 {
  let stored = textureLoad(sceneDepth, vec2i(i.pos.xy), 0);
  // in front, or on the surface the renderer drew: the same triangle is drawn at the pixel centre here and at sample 0 there, so the depth
  // may differ by what it changes over a pixel (fwidth) and by the rounding of the depth itself
  let slack = 2.0 * fwidth(i.pos.z) + 5.0e-4 * stored;
  var visible = i.pos.z + slack >= stored;
  if ((params.flags & OUTLINE_SKIP_DEPTH) != 0u) { visible = true; }
  if (i.isActive == 1u) { return select(LEVEL_HIDDEN_ACTIVE, LEVEL_VISIBLE_ACTIVE, visible); }
  return select(LEVEL_HIDDEN_OTHER, LEVEL_VISIBLE_OTHER, visible);
}

// #section edge
const LEVEL_ACTIVE_FROM: f32 = 0.2;     // a level from here up is the active object, below it another one (both levels of "hidden" are below 0.4)
const LEVEL_VISIBLE_FROM: f32 = 0.4;    // from here up the object is in front, below it behind
const LEVEL_NONE: f32 = 0.02;           // below this the mask is empty
const ACTIVE_COLOUR: vec3f = vec3f(1.0, 0.74, 0.28);   // light orange (sRGB values: the canvas takes them as they are)
const OTHER_COLOUR: vec3f = vec3f(0.85, 0.42, 0.04);   // darker orange
const HIDDEN_ALPHA: f32 = 0.4;

@group(0) @binding(0) var maskTex: texture_2d<f32>;

struct EdgeOut { @builtin(position) pos: vec4f }

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> EdgeOut {
  var o: EdgeOut;
  let x = f32((vi << 1u) & 2u);
  let y = f32(vi & 2u);
  o.pos = vec4f(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  return o;
}

@fragment
fn fs(@builtin(position) p: vec4f) -> @location(0) vec4f {
  let size = vec2i(textureDimensions(maskTex));
  let c = vec2i(p.xy);
  if (textureLoad(maskTex, c, 0).r > LEVEL_NONE) { discard; } // inside the mask: the picture shows
  var best = 0.0;
  for (var dy = -2; dy <= 2; dy++) {
    for (var dx = -2; dx <= 2; dx++) {
      if (dx * dx + dy * dy > 5) { continue; } // a round brush: the corners of the square are out
      let q = c + vec2i(dx, dy);
      if (q.x < 0 || q.y < 0 || q.x >= size.x || q.y >= size.y) { continue; }
      best = max(best, textureLoad(maskTex, q, 0).r);
    }
  }
  if (best <= LEVEL_NONE) { discard; }
  // the levels of the active object are 0.25 (hidden) and 1.0 (visible); the others are 0.1 and 0.6
  let isActive = (best >= LEVEL_ACTIVE_FROM && best < LEVEL_VISIBLE_FROM) || best >= 0.8;
  let colour = select(OTHER_COLOUR, ACTIVE_COLOUR, isActive);
  return vec4f(colour, select(HIDDEN_ALPHA, 1.0, best >= LEVEL_VISIBLE_FROM));
}

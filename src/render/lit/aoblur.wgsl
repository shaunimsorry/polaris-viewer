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

// The ambient occlusion blur of the Lit renderer (view modes design, section 3.5): two passes of 7 taps (horizontal, then vertical) over the half-size
// occlusion, each tap weighted by a binomial kernel and by how near it is to the centre's plane (`aoGap`: the centre's depth extended along its depth slope on
// the axis, as the lookup in aoread.wgsl does), so that the 4x4 pattern of the kernel is smoothed away and an edge of depth is not blurred across. The module is
// the `common` section of aoread.wgsl, then this file. The texture holds (occlusion, depth) per texel, so a tap is one fetch; the weights have no branch on the
// data (a tap off the picture or on the sky has the weight 0). A texel on the sky is 1 and is no tap of another.

override HORIZONTAL: bool = true; // the pipeline of the first pass (across) or of the second (down)

@group(0) @binding(0) var<uniform> aop: AoParams;
@group(0) @binding(1) var aoIn: texture_2d<f32>; // the occlusion to blur (x) and the depth of the texel (y; 0 on the sky), rg32float

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)); // (0, 0), (2, 0), (0, 2): one triangle that covers the target
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fsBlur(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let j = vec2i(pos.xy);
  let size = vec2i(aop.size.zw);
  let c = textureLoad(aoIn, j, 0).xy;
  if (aoIsSky(c.y)) { return vec4f(1.0, 0.0, 0.0, 0.0); }
  let axis = select(vec2i(0, 1), vec2i(1, 0), HORIZONTAL);
  var taps = array<f32, 7>(1.0, 6.0, 15.0, 20.0, 15.0, 6.0, 1.0);
  var v: array<vec2f, 7>;
  var usable: array<bool, 7>;
  for (var i = 0; i < 7; i++) {
    let q = j + axis * (i - 3);
    v[i] = textureLoad(aoIn, clamp(q, vec2i(0), size - vec2i(1)), 0).xy;
    usable[i] = all(q >= vec2i(0)) && all(q < size) && !aoIsSky(v[i].y);
  }
  let slope = aoSlope(c.y - v[2].y, usable[2], v[4].y - c.y, usable[4]); // depth per texel along the axis
  var sum = 0.0;
  var weights = 0.0;
  for (var i = 0; i < 7; i++) {
    let w = select(0.0, taps[i] * aoWeight(aoGap(c.y + slope * f32(i - 3), v[i].y, aop)), usable[i]);
    sum += v[i].x * w;
    weights += w;
  }
  return vec4f(sum / weights, c.y, 0.0, 0.0);
}

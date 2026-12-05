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

// The ambient occlusion lookup of the Lit composite (view modes design, sections 3.5, 8.3 and 11), and what every pass of the chain shares. The text is cut
// into two sections by the "// #section" lines (as scene.wgsl is):
//   common   the uniform `AoParams` and the functions of depth that the kernel (ao.wgsl), the blur (aoblur.wgsl) and the lookup all use: no bindings, so that
//            ao.js puts it in front of each of them;
//   lookup   the bindings of group 0 of the composite (binding 0 is the HDR target; see ao.js `layoutEntries`) and `aoAt`; the composite's module gets the
//            whole file, after composite.wgsl's own declarations.
//
// The chain (ao.js): the depth of the main pass (4 samples) is copied once, sample 0, into `aoFull` (r32float, the size of the picture: reading the 4-sample
// depth anywhere else costs 18 to 47 ms on the AMD, section 11); `aoHalf` takes every second pixel of that (the pixel 2j of the picture is the texel j: its
// position is that pixel's, so a flat surface stays flat); the kernel makes the occlusion of the half-size texels, two blur passes smooth it (depth aware), and
// this lookup reads it back at the full size with weights that follow the depth. The kernel and the blurs write two numbers per texel, (occlusion, depth), to
// an rg32float texture, so that a tap of the blur or of the lookup is one fetch (and the lookup's four taps are two gathers).
//
// Depth is the frame's: reversed, 1 on the near plane and 0 at infinity (or at the far end of an orthographic range). A pixel nothing was drawn on has depth 0:
// it is the sky and takes no part (the sky guard: a position from depth 0 is a division by zero).

// #section common

/** The uniform of every pass of the chain (ao.js `packAo`): 112 bytes. */
struct AoParams {
  invVp: mat4x4f, // the inverse of the camera-relative view-projection (the Lit uniform's `view.invVp`)
  size: vec4f,    // x, y: the picture in pixels; z, w: the half-size textures in pixels
  look: vec4f,    // x: the radius (m), y: the strength, z: 0, w: the length of an orthographic view's depth range in metres (0 in a perspective view)
  flags: vec4f,   // x: 1 when the occlusion of this frame was made and is to be read, 0 when it was not (the lookup then answers 1)
}

/** What a distance from the centre's plane must be to count as an edge (see `aoGap`): the weight of a neighbour is 1 / (AO_GAP_EPS + gap^2). */
const AO_GAP_EPS: f32 = 1e-4;

/** The normalised device coordinates of the centre of the pixel `px` of a picture of `size` pixels, y up. */
fn aoNdc(px: vec2f, size: vec2f) -> vec2f {
  return vec2f((px.x + 0.5) / size.x * 2.0 - 1.0, 1.0 - (px.y + 0.5) / size.y * 2.0);
}

/**
 * The camera-relative position of the point under `ndc` at depth `depth`, from the inverse view-projection alone, so that it holds for every projection that has
 * the depth convention above: the homogeneous result is divided by its w (a perspective matrix gives it the distance, an orthographic one 1). Only a depth > 0
 * may be given: depth 0 is a point at infinity.
 */
fn aoPosition(m: mat4x4f, ndc: vec2f, depth: f32) -> vec3f {
  let h = m * vec4f(ndc, depth, 1.0);
  return h.xyz / h.w;
}

/** Was nothing drawn here (the sky)? The depth is cleared to 0. */
fn aoIsSky(d: f32) -> bool {
  return d <= 0.0;
}

/**
 * How far a neighbour's depth `dt` is from the centre's plane there, as a number that is 0 on the plane and about 1 for a surface twice as far: `plane` is the depth
 * the centre's own surface has at the neighbour (its depth extended along its depth gradient: the depth of a plane is linear over the picture, in a perspective
 * view and in an orthographic one), and in a perspective view the gap is the relative difference of the distances (depth is one over distance), in an
 * orthographic one the difference in metres over four radii. No branch on the data: the sky is the caller's weight of 0.
 */
fn aoGap(plane: f32, dt: f32, p: AoParams) -> f32 {
  let persp = abs(1.0 - plane / max(dt, 1e-9));
  let ortho = abs(plane - dt) * p.look.w / (4.0 * max(p.look.x, 1e-3));
  return select(persp, ortho, p.look.w > 0.0);
}

/** The weight of a neighbour that is `gap` from the centre's plane (before the kernel's own weight): about 1 / eps on the plane, small off it. */
fn aoWeight(gap: f32) -> f32 {
  return 1.0 / (AO_GAP_EPS + gap * gap);
}

/** The slope of the centre's surface from the two one-sided differences `a` and `b` (when they are usable): the one that is smaller, so that the other side of an edge does not tilt it; 0 when neither is. */
fn aoSlope(a: f32, aValid: bool, b: f32, bValid: bool) -> f32 {
  let useA = aValid && (!bValid || abs(a) <= abs(b));
  return select(select(0.0, b, bValid), a, useA);
}

// #section lookup

@group(0) @binding(1) var<uniform> aop: AoParams;
@group(0) @binding(2) var aoFull: texture_2d<f32>; // the depth of the picture, r32float
@group(0) @binding(3) var aoTex: texture_2d<f32>;  // the occlusion at half size after the blur (x: 0 (fully occluded) to 1) and the depth of the texel (y; 0: the sky), rg32float
@group(0) @binding(4) var aoSamp: sampler;         // non-filtering: only for the gathers

/**
 * The occlusion of the sky light at the pixel `pixel` (integer pixel coordinates of the picture), 0 (fully occluded) to 1 (open). The composite scales the sky
 * share of the radiance by `1 - (1 - ao) * share`. 1 where the frame has no occlusion (a policy that skipped it, the toggle off) and on the sky.
 * The occlusion texel j is the one of the picture's pixel 2j: a pixel takes the (up to) four texels around it, each with its bilinear weight over
 * 1 / (AO_GAP_EPS + gap^2), the gap being the distance of the texel's depth from the pixel's plane (the pixel's depth, extended along the slope that its four
 * neighbours give), so an edge of depth is not blurred across, not even a step of a metre at thirty. The strength is the exponent: 0 gives 1, 2 darkens twice as much.
 * Fetches: two gathers of the full-size depth (the pixel and its four neighbours), two of the half-size texture (the four texels' occlusion and depth).
 */
fn aoAt(pixel: vec2u) -> f32 {
  if (aop.flags.x == 0.0) { return 1.0; }
  let full = aop.size.xy;
  let pf = vec2f(pixel);
  // the block (px-1..px, py-1..py) and the block (px..px+1, py..py+1): a gather returns (x, y, z, w) = (bottom left, bottom right, top right, top left) of its 2x2 block, the bottom being the larger y
  let ga = textureGather(0, aoFull, aoSamp, pf / full);
  let gb = textureGather(0, aoFull, aoSamp, (pf + vec2f(1.0)) / full);
  let d = ga.y;
  if (aoIsSky(d)) { return 1.0; }
  let left = ga.x; let up = ga.z; let right = gb.z; let down = gb.x;
  let lv = pixel.x > 0u && !aoIsSky(left);
  let rv = pixel.x + 1u < u32(full.x) && !aoIsSky(right);
  let uv = pixel.y > 0u && !aoIsSky(up);
  let dv = pixel.y + 1u < u32(full.y) && !aoIsSky(down);
  let slope = vec2f(aoSlope(d - left, lv, right - d, rv), aoSlope(d - up, uv, down - d, dv)); // depth per pixel
  let j0 = vec2i(pixel / 2u);
  let hp = vec2f(vec2i(pixel) - 2 * j0); // 0 or 1: where the pixel is between the texels j0 and j0 + 1 (in pixels)
  let at = (vec2f(j0) + vec2f(1.0)) / aop.size.zw;
  let g0 = textureGather(0, aoTex, aoSamp, at);
  let g1 = textureGather(1, aoTex, aoSamp, at);
  let occ = vec4f(g0.w, g0.z, g0.x, g0.y); // the texels (0,0), (1,0), (0,1), (1,1) of the block
  let dep = vec4f(g1.w, g1.z, g1.x, g1.y);
  let f = hp * 0.5;
  var sum = 0.0;
  var weights = 0.0;
  for (var k = 0; k < 4; k++) {
    let dx = k & 1;
    let dy = k >> 1;
    let bilinear = select(1.0 - f.x, f.x, dx == 1) * select(1.0 - f.y, f.y, dy == 1);
    let offset = vec2f(f32(2 * dx), f32(2 * dy)) - hp; // from the pixel to the texel's pixel
    let plane = d + dot(slope, offset);
    let w = select(0.0, bilinear * aoWeight(aoGap(plane, dep[k], aop)), dep[k] > 0.0 && bilinear > 0.0);
    sum += occ[k] * w;
    weights += w;
  }
  if (weights <= 0.0) { return 1.0; }
  return pow(max(sum / weights, 1e-4), aop.look.y);
}

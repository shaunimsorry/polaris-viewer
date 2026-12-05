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

// The shadow lookup of the Lit renderer (view modes design, sections 3.4 and 8.3). The text is part of Lit's main-pass module, after `look.wgsl`,
// `shading.wgsl` and the sections of `scene.wgsl`, so it reads `litu` (the `LitUniform` of shading.wgsl: the look and the view). The bindings are
// group 2 of the main pass, 3 and up (`shadows.js` `layoutEntries` declares the same; 30 is Lit's own).
//
// Four maps (index 0 to 3): the cascades C0, C1, C2, and the static map of the whole scene. C0 is a texture of its own (its side may be 4096), the
// others are the layers 0 to 2 of one array. A map is found for the point by its view distance (`ShadowMap.par.w`: a cascade is used up to its
// needed distance and gives way to the next over its last tenth) and by whether the point is inside its box (a map fades out over the last texels of
// its sides); the weights of the maps that hold the point are taken front to back, and what no map holds is in the sun. A map that may not be used
// (`off.w` is 0: it was made for another scene or sun, or it is not made yet) is skipped, so the old picture of a reload is never read.
//
// The point is moved along the face's normal by a fraction of a texel of the map (normal offset: less where the face turns to the sun). The face's normal is the
// cross product of the derivatives of the position, as lit.wgsl takes it for a primitive that has no NORMAL, turned to the side of the shading normal: the plane the taps
// compare at and the offset are those of the triangle that is drawn (the depth map holds triangles), not of the smooth normal, which on a low-poly sphere or under a normal
// map is not that plane and would put bands of acne near the terminator. The shading normal decides only whether the sun reaches the surface at all (it is the BRDF's). The two near maps (C0, C1) are read
// with four hardware compare taps, half a texel off the point on both axes: each tap is a 2 x 2 bilinear compare, so together they weigh a 3 x 3 square of texels
// (1 2 1 / 2 4 2 / 1 2 1) and the edge of a shadow is a ramp of about three texels (about 22 mm for C0), not a staircase. The far maps (C2 and the static map, texels of
// 22 cm and more) are read with one such tap: a 2 x 2 bilinear compare, a quarter of the cost, on the pixels that are most of an overview. Each tap compares at its own
// depth: the plane of the surface through the point, worked out from the normal (no derivatives), carried to the tap's place, less a bias that covers what is left of the
// tilt inside the bilinear footprint (`bias`, texels of the map: a half texel round each of four taps, a whole texel round the single one) and a small constant. A
// tilt-free bias would have to cover 1.5 texels of the tilt and leave no shadow to a 20 mm step (its caster is 26 mm nearer the light than the ground behind it, 3.6 texels of C0).
// The compare is textureSampleCompareLevel: it needs no derivatives, so the lookup may sit under a branch that a pixel takes on its own.

struct ShadowMap {
  ax: vec4f,  // xyz: the light's x axis / (2 * half side), w: 0.5      u = ax.xyz . q + ax.w
  ay: vec4f,  // xyz: minus the light's y axis / (2 * half side), w: 0.5   v = ay.xyz . q + ay.w
  az: vec4f,  // xyz: the light's forward axis / depth range             depth = az.xyz . q  (0 at the light's eye, 1 at the far end)
  off: vec4f, // xyz: camera position minus the light's eye (q = rel + off), w: 1 when the map may be used
  par: vec4f, // x: texel size (m), y: half side (m), z: depth range (m), w: view distance up to which the map is used (0: no limit)
}

struct ShadowUniform {
  maps: array<ShadowMap, 4>,
  bias: vec4f, // x: normal offset (texels, times the sine of the angle between the normal and the sun), y: the share of the tilt in a half texel that the depth bias covers, z: constant bias (texels), w: the largest tilt taken (metres along the rays per metre across them)
  far: vec4f,  // x: the normal offset of C2 and the static map (texels); y: 1 takes the bias from the shading normal (a planted break of the tests); z: 1 gives no share to the next map of what a fading one leaves (the same)
}

@group(2) @binding(3) var<uniform> shadowU: ShadowUniform;
@group(2) @binding(4) var shadowNear: texture_depth_2d;
@group(2) @binding(5) var shadowFar: texture_depth_2d_array;
@group(2) @binding(6) var shadowSampler: sampler_comparison;

/** One compare tap of map `c` (0 is the near texture, 1 to 3 the layers of the array): 1 in the sun, 0 in shadow, in between for the bilinear weights. */
fn shadowTap(c: u32, uv: vec2f, z: f32) -> f32 {
  if (c == 0u) { return textureSampleCompareLevel(shadowNear, shadowSampler, uv, z); }
  return textureSampleCompareLevel(shadowFar, shadowSampler, uv, i32(c) - 1, z);
}

/** The share of the sun that map `c` lets through at `rel`, and in y how much the map counts there (0: it does not hold the point). `n` is the face's normal and `nl` is n . sun, kept away from 0. */
fn shadowMapAt(c: u32, rel: vec3f, n: vec3f, sinT: f32, nl: f32, dist: f32) -> vec2f {
  let m = shadowU.maps[c];
  if (m.off.w < 0.5) { return vec2f(1.0, 0.0); }
  var weight = 1.0;
  if (m.par.w > 0.0) { weight = 1.0 - smoothstep(m.par.w * 0.9, m.par.w, dist); }
  if (weight <= 0.0) { return vec2f(1.0, 0.0); }
  let texel = m.par.x;
  let q = rel + m.off.xyz + n * (texel * select(shadowU.far.x, shadowU.bias.x, c < 2u) * sinT);
  let uv = vec2f(dot(m.ax.xyz, q) + m.ax.w, dot(m.ay.xyz, q) + m.ay.w);
  let side = f32(select(textureDimensions(shadowFar).x, textureDimensions(shadowNear).x, c == 0u));
  let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y)); // the distance to the nearest side of the map, as a share of it
  weight = weight * smoothstep(2.0 / side, 2.0 / side + 0.04, edge);
  if (weight <= 0.0) { return vec2f(1.0, 0.0); }
  // the surface's plane in the light's frame: moving a metres along the light's x axis and b along its y, the depth along the rays changes by a * sx + b * sy
  let width = 2.0 * m.par.y;
  let sx = clamp(dot(n, m.ax.xyz) * width / nl, -shadowU.bias.w, shadowU.bias.w);
  let sy = clamp(-dot(n, m.ay.xyz) * width / nl, -shadowU.bias.w, shadowU.bias.w);
  let multi = c < 2u; // four taps for the near maps, one for the far ones
  let z0 = dot(m.az.xyz, q) - texel * (shadowU.bias.z + shadowU.bias.y * select(1.0, 0.5, multi) * (abs(sx) + abs(sy))) / m.par.z;
  let h = 0.5 * texel / m.par.z; // the depth change of the plane over half a texel along each axis, with sx and sy
  if (z0 - h * (abs(sx) + abs(sy)) >= 1.0) { return vec2f(1.0, weight); } // beyond the far end: nothing is behind it that could shade it
  if (!multi) { return vec2f(shadowTap(c, uv, clamp(z0, 0.0, 1.0)), weight); }
  let d = 0.5 / side;
  let lit = 0.25 * (
    shadowTap(c, uv + vec2f(-d, -d), clamp(z0 + h * (-sx + sy), 0.0, 1.0)) +
    shadowTap(c, uv + vec2f(d, -d), clamp(z0 + h * (sx + sy), 0.0, 1.0)) +
    shadowTap(c, uv + vec2f(-d, d), clamp(z0 + h * (-sx - sy), 0.0, 1.0)) +
    shadowTap(c, uv + vec2f(d, d), clamp(z0 + h * (sx - sy), 0.0, 1.0)));
  return vec2f(lit, weight);
}

/**
 * The share of the sun that reaches the point, 0 (all shadow) to 1 (all sun). `rel` is the camera-relative world position, `n` the unit
 * shading normal, `dist` the distance from the eye along the view ray (the cascade is chosen by it). Called in uniform control flow (it takes derivatives of `rel`), only when
 * `TERM_SHADOWS` is on.
 */
fn shadowAt(rel: vec3f, n: vec3f, dist: f32) -> f32 {
  // the face's normal, from the derivatives (taken first, in uniform control flow), on the side of the shading normal; a degenerate face has the shading normal
  var nf = cross(dpdx(rel), dpdy(rel));
  let len = length(nf);
  if (len > 0.0) { nf = nf / len; } else { nf = n; }
  if (dot(nf, n) < 0.0) { nf = -nf; }
  if (shadowU.far.y > 0.5) { nf = n; } // planted break: the bias is taken from the shading normal
  if (dot(n, litu.look.sun.xyz) <= 0.0) { return 0.0; } // the shading normal faces away from the sun: the BRDF takes no sun there
  let nl = dot(nf, litu.look.sun.xyz);
  let sinT = sqrt(max(1.0 - nl * nl, 0.0));
  // a face that turns from the sun while the smooth normal does not (the terminator of a low-poly sphere) is behind the lit side of its own body: its plane keeps its sign
  let nlc = select(max(nl, 0.05), min(nl, -0.05), nl < 0.0);
  // front to back: each map takes the weight it holds the point with, the next is looked at only while some weight is left (the four calls are unrolled: the map is a constant in each)
  let drop = shadowU.far.z > 0.5; // planted break: what a fading map leaves is dropped instead of handed to the next
  var r = shadowMapAt(0u, rel, nf, sinT, nlc, dist);
  var share = r.y * r.x;
  var left = select(1.0 - r.y, 0.0, drop && r.y > 0.0);
  if (left >= 0.004) { r = shadowMapAt(1u, rel, nf, sinT, nlc, dist); share += left * r.y * r.x; left = select(left * (1.0 - r.y), 0.0, drop && r.y > 0.0); }
  if (left >= 0.004) { r = shadowMapAt(2u, rel, nf, sinT, nlc, dist); share += left * r.y * r.x; left *= 1.0 - r.y; }
  if (left >= 0.004) { r = shadowMapAt(3u, rel, nf, sinT, nlc, dist); share += left * r.y * r.x; left *= 1.0 - r.y; }
  return share + left; // what no map holds is in the sun
}

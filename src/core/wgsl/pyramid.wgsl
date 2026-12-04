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

// The depth pyramid (occlusion). Each texel holds the FARTHEST depth of the region it covers, so
// a box that is behind that depth is behind everything in the region. Depth is reversed-Z
// (larger = nearer), so "farthest" is the minimum.
//
// Level 0 has half the size of the depth buffer in each direction and reads the 2 x 2 pixels, all
// samples, under each texel; every later level halves the one before. Sizes are floor(size / 2),
// at least 1. When the source size is odd, the last texel of the row (or column) also takes the
// extra source texel, so no source texel is left out: the pyramid never claims more than the
// depth buffer holds.
//
//   fromDepthMs  level 0 from a multisampled depth texture (4 samples)
//   fromDepth    level 0 from a single-sample depth texture
//   fromLevel    level n from level n - 1
//
// Level 0 is where the time goes (reading the 4-sample depth: 59 MB at 2560 x 1440), so each of its
// threads reads one pixel (all of its samples) and a workgroup of
// 16 x 16 threads reduces the 2 x 2 pixels of each texel through workgroup memory; on an integrated
// GPU that is 20 % faster than one thread reading the 16 values of a texel. Every sample is still
// read: a pyramid that left one out could not promise to be at most the nearest depth of a region.
//
// params.x: planted-break bits (bit 0: nearest instead of farthest, bit 1: the extra texel of an
// odd size is dropped, bit 2: only sample 0 of a multisampled texel is read).

@group(0) @binding(0) var srcMs: texture_depth_multisampled_2d;
@group(0) @binding(1) var dst: texture_storage_2d<r32float, write>;
@group(0) @binding(2) var<uniform> params: vec4u;
@group(0) @binding(3) var srcDepth: texture_depth_2d;
@group(0) @binding(4) var srcLevel: texture_2d<f32>;

const GROUP_SIZE: u32 = 8u;

fn farther(a: f32, b: f32) -> f32 {
  return select(min(a, b), max(a, b), (params.x & 1u) != 0u); // planted break: the nearer one
}

/** True for the texels that read a third row or column: the last of an odd size. */
fn isEdge(g: vec2u, dstSize: vec2u, srcSize: vec2u) -> bool {
  if ((params.x & 2u) != 0u) { return false; } // planted break: the odd edge is dropped
  return ((srcSize.x & 1u) == 1u && g.x == dstSize.x - 1u) || ((srcSize.y & 1u) == 1u && g.y == dstSize.y - 1u);
}

/** Source texels read for an edge texel: 2 per direction, 3 where the size is odd. */
fn edgeExtent(g: vec2u, dstSize: vec2u, srcSize: vec2u) -> vec2u {
  var e = vec2u(2u);
  if ((srcSize.x & 1u) == 1u && g.x == dstSize.x - 1u) { e.x = 3u; }
  if ((srcSize.y & 1u) == 1u && g.y == dstSize.y - 1u) { e.y = 3u; }
  return e;
}

fn finish(g: vec2u, z: f32) {
  textureStore(dst, g, vec4f(z, 0.0, 0.0, 0.0));
}

/** All samples of one pixel of the multisampled depth. */
fn pixelMs(at: vec2u) -> f32 {
  var z = textureLoad(srcMs, at, 0);
  if ((params.x & 4u) == 0u) { // planted break: the first sample only
    z = farther(z, textureLoad(srcMs, at, 1));
    z = farther(z, textureLoad(srcMs, at, 2));
    z = farther(z, textureLoad(srcMs, at, 3));
  }
  return z;
}

var<workgroup> tile: array<f32, 256>; // the farthest depth of 16 x 16 pixels, one per thread

/** The farthest of the 2 x 2 pixels of texel `l` (0 to 7 in each direction) of the workgroup's tile. */
fn reduceTile(l: vec2u) -> f32 {
  let i = l.y * 32u + l.x * 2u;
  return farther(farther(tile[i], tile[i + 1u]), farther(tile[i + 16u], tile[i + 17u]));
}

@compute @workgroup_size(16, 16)
fn fromDepthMs(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l3: vec3u) {
  let l = l3.xy;
  let sd = textureDimensions(srcMs);
  let last = sd - vec2u(1u);
  tile[l.y * 16u + l.x] = pixelMs(min(wg.xy * 16u + l, last));
  workgroupBarrier();
  let dd = textureDimensions(dst);
  let g = wg.xy * 8u + l;
  if (l.x >= 8u || l.y >= 8u || g.x >= dd.x || g.y >= dd.y) { return; }
  var z = reduceTile(l);
  if (isEdge(g, dd, sd)) {
    let b = g * 2u;
    let e = edgeExtent(g, dd, sd);
    for (var j = 0u; j < e.y; j++) {
      for (var i = 0u; i < e.x; i++) { z = farther(z, pixelMs(min(b + vec2u(i, j), last))); }
    }
  }
  finish(g, z);
}

@compute @workgroup_size(16, 16)
fn fromDepth(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) l3: vec3u) {
  let l = l3.xy;
  let sd = textureDimensions(srcDepth);
  let last = sd - vec2u(1u);
  tile[l.y * 16u + l.x] = textureLoad(srcDepth, min(wg.xy * 16u + l, last), 0);
  workgroupBarrier();
  let dd = textureDimensions(dst);
  let g = wg.xy * 8u + l;
  if (l.x >= 8u || l.y >= 8u || g.x >= dd.x || g.y >= dd.y) { return; }
  var z = reduceTile(l);
  if (isEdge(g, dd, sd)) {
    let b = g * 2u;
    let e = edgeExtent(g, dd, sd);
    for (var j = 0u; j < e.y; j++) {
      for (var i = 0u; i < e.x; i++) { z = farther(z, textureLoad(srcDepth, min(b + vec2u(i, j), last), 0)); }
    }
  }
  finish(g, z);
}

@compute @workgroup_size(8, 8)
fn fromLevel(@builtin(global_invocation_id) g: vec3u) {
  let dd = textureDimensions(dst);
  if (g.x >= dd.x || g.y >= dd.y) { return; }
  let sd = textureDimensions(srcLevel);
  let last = sd - vec2u(1u);
  let b = g.xy * 2u;
  var z = farther(farther(textureLoad(srcLevel, min(b, last), 0).r, textureLoad(srcLevel, min(b + vec2u(1u, 0u), last), 0).r),
                  farther(textureLoad(srcLevel, min(b + vec2u(0u, 1u), last), 0).r, textureLoad(srcLevel, min(b + vec2u(1u, 1u), last), 0).r));
  if (isEdge(g.xy, dd, sd)) {
    let e = edgeExtent(g.xy, dd, sd);
    for (var j = 0u; j < e.y; j++) {
      for (var i = 0u; i < e.x; i++) { z = farther(z, textureLoad(srcLevel, min(b + vec2u(i, j), last), 0).r); }
    }
  }
  finish(g.xy, z);
}

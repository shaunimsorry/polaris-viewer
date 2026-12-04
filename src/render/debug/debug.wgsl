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

// The Debug renderer: the same draw as Flat (one drawIndirect per raster bucket, vertex pulling), but the fragment writes
// a colour that says something about the surface instead of a lit colour. A module is the sections `types`, `frame`, `shade`,
// `pool`, `pull`, `bindings` and `vertex` of src/core/wgsl/scene.wgsl, then this file.
//
// The view is a uniform (`bucket.y`), so changing it costs nothing:
//   0 clusters    hash of the cluster number
//   1 objects     hash of the node's slot in the nodes table (what the pick pass reports for it)
//   2 materials   hash of the material's slot in the materials table
//   3 normals     the world normal of the face, turned to face the viewer, as (n + 1) / 2
//   4 phase       blue: drawn in phase 1 (visible last frame); orange: found in phase 2; grey: no occlusion (one phase)
//   5 depth       distance bands of 1 m up to 10 m, 10 m up to 100 m, 100 m beyond; a hue for each decade, light and dark in turn
//   6, 7, 9 (test only) the planted breaks: depth in bands of 1 m only; objects by work item number; normals not turned to the viewer
// The colours are display values written as they are (no output transform). hashColour and depthBand have the same
// text in JavaScript (src/render/debug/index.js), which the picture tests compare against.

// An indexed draw (vertex reuse, `INDEXED`, a pipeline constant) is one instance whose vertex index is the culler's index stream entry: the work item is
// vi / DRAW_SLOTS and the slot (the cluster's canonical slot) vi % DRAW_SLOTS. Every id below belongs to the work item (its cluster, node, material, number),
// never to the slot, as a shared vertex needs.
override INDEXED: bool = false;

@group(2) @binding(0) var<storage, read> lists: array<u32>;
@group(2) @binding(1) var<uniform> bucket: vec4u; // x: first entry of this bucket's list, y: view, z: phase (0 first, 1 second, 2 the only one)

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) @interpolate(flat) id: u32,
}

/** A well-mixed 32-bit hash (one-to-one, so two ids never share a hash). */
fn hash32(x: u32) -> u32 {
  var h = x;
  h = h ^ (h >> 16u);
  h = h * 0x7feb352du;
  h = h ^ (h >> 15u);
  h = h * 0x846ca68bu;
  h = h ^ (h >> 16u);
  return h;
}

/** Bytes 51..255 from the hash's three low bytes (never near black), each the exact value of a unorm8 channel. */
fn hashColour(id: u32) -> vec3f {
  let h = hash32(id + 0x9e3779b9u);
  let r = 51u + ((h & 255u) * 204u) / 255u;
  let g = 51u + (((h >> 8u) & 255u) * 204u) / 255u;
  let b = 51u + (((h >> 16u) & 255u) * 204u) / 255u;
  return vec3f(f32(r), f32(g), f32(b)) / 255.0;
}

/** The colour of the distance band that `d` metres falls in. */
fn depthBand(d: f32) -> vec3f {
  var hue = vec3f(1.0, 0.35, 0.25);
  var unit = 1.0;
  if (d >= 100.0) {
    hue = vec3f(0.3, 0.5, 1.0);
    unit = 100.0;
  } else if (d >= 10.0) {
    hue = vec3f(0.3, 0.9, 0.35);
    unit = 10.0;
  }
  let n = u32(floor(d / unit));
  return hue * select(0.55, 1.0, (n & 1u) == 0u);
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  var wi = 0u;
  var slot = vi;
  if (INDEXED) { wi = vi / DRAW_SLOTS; slot = vi % DRAW_SLOTS; } else { wi = lists[bucket.x + ii]; }
  let cv = clusterVertex(wi, slot);
  var o: VOut;
  if (!cv.ok) {
    o.pos = vec4f(2.0, 2.0, 2.0, 1.0); // outside the clip volume: the triangle is dropped
    o.rel = vec3f(0.0);
    o.id = 0u;
    return o;
  }
  let w = work[wi]; // x: cluster, y: item
  var id = 0u;
  switch bucket.y {
    case 0u: { id = w.x; }
    case 1u: { id = cv.node; }
    case 2u: { id = items[w.y].material; }
    case 7u: { id = wi; }
    default: { }
  }
  o.pos = frame.vp * vec4f(cv.rel, 1.0);
  o.rel = cv.rel;
  o.id = id;
  return o;
}

@fragment
fn fs(i: VOut) -> @location(0) vec4f {
  // the derivatives come first, where every invocation takes them
  var n = cross(dpdx(i.rel), dpdy(i.rel));
  let len = length(n);
  if (len > 0.0) { n = n / len; } else { n = vec3f(0.0, 1.0, 0.0); }
  let raw = n;
  if (dot(n, i.rel) > 0.0) { n = -n; } // the camera-relative position is the view vector: turn the normal to face the viewer
  switch bucket.y {
    case 3u: { return vec4f(n * 0.5 + vec3f(0.5), 1.0); }
    case 9u: { return vec4f(raw * 0.5 + vec3f(0.5), 1.0); }
    case 6u: {
      let unit = u32(floor(length(i.rel)));
      return vec4f(vec3f(1.0, 0.35, 0.25) * select(0.55, 1.0, (unit & 1u) == 0u), 1.0);
    }
    case 4u: {
      var c = vec3f(0.6);
      if (bucket.z == 0u) { c = vec3f(0.2, 0.55, 1.0); } else if (bucket.z == 1u) { c = vec3f(1.0, 0.6, 0.1); }
      return vec4f(c, 1.0);
    }
    case 5u: { return vec4f(depthBand(length(i.rel)), 1.0); }
    default: { return vec4f(hashColour(i.id), 1.0); }
  }
}

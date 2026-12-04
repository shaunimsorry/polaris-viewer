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

// The occlusion test and the two cull phases (draw-design section 1.3, two-phase occlusion).
// This text follows cull.wgsl in one shader module and replaces its `flag` pass; the `scan` and
// `compact` passes of cull.wgsl run unchanged after either phase, on their own buffers.
//
//   flagFirst   phase 1: the work items that were visible in the last frame, tested against the
//               frustum and the hidden flags only. They are drawn before the pyramid is built.
//   flagSecond  phase 2: every work item, tested against the frustum, the hidden flags and the
//               depth pyramid built from what phase 1 drew. The ones that pass are visible now:
//               history is set for them (and cleared for the others), and the ones that were
//               not in phase 1 are drawn in phase 2.
//
// Nothing is removed from the picture by a stale history: a work item that was wrongly in the
// history is drawn once too often in phase 1, one that was wrongly out of it is found by the
// test in phase 2. The picture is the same as without occlusion; only the work differs, except that
// a phase 2 item loses a depth tie (exactly equal depths) to a phase 1 item for one frame (see
// src/core/occlusion.js).

// The history lives in the second half of `flags` (cull.wgsl): word listCap + w is 1 when work
// item w was visible in the last frame. This keeps the storage buffers of a compute stage at 8.
@group(2) @binding(6) var hiz: texture_2d<f32>; // the depth pyramid, farthest depth

fn historyOf(w: u32) -> u32 { return flags[frame.info.z + w]; }

/** Relative margin on the depth compare: a box that touches an occluder's depth is kept. */
const DEPTH_MARGIN: f32 = 0.00001;

/** True when the box of work item `w` is certainly behind what the pyramid holds over its screen rectangle. */
fn occluded(w: u32) -> bool {
  let wi = work[w];
  let c = clusters[wi.x];
  let nd = nodes[items[wi.y].node];
  let near = frame.eyeHi.w;
  var lo = vec2f(3.0e38);
  var hi = vec2f(-3.0e38);
  var nearest = -1.0; // reversed-Z: the nearest corner has the largest depth
  for (var k = 0u; k < 8u; k++) {
    let corner = select(c.mn, c.mx, vec3<bool>((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u));
    let rel = worldOf(nd, corner) - frame.eyeHi.xyz - frame.eyeLo.xyz;
    let q = frame.vp * vec4f(rel, 1.0);
    // reaches the near plane: no projection to test with. (bit 27: planted break)
    if (q.w < near && (frame.info.w & (1u << 27u)) == 0u) { return false; }
    let n = q.xyz / q.w;
    lo = min(lo, n.xy);
    hi = max(hi, n.xy);
    nearest = max(nearest, n.z);
  }
  // Pixel rectangle (y down), a pixel wider on every side, kept on the screen.
  let size = frame.view.xy;
  let top = vec2f(size.x - 1.0, size.y - 1.0);
  let a = clamp(floor(vec2f(lo.x * 0.5 + 0.5, 0.5 - hi.y * 0.5) * size) - vec2f(1.0), vec2f(0.0), top);
  let b = clamp(floor(vec2f(hi.x * 0.5 + 0.5, 0.5 - lo.y * 0.5) * size) + vec2f(1.0), vec2f(0.0), top);
  let p0 = vec2u(a);
  let p1 = vec2u(b);
  // The level whose texels are at least as big as the rectangle: at most 2 x 2 texels under it.
  // Level k has texels of 2^(k + 1) pixels. (bit 28: planted break, up to 3 x 3 texels under the
  // rectangle, of which the four read are the corners.)
  let levels = textureNumLevels(hiz);
  let span = select(1u, 2u, (frame.info.w & (1u << 28u)) != 0u);
  var k = 0u;
  loop {
    let s = k + 1u;
    if (((p1.x >> s) - (p0.x >> s)) <= span && ((p1.y >> s) - (p0.y >> s)) <= span) { break; }
    if (k + 1u >= levels) { break; }
    k++;
  }
  let s = k + 1u;
  let last = textureDimensions(hiz, k) - vec2u(1u); // the last texel of an odd size covers the rest
  let t0 = min(p0 >> vec2u(s), last);
  let t1 = min(p1 >> vec2u(s), last);
  let z = min(min(textureLoad(hiz, t0, k).r, textureLoad(hiz, vec2u(t1.x, t0.y), k).r),
              min(textureLoad(hiz, vec2u(t0.x, t1.y), k).r, textureLoad(hiz, t1, k).r));
  return nearest < z - z * DEPTH_MARGIN;
}

@compute @workgroup_size(64)
fn flagFirst(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let wgl = workgroupIndex(wg);
  let w = wgl * WG + li;
  flagBegin(li);
  if (w < frame.info.x) {
    var f = 0u;
    if (historyOf(w) != 0u) {
      let p = probe(w, (frame.info.w & (1u << 25u)) == 0u); // bit 25: planted break
      if (p.bucket != 0u) {
        f = p.bucket;
        atomicAdd(&wgCount[f - 1u], 1u);
        atomicAdd(&wgStat[1], 1u);
      }
    }
    flags[w] = f;
  }
  flagEnd(wgl, li);
}

@compute @workgroup_size(64)
fn flagSecond(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let wgl = workgroupIndex(wg);
  let w = wgl * WG + li;
  flagBegin(li);
  if (w < frame.info.x) {
    var f = 0u;
    var visible = 0u;
    let p = probe(w, true);
    if (p.inFrustum) { atomicAdd(&wgStat[0], 1u); }
    if (p.bucket != 0u && !occluded(w)) {
      visible = 1u;
      atomicAdd(&wgStat[3], 1u);
      if (historyOf(w) == 0u) {
        f = p.bucket;
        atomicAdd(&wgCount[f - 1u], 1u);
        atomicAdd(&wgStat[2], 1u);
      }
    }
    if ((frame.info.w & (1u << 24u)) == 0u) { flags[frame.info.z + w] = visible; } // bit 24: planted break
    flags[w] = f;
  }
  flagEnd(wgl, li);
}

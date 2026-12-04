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

// GPU cull (draw-design section 8): every work item (cluster of an item) is tested against
// the frustum and the hidden flags, then the survivors are written to one list per raster
// bucket in a STABLE order (ascending work index), so the draw order is the same in every
// frame. Three passes:
//   flag     per work item: visible bucket (0 = culled), and a count per workgroup and bucket
//   scan     one workgroup: exclusive scan of the per-workgroup counts, indirect draw arguments
//   compact  per work item: write its index to lists[bucket][base[workgroup] + rank in workgroup]
// Buckets: 0 = cull back faces (ccw front), 1 = mirrored node (cw front), 2 = double sided (no culling).
// With occlusion (occlusion.wgsl, appended to this file) `flag` is replaced by `flagFirst` and
// `flagSecond`; `scan` and `compact` are the same for every phase.
// A shader module is the `types` section of scene.wgsl followed by this file.

@group(0) @binding(0) var<storage, read> work: array<vec2u>;
@group(0) @binding(1) var<storage, read> clusters: array<Cluster>;
@group(0) @binding(2) var<storage, read> items: array<Item>;
@group(0) @binding(3) var<storage, read> nodes: array<Node>;
@group(0) @binding(4) var<storage, read> materials: array<Material>;
@group(1) @binding(0) var<uniform> frame: Frame;
@group(2) @binding(0) var<storage, read_write> flags: array<u32>;
@group(2) @binding(1) var<storage, read_write> counts: array<u32>;   // 4 per workgroup: bucket 0, 1, 2, unused
@group(2) @binding(2) var<storage, read_write> bases: array<u32>;    // 4 per workgroup, exclusive scan of counts
@group(2) @binding(3) var<storage, read_write> lists: array<u32>;    // 3 lists of frame.info.z entries
@group(2) @binding(4) var<storage, read_write> args: array<u32>;     // 3 x drawIndirect (vertexCount, instanceCount, 0, 0)
@group(2) @binding(5) var<storage, read_write> stats: array<atomic<u32>>; // 0: in frustum, 1: drawn (phase 1), 2: drawn in phase 2, 3: visible after occlusion

const WG: u32 = 64u;

// frame.info.w packs the planted-break bits and the dispatch width:
//   bit 0   reversed compaction order within a workgroup
//   bit 1   the workgroup guard of `flag` is off
//   bit 2   the scan treats every chunk as one workgroup
//   bits 3 to 18   the dispatch width (workgroups per row of the 2D dispatch)
//   bit 24  occlusion: the history is not updated (occlusion.wgsl)
//   bit 25  occlusion: phase 1 ignores the hidden flags (occlusion.wgsl)
//   bit 26  every work item goes to bucket 0
//   bit 27  occlusion: a box that reaches the near plane is projected anyway (occlusion.wgsl)
//   bit 28  occlusion: the level of the test may leave a texel of the rectangle unread (occlusion.wgsl)
//   bit 29  the hidden flags are not looked at (the ground probe's cull only; here and in clusterVertex, scene.wgsl)
//   bit 30  the probe's id target is not written (probe.wgsl)
fn dispatchWidth() -> u32 { return (frame.info.w >> 3u) & 0xffffu; }
fn workgroupIndex(wg: vec3u) -> u32 { return wg.x + wg.y * dispatchWidth(); }

/** True when the box (local space) of the node is not entirely outside one frustum plane. */
fn boxInFrustum(mn: vec3f, mx: vec3f, nd: Node) -> bool {
  var outside = 31u; // bit i stays set while every corner so far is outside plane i
  for (var k = 0u; k < 8u; k++) {
    let corner = select(mn, mx, vec3<bool>((k & 1u) != 0u, (k & 2u) != 0u, (k & 4u) != 0u));
    let rel = worldOf(nd, corner) - frame.eyeHi.xyz - frame.eyeLo.xyz;
    for (var i = 0u; i < 5u; i++) {
      let pl = frame.planes[i];
      if (dot(pl.xyz, rel) + pl.w >= 0.0) { outside = outside & ~(1u << i); }
    }
  }
  return outside == 0u;
}

struct Probe {
  inFrustum: bool,
  bucket: u32,   // 0: not drawn (outside the frustum, or hidden); otherwise 1 + the raster bucket
}

/** Frustum test and, when `checkHidden`, the hidden flags; the raster bucket of a work item that passes. */
fn probe(w: u32, checkHidden: bool) -> Probe {
  var p: Probe;
  p.inFrustum = false;
  p.bucket = 0u;
  let wi = work[w];
  let c = clusters[wi.x];
  let item = items[wi.y];
  let nd = nodes[item.node];
  if (c.tri > 0u && boxInFrustum(c.mn, c.mx, nd)) {
    p.inFrustum = true;
    if (!checkHidden || ((nd.flags & NODE_VISIBLE) != 0u && (item.flags & ITEM_VISIBLE) != 0u)) {
      var b = 0u;
      if ((materials[item.material].flags & MAT_DOUBLE_SIDED) != 0u) { b = 2u; }
      else if ((nd.flags & NODE_MIRRORED) != 0u) { b = 1u; }
      if ((frame.info.w & (1u << 26u)) != 0u) { b = 0u; } // planted break: no raster buckets
      p.bucket = b + 1u;
    }
  }
  return p;
}

var<workgroup> wgCount: array<atomic<u32>, 4>;
var<workgroup> wgStat: array<atomic<u32>, 4>;

/** First thing in a flag pass: clear the workgroup's counters. */
fn flagBegin(li: u32) {
  if (li < 4u) { atomicStore(&wgCount[li], 0u); atomicStore(&wgStat[li], 0u); }
  workgroupBarrier();
}

/** Last thing in a flag pass: the workgroup's counts to `counts`, its statistics to `stats`. */
fn flagEnd(wgl: u32, li: u32) {
  workgroupBarrier();
  // The 2D dispatch can start workgroups past the last real one: they own no counts.
  if (li == 0u && (wgl < frame.info.y || (frame.info.w & 2u) != 0u)) {
    for (var b = 0u; b < 3u; b++) { counts[wgl * 4u + b] = atomicLoad(&wgCount[b]); }
    for (var i = 0u; i < 4u; i++) { atomicAdd(&stats[i], atomicLoad(&wgStat[i])); }
  }
}

@compute @workgroup_size(64)
fn flag(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let wgl = workgroupIndex(wg);
  let w = wgl * WG + li;
  flagBegin(li);
  if (w < frame.info.x) {
    let p = probe(w, (frame.info.w & (1u << 29u)) == 0u); // bit 29: planted break
    var f = 0u;
    if (p.inFrustum) { atomicAdd(&wgStat[0], 1u); }
    if (p.bucket != 0u) {
      f = p.bucket;
      atomicAdd(&wgCount[f - 1u], 1u);
      atomicAdd(&wgStat[1], 1u);
    }
    flags[w] = f;
  }
  flagEnd(wgl, li);
}

var<workgroup> chunkSum: array<vec4u, 256>;

@compute @workgroup_size(256)
fn scan(@builtin(local_invocation_index) t: u32) {
  let nwg = frame.info.y;
  var chunk = (nwg + 255u) / 256u;
  if ((frame.info.w & 4u) != 0u) { chunk = 1u; } // planted break: ignores that one thread covers several workgroups
  let lo = t * chunk;
  let hi = min(lo + chunk, nwg);
  var s = vec3u(0u);
  for (var i = lo; i < hi; i++) { s += vec3u(counts[i * 4u], counts[i * 4u + 1u], counts[i * 4u + 2u]); }
  chunkSum[t] = vec4u(s, 0u);
  workgroupBarrier();
  if (t == 0u) {
    var run = vec3u(0u);
    for (var j = 0u; j < 256u; j++) {
      let v = chunkSum[j].xyz;
      chunkSum[j] = vec4u(run, 0u);
      run += v;
    }
    for (var b = 0u; b < 3u; b++) {
      args[b * 4u] = 3u * CLUSTER_TRIS;
      args[b * 4u + 1u] = run[b];
      args[b * 4u + 2u] = 0u;
      args[b * 4u + 3u] = 0u;
    }
  }
  workgroupBarrier();
  var run = chunkSum[t].xyz;
  for (var i = lo; i < hi; i++) {
    bases[i * 4u] = run.x;
    bases[i * 4u + 1u] = run.y;
    bases[i * 4u + 2u] = run.z;
    run += vec3u(counts[i * 4u], counts[i * 4u + 1u], counts[i * 4u + 2u]);
  }
}

var<workgroup> wgFlag: array<u32, 64>;

@compute @workgroup_size(64)
fn compact(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let wgl = workgroupIndex(wg);
  let w = wgl * WG + li;
  var f = 0u;
  if (w < frame.info.x) { f = flags[w]; }
  wgFlag[li] = f;
  workgroupBarrier();
  if (f == 0u) { return; }
  var before = 0u;
  var total = 0u;
  for (var j = 0u; j < WG; j++) {
    if (wgFlag[j] == f) {
      total++;
      if (j < li) { before++; }
    }
  }
  var rank = before;
  if ((frame.info.w & 1u) == 1u) { rank = total - 1u - before; } // planted break: reversed within the workgroup
  let b = f - 1u;
  lists[b * frame.info.z + bases[wgl * 4u + b] + rank] = w;
}

// ---- The index pass (vertex reuse, team/notes/vertex-reuse-design.md section 2.2) ----
// After each phase's `compact`, `indexArgs` (one thread) turns the phase's cull arguments into indexed draw arguments and an indirect
// dispatch size, and `expand` (indirect dispatch, 96 threads per listed work item, 4 slots each) lays the indices of the listed work items
// end to end in the stream: index = work item * 384 + canonical slot. The buckets are packed one after the other, phase 2 after all of
// phase 1 (the two phases list different work items, so the stream never needs more than one entry per work item, and the ranges of phase 1
// stay valid while phase 2 is written). The pass has a bind group layout of its own (group 0; `indexArgs` four storage buffers, `expand` five):
// the scene's cull layout is not used, so its eight storage buffers are not exceeded. The binding numbers 10 and up are not the cull's.
// The vertex stage of an indexed draw needs no list: the work item is in the index (`DRAW_SLOTS` in scene.wgsl).
@group(0) @binding(10) var<storage, read> ixArgsNow: array<u32>;     // the phase's drawIndirect arguments, 4 words per bucket (the `args` of the cull)
@group(0) @binding(11) var<storage, read> ixArgsFirst: array<u32>;   // phase 1's, where phase 2 starts (the same buffer as ixArgsNow in phase 1)
@group(0) @binding(12) var<storage, read_write> ixArgsOut: array<u32>; // drawIndexedIndirect arguments, 5 words per (phase, bucket)
@group(0) @binding(13) var<storage, read_write> ixDispatch: array<u32>; // the indirect dispatch of `expand`
@group(0) @binding(14) var<uniform> ixInfo: vec4u;                    // x: phase (0 or 1), y: list capacity, z: dispatch width (bits 0..15), planted-break bits (16..)
@group(0) @binding(15) var<storage, read> ixWork: array<vec2u>;
@group(0) @binding(16) var<storage, read> ixCanon: array<vec2u>;      // the canonical table: 96 per cluster, slots 4j..4j+3
@group(0) @binding(17) var<storage, read> ixLists: array<u32>;
@group(0) @binding(18) var<storage, read> ixArgsIn: array<u32>;       // ixArgsOut, read by `expand`
@group(0) @binding(19) var<storage, read_write> ixStream: array<vec4u>;

const IX_SLOTS: u32 = 3u * CLUSTER_TRIS;
const IX_PER_ENTRY: u32 = IX_SLOTS / 4u;

// Planted-break bits of ixInfo.z (from bit 16): 0 the buckets are not packed (each starts at bucket * list capacity),
// 1 phase 2 starts at the beginning of the stream, 2 `expand` reads its 2D dispatch as 1D.
@compute @workgroup_size(1)
fn indexArgs() {
  let phase = ixInfo.x;
  let bits = ixInfo.z >> 16u;
  let width = max(ixInfo.z & 0xffffu, 1u);
  var run = 0u;
  if (phase == 1u && (bits & 2u) == 0u) { run = ixArgsFirst[1] + ixArgsFirst[5] + ixArgsFirst[9]; }
  var total = 0u;
  for (var b = 0u; b < 3u; b++) {
    let n = ixArgsNow[b * 4u + 1u];
    let o = (phase * 3u + b) * 5u;
    ixArgsOut[o] = n * IX_SLOTS;
    ixArgsOut[o + 1u] = 1u;
    ixArgsOut[o + 2u] = select(run, b * ixInfo.y, (bits & 1u) != 0u) * IX_SLOTS;
    ixArgsOut[o + 3u] = 0u;
    ixArgsOut[o + 4u] = 0u;
    run += n;
    total += n;
  }
  let groups = (total * IX_PER_ENTRY + 63u) / 64u;
  ixDispatch[0] = min(groups, width);
  ixDispatch[1] = max(1u, (groups + width - 1u) / width);
  ixDispatch[2] = 1u;
}

@compute @workgroup_size(64)
fn expand(@builtin(global_invocation_id) gid: vec3u) {
  let phase = ixInfo.x;
  let bits = ixInfo.z >> 16u;
  let width = max(ixInfo.z & 0xffffu, 1u);
  var t = gid.x + gid.y * width * 64u;
  if ((bits & 4u) != 0u) { t = gid.x; }
  let o = phase * 15u;
  let n0 = ixArgsIn[o] / IX_SLOTS;
  let n1 = ixArgsIn[o + 5u] / IX_SLOTS;
  let n2 = ixArgsIn[o + 10u] / IX_SLOTS;
  let k = t / IX_PER_ENTRY;       // the entry: the k-th listed work item of the phase, over its three buckets
  if (k >= n0 + n1 + n2) { return; }
  let j = t % IX_PER_ENTRY;       // which four slots of its 384
  var b = 0u;
  var i = k;                      // the entry's place in its bucket's list
  if (k >= n0 + n1) { b = 2u; i = k - n0 - n1; } else if (k >= n0) { b = 1u; i = k - n0; }
  let w = ixLists[b * ixInfo.y + i];
  let cw = ixCanon[ixWork[w].x * IX_PER_ENTRY + j];
  let base = w * IX_SLOTS;
  let at = ixArgsIn[o + b * 5u + 2u] / IX_SLOTS + i;
  ixStream[at * IX_PER_ENTRY + j] = vec4u(base + (cw.x & 0xffffu), base + (cw.x >> 16u), base + (cw.y & 0xffffu), base + (cw.y >> 16u));
}

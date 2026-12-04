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

// Clusters (draw-design sections 1.3 and 8): every primitive's triangles are cut into runs of
// 128 consecutive triangles of its index range, in file order, with no index rewriting. A
// cluster record holds the first index number, the triangle count, the primitive, and a local
// box that one GPU pass computes after upload. A work item is (cluster, item): an item draws
// all clusters of its primitive. The same submit also builds the canonical slot table of the clusters
// (vertex reuse: src/core/wgsl/bounds.wgsl, `canonical`), which the Culler's index pass reads.
//
//   clusterCount(triangles)   how many clusters a primitive of that size has
//   ClusterBounds             the bounds pass: pipelines plus run(scene, firstCluster, count, canonBuffer)

import { composeShader } from './shadertext.js';
import { isBroken } from './testhooks.js';

export const CLUSTER_TRIANGLES = 128;
/** Vertex slots of a cluster's draw, and the bytes of its row of the canonical table (two u16 to a word). */
export const CLUSTER_SLOTS = 3 * CLUSTER_TRIANGLES;
export const CANON_ROW_BYTES = CLUSTER_SLOTS * 2;
const MAX_DISPATCH = 65535;

/** Clusters of a primitive with `triangles` triangles (the last one may be partly filled). */
export function clusterCount(triangles) {
  if (isBroken('clusters-range-floor')) return Math.floor(triangles / CLUSTER_TRIANGLES);
  return Math.ceil(triangles / CLUSTER_TRIANGLES);
}

export class ClusterBounds {
  /**
   * @param {GPUDevice} device @param {{ scene: string, bounds: string }} shaders WGSL texts
   * @param {{ canon?: boolean }} [options] canon: the table kernel is compiled too (vertex reuse is on); off, a scene costs no pipeline for it
   */
  constructor(device, shaders, { canon = false } = {}) {
    this.device = device;
    this.shaders = shaders;
    this.canon = canon || isBroken('reuse-pipelines-always'); // planted break: the table kernel is compiled for every scene
    this.pipeline = null;
    this.canonPipeline = null;
    this.layouts = null;
    this.pages = 0;
    this.dispatchWidth = MAX_DISPATCH; // workgroups per row of the table kernel's 2D dispatch (tests make it small)
  }

  /** Create the pipeline for a pool of `pages` pages. Call before the first run (it compiles the shader). */
  async init(pages) {
    const dev = this.device;
    const ro = (binding) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } });
    const entries0 = [];
    for (let i = 0; i < pages; i++) entries0.push(ro(i));
    entries0.push(ro(5));
    const l0 = dev.createBindGroupLayout({ label: 'bounds 0', entries: entries0 });
    const l1 = dev.createBindGroupLayout({
      label: 'bounds 1',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
      ],
    });
    // the table kernel's group 1: the clusters (read for first index, triangles and primitive), the range, and the table it writes
    const l1c = dev.createBindGroupLayout({
      label: 'canonical 1',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const code = composeShader(this.shaders.scene, ['types', 'pool', 'pull'], { pages, extra: this.shaders.bounds });
    const module = dev.createShaderModule({ label: 'cluster bounds', code });
    [this.pipeline, this.canonPipeline] = await Promise.all([
      dev.createComputePipelineAsync({
        label: 'cluster bounds',
        layout: dev.createPipelineLayout({ bindGroupLayouts: [l0, l1] }),
        compute: { module, entryPoint: 'bounds' },
      }),
      this.canon ? dev.createComputePipelineAsync({
        label: 'cluster canonical slots',
        layout: dev.createPipelineLayout({ bindGroupLayouts: [l0, l1c] }),
        compute: { module, entryPoint: 'canonical' },
      }) : null,
    ]);
    this.layouts = [l0, l1, l1c];
    this.pages = pages;
  }

  /**
   * Compute the boxes of clusters [first, first + count) and wait for the GPU. With `canon` (the canonical table: 768 bytes per cluster
   * slot, room for at least `first + count` slots) the rows of those clusters are built in the same submit.
   */
  async run(scene, first, count, canon = null) {
    if (this.pipeline === null) throw new Error('ClusterBounds.run before init');
    const dev = this.device;
    const range = dev.createBuffer({ label: 'bounds range', size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    // the table kernel's dispatch width, and its planted breaks (bounds.wgsl): the 2D dispatch read as 1D, the last slot kept instead of the first,
    // the dead slots on a real slot
    let canonBits = Math.max(1, Math.min(this.dispatchWidth, MAX_DISPATCH));
    if (isBroken('reuse-canon-dispatch-1d')) canonBits |= 0x10000;
    if (isBroken('reuse-canon-wrong')) canonBits |= 0x20000;
    if (isBroken('reuse-dead-slot-drawn')) canonBits |= 0x40000;
    dev.queue.writeBuffer(range, 0, new Uint32Array([first, count, isBroken('clusters-bounds-short') ? 1 : 0, canonBits]));
    const entries0 = scene.poolBuffers(this.pages).map((buffer, i) => ({ binding: i, resource: { buffer } }));
    entries0.push({ binding: 5, resource: { buffer: scene.tables.prims.buffer } });
    const g0 = dev.createBindGroup({ layout: this.layouts[0], entries: entries0 });
    const g1 = dev.createBindGroup({
      layout: this.layouts[1],
      entries: [{ binding: 0, resource: { buffer: scene.tables.clusters.buffer } }, { binding: 1, resource: { buffer: range } }],
    });
    const enc = dev.createCommandEncoder({ label: 'cluster bounds' });
    const pass = enc.beginComputePass({ label: 'cluster bounds' });
    pass.setPipeline(this.pipeline);
    pass.setBindGroup(0, g0);
    pass.setBindGroup(1, g1);
    const groups = Math.ceil(count / 64);
    pass.dispatchWorkgroups(Math.min(groups, 65535), Math.ceil(groups / 65535));
    if (canon && !this.canonPipeline && !isBroken('clusters-table-without-kernel-skipped')) throw new Error('ClusterBounds.run: a canonical table was given but the canonical kernel was not compiled (init it with the table option)'); // planted break: the table is skipped and stays all zeros
    if (canon && this.canonPipeline) { // one workgroup per cluster
      const g1c = dev.createBindGroup({
        layout: this.layouts[2],
        entries: [{ binding: 0, resource: { buffer: scene.tables.clusters.buffer } }, { binding: 1, resource: { buffer: range } }, { binding: 2, resource: { buffer: canon } }],
      });
      pass.setPipeline(this.canonPipeline);
      pass.setBindGroup(1, g1c);
      const width = Math.max(1, Math.min(this.dispatchWidth, MAX_DISPATCH));
      pass.dispatchWorkgroups(Math.min(count, width), Math.ceil(count / width));
    }
    pass.end();
    dev.queue.submit([enc.finish()]);
    await dev.queue.onSubmittedWorkDone();
    range.destroy();
  }

  dispose() {}
}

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

// Slot tables: one typed array on the CPU (the mirror), a twin GPU storage buffer, dirty
// ranges that are written once per frame, and a range allocator over the slots (so a single
// slot or a run of slots can be freed and reused). Capacity grows by doubling: a new buffer,
// a GPU copy of the old contents, and `version` goes up so bind groups are rebuilt.
//
// The tables of the scene (architecture note section 3, draw-design section 9):
//   nodes 64 B, prims 32 B, items 16 B, materials 64 B, clusters 48 B, work 8 B.
// The cluster table is partly written by the GPU (bounds), so a flush writes only the
// ranges that were marked dirty and never a span that covers other slots.

import { RangeAllocator } from './pool.js';
import { isBroken } from './testhooks.js';
import { checkStorageBuffer, storageBufferLimit } from './limits.js';

export class SlotTable {
  /**
   * @param {GPUDevice} device
   * @param {{ name: string, stride: number, capacity?: number }} opts stride in bytes, a multiple of 4
   */
  constructor(device, { name, stride, capacity = 64 }) {
    this.device = device;
    this.name = name;
    this.stride = stride;
    this.capacity = 0;
    this.cpu = new ArrayBuffer(0);
    this.u32 = new Uint32Array(0);
    this.f32 = new Float32Array(0);
    this.alloc_ = new RangeAllocator(0);
    this.dirty = []; // [{ lo, hi }] slots, merged when they touch
    this.version = 0;
    this.buffer = null;
    this.retired = []; // buffers replaced by growth, destroyed once the copy is done
    this._resize(Math.max(capacity, 1));
  }

  get wordsPerSlot() { return this.stride / 4; }
  get used() { return this.alloc_.usedUnits; }

  _resize(capacity) {
    checkStorageBuffer(this.device, capacity * this.stride, `the ${this.name} table (${capacity} slots)`); // before anything is made
    const old = this.buffer;
    const oldCap = this.capacity;
    const cpu = new ArrayBuffer(capacity * this.stride);
    new Uint8Array(cpu).set(new Uint8Array(this.cpu));
    this.cpu = cpu;
    this.u32 = new Uint32Array(cpu);
    this.f32 = new Float32Array(cpu);
    this.alloc_.grow(capacity);
    this.capacity = capacity;
    this.buffer = this.device.createBuffer({
      label: `table ${this.name}`,
      size: capacity * this.stride,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    if (old) {
      // Contents written by the GPU (cluster bounds) live only in the old buffer: copy them.
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(old, 0, this.buffer, 0, oldCap * this.stride);
      this.device.queue.submit([enc.finish()]);
      this.retired.push(old);
      this.device.queue.onSubmittedWorkDone().then(() => {
        for (const b of this.retired.splice(0)) b.destroy();
      }, () => {});
    }
    this.version++;
  }

  /** Reserve `n` consecutive slots; the table grows (doubling) when it is full. @returns {number} the first slot */
  alloc(n = 1) {
    let at = this.alloc_.alloc(n);
    if (at < 0) {
      let cap = this.capacity * 2;
      while (cap < this.capacity + n) cap *= 2;
      const most = Math.floor(storageBufferLimit(this.device) / this.stride); // doubling may overshoot a limit that still allows enough
      if (cap > most && most >= this.capacity + n) cap = most;
      this._resize(cap);
      at = this.alloc_.alloc(n);
      if (at < 0) throw new Error(`table ${this.name}: cannot place ${n} slots after growing`);
    }
    new Uint32Array(this.cpu, at * this.stride, n * this.wordsPerSlot).fill(0);
    this.mark(at, n);
    return at;
  }

  free(slot, n = 1) {
    this.alloc_.free(slot, n);
    new Uint32Array(this.cpu, slot * this.stride, n * this.wordsPerSlot).fill(0);
    this.mark(slot, n);
  }

  /** Remember that slots [slot, slot + n) changed on the CPU and must be written to the GPU. */
  mark(slot, n = 1) {
    let lo = slot;
    let hi = slot + n - (isBroken('tables-dirty-range-short') ? 1 : 0);
    if (hi <= lo) return;
    const d = this.dirty;
    for (let i = d.length - 1; i >= 0; i--) {
      if (d[i].lo <= hi && lo <= d[i].hi) { // touching or overlapping: merge
        lo = Math.min(lo, d[i].lo);
        hi = Math.max(hi, d[i].hi);
        d.splice(i, 1);
      }
    }
    d.push({ lo, hi });
  }

  /** Write the dirty ranges to the GPU buffer. @returns {number} bytes written */
  flush() {
    let bytes = 0;
    for (const { lo, hi } of this.dirty) {
      const n = (hi - lo) * this.stride;
      this.device.queue.writeBuffer(this.buffer, lo * this.stride, this.cpu, lo * this.stride, n);
      bytes += n;
    }
    this.dirty.length = 0;
    return bytes;
  }

  dispose() {
    if (this.buffer) this.buffer.destroy();
    for (const b of this.retired) b.destroy();
    this.buffer = null;
    this.retired = [];
  }
}

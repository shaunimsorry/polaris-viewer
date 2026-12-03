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

// The range allocator, the geometry pool's deferred free, and the slot tables.

import { RangeAllocator, GeometryPool } from '../src/core/pool.js';
import { SlotTable } from '../src/core/tables.js';
import { readBuffer } from './lib/engine.js';

/** A small deterministic generator (no Math.random: a failing run must repeat). */
function prng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

export const tests = [
  {
    name: 'allocator: a random run of allocations and frees keeps the free list valid, and freeing all leaves one range',
    break: 'pool-no-coalesce',
    rule: async (ctx) => {
      const rnd = prng(7);
      const cap = 4096;
      const a = new RangeAllocator(cap);
      const used = new Uint8Array(cap);
      const live = [];
      for (let step = 0; step < 2000; step++) {
        if (live.length === 0 || rnd() < 0.55) {
          const n = 1 + Math.floor(rnd() * 40);
          const at = a.alloc(n);
          if (at >= 0) {
            for (let i = at; i < at + n; i++) { ctx.eq(used[i], 0, `unit ${i} handed out twice`); used[i] = 1; }
            live.push([at, n]);
          }
        } else {
          const [at, n] = live.splice(Math.floor(rnd() * live.length), 1)[0];
          a.free(at, n);
          for (let i = at; i < at + n; i++) used[i] = 0;
        }
        a.check();
      }
      ctx.eq(a.usedUnits, used.reduce((s, v) => s + v, 0), 'used units');
      for (const [at, n] of live) a.free(at, n);
      a.check();
      ctx.eq(a.ranges.length, 1, 'free ranges after freeing everything');
      ctx.eq(a.alloc(cap), 0, 'the whole capacity is allocatable again');
      // alignment, and a double free is refused
      const b = new RangeAllocator(100);
      b.alloc(3);
      const at = b.alloc(8, 16);
      ctx.eq(at % 16, 0, 'aligned allocation');
      b.free(at, 8);
      await ctx.throws(() => b.free(at, 8), 'a double free must throw');
    },
  },
  {
    name: 'pool: a freed range is not reused until the work that may read it is done',
    break: 'pool-free-immediately',
    rule: async (ctx) => {
      const { device } = await ctx.gpu();
      const pool = new GeometryPool(device, { pageBytes: 1 << 20, maxPages: 1 });
      try {
        const a = pool.alloc(4096);
        const b = pool.alloc(4096);
        ctx.assert(b.offset !== a.offset, 'two live ranges overlap');
        pool.free(a);
        const done = pool.retire(); // a frame was submitted that may read `a`
        const c = pool.alloc(4096);
        ctx.assert(c.offset !== a.offset, 'the freed range was reused before its frame was done');
        done();
        pool.free(c);
        pool.release(pool.epoch);
        const d = pool.alloc(4096);
        ctx.eq(d.offset, a.offset, 'the range is reused once the frame is done');
      } finally { pool.dispose(); }
    },
  },
  {
    name: 'tables: written slots reach the GPU, freed slots are reused, growing keeps the contents',
    break: 'tables-dirty-range-short',
    rule: async (ctx) => {
      const { device } = await ctx.gpu();
      const t = new SlotTable(device, { name: 'test', stride: 16, capacity: 8 });
      try {
        const first = t.alloc(5);
        for (let s = 0; s < 5; s++) t.u32.set([s + 1, s + 11, s + 21, s + 31], (first + s) * 4);
        t.mark(first, 5);
        t.flush();
        let gpu = new Uint32Array(await readBuffer(device, t.buffer, 8 * 16));
        for (let s = 0; s < 5; s++) ctx.eq(gpu[s * 4 + 3], s + 31, `slot ${s} word 3 on the GPU`);
        t.free(first + 3);
        t.flush();
        ctx.eq(t.alloc(1), first + 3, 'a freed slot is reused first');
        // growing: more than the capacity; contents written before survive (copied on the GPU)
        const version = t.version;
        const many = t.alloc(40);
        ctx.assert(t.version > version && t.capacity >= 48, 'the table did not grow');
        for (let s = 0; s < 40; s++) t.u32[(many + s) * 4] = 1000 + s;
        t.mark(many, 40);
        t.flush();
        gpu = new Uint32Array(await readBuffer(device, t.buffer, t.capacity * 16));
        for (let s = 0; s < 3; s++) ctx.eq(gpu[s * 4 + 3], s + 31, `slot ${s} after growing`);
        for (let s = 0; s < 40; s++) ctx.eq(gpu[(many + s) * 4], 1000 + s, `grown slot ${s}`);
        ctx.eq(t.used, 5 + 40, 'used slots');
      } finally { t.dispose(); }
    },
  },
];

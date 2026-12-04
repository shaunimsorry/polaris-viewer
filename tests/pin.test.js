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

// Today's Flat picture, pinned. The other picture tests share their shading code with their own
// reference or allow a small difference, so none of them would notice a drift of one level. This
// one draws the committed scenes (tests/golden/scenes/) from the committed cameras and compares
// every byte with the pictures stored for this GPU (tests/golden/<adapter key>/), and compares
// SHA-256 hashes of the shader text that decides Flat's pixels. The rule for a failure is in
// tests/golden/README.md. A GPU with no stored set fails; it never skips, because a skip counts as
// a pass.

import {
  PICTURES, adapterInfo, adapterKey, compareBytes, drawPictures, loadManifest, loadPictures, loadSceneBytes, sha256, textHashes,
} from './golden/record.js';
import { loadShaders } from '../src/platform/shaders.js';

// The files are frozen and fetched once; every run still draws and compares afresh.
const files = new Map();
const once = (key, make) => {
  if (!files.has(key)) files.set(key, make());
  return files.get(key);
};

const SHOWN = 4;

/** The pictures of `drawn` that differ from the stored ones: `[{ id, ... }]`. */
function differing(drawn, stored) {
  const bad = [];
  for (const { id } of PICTURES) {
    const d = compareBytes(drawn.get(id), stored.get(id));
    if (d.pixels !== 0) bad.push({ id, ...d });
  }
  return bad;
}

/** The text of what is wrong with the pictures `bad`. */
function describe(bad, key) {
  const lines = bad.slice(0, SHOWN).map((b) => (b.pixels < 0
    ? `${b.id}: ${b.got} bytes drawn, ${b.want} stored`
    : `${b.id}: ${b.pixels} pixels differ (largest difference ${b.max}); first at x ${b.first.x}, y ${b.first.y}: drawn ${b.first.got}, stored ${b.first.want}`));
  return `${bad.length} of ${PICTURES.length} pictures differ from the stored set "${key}":\n${lines.join('\n')}${bad.length > SHOWN ? '\n...' : ''}`;
}

export const tests = [
  {
    name: 'pin: Flat draws the stored pictures of today, every byte, on this GPU (occlusion on and off)',
    break: 'pin-clear-one-level',
    rule: async (ctx) => {
      const { adapter, device } = await ctx.gpu();
      const info = await adapterInfo(adapter);
      const key = adapterKey(info);
      const manifest = await once('manifest', loadManifest);
      const set = manifest.sets && manifest.sets[key];
      ctx.assert(set, `no golden for this GPU (key "${key}": vendor "${info.vendor}", architecture "${info.architecture}"). `
        + `Pictures are stored for: ${Object.keys(manifest.sets || {}).join(', ') || 'none'}. `
        + 'Record a set on this machine with "python -I tools/golden.py record --note TEXT" from a worktree of the tag flat-pin, then follow tests/golden/README.md.');
      ctx.eq(Object.keys(set.pictures).sort().join(' '), PICTURES.map((p) => p.id).sort().join(' '), `the stored set "${key}" does not list the pictures this test draws`);

      const sceneBytes = await once('scenes', loadSceneBytes);
      for (const [name, bytes] of Object.entries(sceneBytes)) {
        ctx.eq(await sha256(bytes), manifest.scenes[name], `scene file ${name}.glb is not the one the pictures were recorded from`);
      }
      const stored = await once(`pictures ${key}`, () => loadPictures(key));
      const drawn = await drawPictures(device, sceneBytes);

      const bad = differing(drawn, stored);
      if (bad.length > 0) ctx.assert(false, describe(bad, key));
    },
  },
  {
    name: 'pin: with vertex reuse on (the table built, Flat drawing indexed) Flat draws the same stored pictures, every byte, on this GPU',
    break: 'indexed-slot-decode-wrong',
    rule: async (ctx) => {
      const { adapter, device } = await ctx.gpu();
      const key = adapterKey(await adapterInfo(adapter));
      const manifest = await once('manifest', loadManifest);
      ctx.assert(manifest.sets && manifest.sets[key], `no golden for this GPU (key "${key}")`);
      const stored = await once(`pictures ${key}`, () => loadPictures(key));
      const sceneBytes = await once('scenes', loadSceneBytes);
      let indexedDraws = 0;
      const proto = GPURenderPassEncoder.prototype;
      const real = proto.drawIndexedIndirect;
      proto.drawIndexedIndirect = function (...args) { indexedDraws++; return real.apply(this, args); };
      let drawn;
      try { drawn = await drawPictures(device, sceneBytes, { reuse: true }); } finally { proto.drawIndexedIndirect = real; }
      ctx.assert(indexedDraws > 0, 'Flat drew indexed (no indexed draw was made, so this would only repeat the first test)');
      const bad = differing(drawn, stored);
      if (bad.length > 0) ctx.assert(false, `with reuse on: ${describe(bad, key)}`);
    },
  },
  {
    name: 'pin: the shader text that decides Flat\'s pixels is the text that was pinned (shade, output transform, frame struct, flat shader)',
    break: 'pin-shade-text-changed',
    rule: async (ctx) => {
      const manifest = await once('manifest', loadManifest);
      const shaders = await once('shaders', loadShaders);
      const got = await textHashes(shaders);
      const changed = Object.keys(manifest.text).filter((name) => got[name] !== manifest.text[name]);
      ctx.eq(Object.keys(got).sort().join(' '), Object.keys(manifest.text).sort().join(' '), 'the manifest lists other texts than the test hashes');
      ctx.assert(changed.length === 0, `shader text changed since it was pinned: ${changed.join(', ')}. Follow tests/golden/README.md.`);
    },
  },
];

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

// What the pinned pictures are, and how they are drawn. Both tests/pin.test.js (checking) and
// tests/golden/record.html (recording, through tools/golden.py) call `drawPictures`, so a
// recording and a check can never draw differently. Flat mode, the default look, 256 x 144,
// 4x multisampling, a fresh frame for each scene and occlusion setting, each view drawn twice
// (the second frame is the one kept, so the occlusion path starts from the history of the first).
//
// Nothing in here judges: the test compares, the recorder stores.

import { makeFrame, openBytes, readPixels } from '../lib/engine.js';
import { createFlatRenderer } from '../../src/render/flat/index.js';
import { section } from '../../src/core/shadertext.js';
import { loadShaders } from '../../src/platform/shaders.js';
import { SCENE_NAMES, makeScene } from './scenes.js';

export { SCENE_NAMES, makeScene };

export const WIDTH = 256;
export const HEIGHT = 144;
export const MSAA = 4;
export const FRAMES = 2;

const deg = Math.PI / 180;

/** Two fixed cameras for each scene. */
export const VIEWS = {
  'ground-boxes': {
    high: { target: [0, 1, 0], distance: 36, azimuth: 40 * deg, elevation: 35 * deg },
    low: { target: [2, 1.5, 2], distance: 22, azimuth: 200 * deg, elevation: 12 * deg },
  },
  mirrored: {
    front: { target: [0, 0.5, -2], distance: 22, azimuth: 25 * deg, elevation: 32 * deg },
    behind: { target: [2, 0.5, -3], distance: 18, azimuth: 150 * deg, elevation: 18 * deg },
  },
  'double-sided': {
    front: { target: [2, 1.5, 3], distance: 22, azimuth: 20 * deg, elevation: 30 * deg },
    behind: { target: [2, 1.5, 2], distance: 20, azimuth: 200 * deg, elevation: 22 * deg },
  },
  far: {
    high: { target: [14000, 1, -11000], distance: 34, azimuth: 35 * deg, elevation: 38 * deg },
    low: { target: [14003, 1, -10998], distance: 14, azimuth: 120 * deg, elevation: 10 * deg },
  },
  clusters: {
    wall: { target: [0, 3, -6], distance: 38, azimuth: 0, elevation: 8 * deg },
    over: { target: [0, 2, -12], distance: 45, azimuth: 65 * deg, elevation: 34 * deg },
  },
};

/** Every picture: scene, view and occlusion setting. */
export const PICTURES = SCENE_NAMES.flatMap((scene) => Object.keys(VIEWS[scene]).flatMap((view) => [true, false].map((occlusion) => ({
  id: `${scene}.${view}.occlusion-${occlusion ? 'on' : 'off'}`, scene, view, occlusion,
}))));

export const pictureFile = (id) => `${id}.rgba.gz`;

// ------------------------------------------------------------------- drawing

/**
 * Draw every picture on `device`. `sceneBytes`: { name: Uint8Array } (the committed files). `reuse`: with vertex reuse on (the scene builds its
 * table, Flat draws indexed): the pictures must be the same bytes.
 * @returns {Promise<Map<string, Uint8Array>>} picture id -> WIDTH * HEIGHT * 4 bytes of rgba
 */
export async function drawPictures(device, sceneBytes, { reuse = false } = {}) {
  const out = new Map();
  for (const scene of SCENE_NAMES) {
    for (const occlusion of [true, false]) {
      const env = await makeFrame(null, {
        width: WIDTH, height: HEIGHT, msaa: MSAA, occlusion, device,
        ...(reuse ? { sceneOptions: { canonTable: true }, renderers: { flat: () => createFlatRenderer({ reuse: true }) } } : {}),
      });
      try {
        await openBytes(env.frame, sceneBytes[scene]);
        for (const view of Object.keys(VIEWS[scene])) {
          env.frame.camera.setView(VIEWS[scene][view]);
          for (let i = 0; i < FRAMES; i++) env.frame.renderFrame();
          out.set(`${scene}.${view}.occlusion-${occlusion ? 'on' : 'off'}`, await readPixels(device, env.target.texture, WIDTH, HEIGHT));
        }
      } finally { env.done(); }
    }
  }
  return out;
}

// -------------------------------------------------------------------- hashes

export async function sha256(data) {
  const bytes = typeof data === 'string' ? new TextEncoder().encode(data) : data;
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}

const lf = (text) => text.replace(/\r\n/g, '\n');

/** The text from `start` to the brace that closes the first block after it. */
function block(text, start) {
  const at = text.indexOf(start);
  if (at < 0) throw new Error(`the shader text has no "${start}"`);
  let depth = 0;
  for (let i = text.indexOf('{', at); i < text.length; i++) {
    if (text[i] === '{') depth++;
    else if (text[i] === '}' && --depth === 0) return text.slice(at, i + 1);
  }
  throw new Error(`the block after "${start}" is not closed`);
}

/**
 * SHA-256 of the shader text that decides Flat's pixels, with line ends as LF: the `shade` section,
 * the `outputTransform` function and the `Frame` struct (both in `types`), and the Flat shader file.
 * The sections are cut by the viewer's own `section()`, so a change there shows up here.
 * @param {{ scene: string, flat: string }} shaders as loaded by `loadShaders`
 */
export async function textHashes(shaders) {
  const types = lf(section(shaders.scene, 'types'));
  return {
    shade: await sha256(lf(section(shaders.scene, 'shade'))),
    outputTransform: await sha256(block(types, 'fn outputTransform(')),
    frame: await sha256(block(types, 'struct Frame {')),
    flat: await sha256(lf(shaders.flat)),
  };
}

// ------------------------------------------------------------ files and adapter

const here = (rel) => new URL(rel, import.meta.url);

/** A short key for the adapter: vendor and architecture, lower case. No serial numbers, no machine names. */
export function adapterKey(info) {
  const slug = (s) => String(s || '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
  return `${slug(info.vendor) || 'unknown'}-${slug(info.architecture) || 'unknown'}`;
}

/** The adapter's own description of itself. */
export async function adapterInfo(adapter) {
  const info = adapter.info || (await adapter.requestAdapterInfo());
  return { vendor: info.vendor || '', architecture: info.architecture || '', device: info.device || '', description: info.description || '' };
}

export async function gunzip(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

async function getBytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`could not load ${url.pathname}: HTTP ${res.status}`);
  return new Uint8Array(await res.arrayBuffer());
}

export async function loadManifest() {
  const res = await fetch(here('./manifest.json'));
  if (!res.ok) throw new Error(`could not load tests/golden/manifest.json: HTTP ${res.status}`);
  return res.json();
}

/** The committed scene files: { name: Uint8Array }. */
export async function loadSceneBytes() {
  const out = {};
  await Promise.all(SCENE_NAMES.map(async (name) => { out[name] = await getBytes(here(`./scenes/${name}.glb`)); }));
  return out;
}

/** The stored pictures of the adapter set `key`: Map id -> raw rgba bytes. */
export async function loadPictures(key) {
  const out = new Map();
  await Promise.all(PICTURES.map(async ({ id }) => {
    out.set(id, await gunzip(await getBytes(here(`./${key}/${pictureFile(id)}`))));
  }));
  return out;
}

/** How a picture differs from its stored one: pixels that differ (any channel), the largest channel difference, the first pixel. */
export function compareBytes(got, want) {
  if (got.length !== want.length) return { bytes: -1, pixels: -1, max: -1, first: null, got: got.length, want: want.length };
  let bytes = 0;
  let pixels = 0;
  let max = 0;
  let first = null;
  for (let p = 0; p < got.length; p += 4) {
    let differs = false;
    for (let c = 0; c < 4; c++) {
      const d = Math.abs(got[p + c] - want[p + c]);
      if (d > 0) { bytes++; differs = true; if (d > max) max = d; }
    }
    if (differs) {
      pixels++;
      if (first === null) first = { x: (p / 4) % WIDTH, y: Math.floor(p / 4 / WIDTH), got: Array.from(got.subarray(p, p + 4)), want: Array.from(want.subarray(p, p + 4)) };
    }
  }
  return { bytes, pixels, max, first };
}

// ------------------------------------------------------------------ recording

const post = async (path, token, body, query = '') => {
  const res = await fetch(`${path}${query}`, { method: 'POST', headers: { 'X-Golden-Token': token }, body });
  if (!res.ok) throw new Error(`POST ${path} failed: HTTP ${res.status}`);
};

/** Entry point of tests/golden/record.html. `mode`: 'scenes' writes the scene files, 'pictures' draws and sends the set. */
export async function recordMain() {
  const params = new URLSearchParams(location.search);
  const token = params.get('token') || '';
  const mode = params.get('mode');
  try {
    if (mode === 'scenes') {
      for (const name of SCENE_NAMES) await post('/scene', token, makeScene(name), `?name=${encodeURIComponent(name)}`);
      await post('/done', token, '{}');
    } else if (mode === 'pictures') {
      if (!navigator.gpu) throw new Error('navigator.gpu is not available');
      const adapter = await navigator.gpu.requestAdapter();
      if (!adapter) throw new Error('no WebGPU adapter');
      const device = await adapter.requestDevice();
      const info = await adapterInfo(adapter);
      const sceneBytes = await loadSceneBytes();
      const pictures = await drawPictures(device, sceneBytes, { reuse: params.get('reuse') === '1' });
      const hashes = {};
      for (const [id, pixels] of pictures) {
        hashes[id] = await sha256(pixels);
        await post('/picture', token, pixels, `?id=${encodeURIComponent(id)}`);
      }
      const scenes = {};
      for (const name of SCENE_NAMES) scenes[name] = await sha256(sceneBytes[name]);
      const chrome = (/(?:Headless)?Chrome\/([\d.]+)/.exec(navigator.userAgent) || [])[1] || 'unknown';
      await post('/done', token, JSON.stringify({
        key: adapterKey(info), adapter: info, chrome, size: [WIDTH, HEIGHT], msaa: MSAA, frames: FRAMES, text: await textHashes(await loadShaders()), scenes, pictures: hashes,
      }));
      device.destroy();
    } else {
      throw new Error(`unknown mode ${mode}`);
    }
    document.title = 'done';
  } catch (e) {
    document.title = 'failed';
    try { await post('/failed', token, String((e && e.stack) || e)); } catch { /* no recorder to tell */ }
  }
}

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

// Fetches the WGSL texts the viewer needs. The core takes plain strings and never fetches.
// Files are found relative to this module, so the page can live anywhere the src/ folder is served.

import { FLAT_WGSL } from '../render/flat/index.js';
import { isBroken } from '../core/testhooks.js';

/**
 * Every WGSL file of the core. The list is complete: a job that fills one of the stubs (`shading`, `look`, `edges`,
 * `mips`, `outline`) edits the file and not this list.
 */
export const CORE_WGSL = {
  scene: '../core/wgsl/scene.wgsl',
  bounds: '../core/wgsl/bounds.wgsl',
  cull: '../core/wgsl/cull.wgsl',
  occlusion: '../core/wgsl/occlusion.wgsl',
  pyramid: '../core/wgsl/pyramid.wgsl',
  probe: '../core/wgsl/probe.wgsl',
  shading: '../core/wgsl/shading.wgsl',
  look: '../core/wgsl/look.wgsl',
  edges: '../core/wgsl/edges.wgsl',
  mips: '../core/wgsl/mips.wgsl',
  outline: '../core/wgsl/outline.wgsl',
};

/**
 * Fetch the WGSL texts: the core's and the renderers'. A renderer module exports its own list (`FLAT_WGSL` in
 * src/render/flat/index.js), `{ name: absolute URL }`; the page and tests/lib/engine.js pass the lists of the
 * renderers they register. With no argument Flat's list is used (the pin test hashes `flat` from a bare call).
 * @param {{ [name: string]: string | URL }[]} [rendererLists]
 * @returns {Promise<{ [name: string]: string }>} the text of every file, by name
 */
export async function loadShaders(rendererLists = [FLAT_WGSL]) {
  const files = {};
  for (const [name, rel] of Object.entries(CORE_WGSL)) files[name] = new URL(rel, import.meta.url);
  const owner = new Map(Object.keys(files).map((name) => [name, 'the core']));
  rendererLists.forEach((list, i) => {
    for (const [name, url] of Object.entries(list)) {
      const file = new URL(url, import.meta.url);
      // a name is one file: a renderer's list never replaces a core file (its `look` would shadow the core's), nor another renderer's
      if (name in files && !isBroken('shader-name-shadowed') && (owner.get(name) === 'the core' || files[name].href !== file.href)) {
        throw new Error(`shader "${name}" of renderer list ${i} is already a shader of ${owner.get(name)}: rename it`);
      }
      files[name] = file;
      owner.set(name, `renderer list ${i}`);
    }
  });
  const out = {};
  await Promise.all(Object.entries(files).map(async ([name, url]) => {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`could not load shader ${name} (${url.pathname}): HTTP ${res.status}`);
    out[name] = await res.text();
  }));
  return out;
}

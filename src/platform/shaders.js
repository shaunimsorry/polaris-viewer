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

const FILES = {
  scene: '../core/wgsl/scene.wgsl',
  bounds: '../core/wgsl/bounds.wgsl',
  cull: '../core/wgsl/cull.wgsl',
  occlusion: '../core/wgsl/occlusion.wgsl',
  pyramid: '../core/wgsl/pyramid.wgsl',
  probe: '../core/wgsl/probe.wgsl',
  flat: '../render/flat/flat.wgsl',
};

/** @returns {Promise<{ scene: string, bounds: string, cull: string, occlusion: string, pyramid: string, probe: string, flat: string }>} */
export async function loadShaders() {
  const out = {};
  await Promise.all(Object.entries(FILES).map(async ([name, rel]) => {
    const url = new URL(rel, import.meta.url);
    const res = await fetch(url);
    if (!res.ok) throw new Error(`could not load shader ${rel}: HTTP ${res.status}`);
    out[name] = await res.text();
  }));
  return out;
}

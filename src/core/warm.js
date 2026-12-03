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

// A tiny built-in model for warming up: three triangles that use all three raster buckets
// (normal, mirrored node, double-sided material). Drawing it once at start-up makes the GPU
// and the browser set up their pipelines and queues before the user's file arrives, so the
// first real picture does not pay for them. See Frame.warm in src/core/frame.js.

import { buildModel } from './gltf.js';

/** @returns {{ model: object, bin: Uint8Array }} */
export function warmupModel() {
  const positions = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
  const bin = new Uint8Array(positions.buffer.slice(0));
  const json = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: bin.length }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: bin.length }],
    accessors: [{ bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] }],
    materials: [{}, { doubleSided: true }],
    meshes: [
      { primitives: [{ attributes: { POSITION: 0 }, material: 0 }] },
      { primitives: [{ attributes: { POSITION: 0 }, material: 1 }] },
    ],
    nodes: [{ mesh: 0 }, { mesh: 0, scale: [-1, 1, 1] }, { mesh: 1, translation: [0, 2, 0] }],
    scenes: [{ nodes: [0, 1, 2] }],
    scene: 0,
  };
  return { model: buildModel(json, { binLength: bin.length }), bin };
}

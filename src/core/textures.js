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

// The texture store of the renderer context (`ctx.textures`): a stub. Owner: job J7a (view modes design, sections 3.2 and 8.1).
// It has the shape the renderers are written against, and holds no texture: no layout, no bind group, nothing still
// loading. J7a fills it in (arrays by size class, mips, a memory budget, group 3) without a change to the frame.
//
//   createTextureStore({ device, on, invalidate, scene })
//     device       the GPU device
//     on(ev, fn)   the renderer events of the frame ('load': a new scene is built and not shown, 'swap': it is shown, 'discard': it is
//                  dropped, 'reset', 'mode' ...; payloads in `Frame._contextFor`); returns the function that stops listening. The store
//                  keeps what a reload shares by hash and frees the old scene's layers at 'swap'.
//     invalidate() asks the frame for one more picture (a texture batch arrived: "texture batches wake one frame each")
//     scene()      the Scene shown now
//   store.layout       the bind group layout of group 3, or null while there is none
//   store.group()      the bind group of the textures of the scene drawn now, or null
//   store.progress()   0 to 1: below 1 while textures are still being decoded and uploaded
//   store.whenLoaded() resolves when every texture asked for so far is on the GPU (`frame.settled()` waits for it)
//   store.dispose()

/**
 * @param {{ device: GPUDevice, on?: (ev: string, fn: (payload: object) => void) => () => void, invalidate?: () => void, scene?: () => object }} opts
 * @returns {{ ctx: object, layout: GPUBindGroupLayout | null, group: () => GPUBindGroup | null, progress: () => number, whenLoaded: () => Promise<void>, dispose: () => void }}
 */
export function createTextureStore(opts) {
  return {
    ctx: opts, // what the frame gave the store; the stub only keeps it
    device: opts.device,
    layout: null,
    group: () => null,
    progress: () => 1,
    whenLoaded: () => Promise.resolve(),
    dispose() {},
  };
}

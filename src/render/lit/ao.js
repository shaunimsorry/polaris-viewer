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

// Ambient occlusion of the Lit renderer (view modes design, sections 3.5 and 8.3): a STUB that J4 ships so that the call sites exist. Owner: job J6, who
// fills this file, `ao.wgsl`, `aoblur.wgsl` and `aoread.wgsl` and changes no other file. What `render/lit/index.js` calls:
//
//   init(ctx)         at the start of Lit's `init`, before its first await (see shadows.js); may return a promise
//   needsDepth()      from Lit's `keepDepth()`: true when the chain reads the depth of the main pass, which the frame then keeps
//   encode(f, hdr)    from Lit's `finish(f)`, between the resolve and the composite: the chain is recorded into `f.encoder`; `hdr` is the
//                     resolved HDR target, `{ texture, view, width, height }`, rgba16float: rgb the exposed radiance, a the share of it that the
//                     sky light gives (the composite applies the occlusion to that share alone)
//   layoutEntries()   once, after `init`: the `GPUBindGroupLayoutEntry`s the composite needs in its group 0, binding 1 and up (binding 0 is the HDR
//                     target); `aoread.wgsl` declares the same bindings
//   resources(f)      every frame: the `GPUBindGroupEntry`s for those bindings (the composite's bind group is made again when a resource object changes)
//   progress()        0 to 1; below 1 the frame draws once more (AO that refines once the camera stops)
//   resize(w, h)      the size of the target changed (Lit calls it from its own `resize`)
//   dispose()
//
// The lookup is `aoAt(pixel)` in `aoread.wgsl`, called by the composite for every pixel; the stub's answer is 1, no occlusion.

/** @returns {{ init: Function, needsDepth: () => boolean, encode: Function, layoutEntries: () => object[], resources: (f: object) => object[], progress: () => number, resize: Function, dispose: Function }} */
export function createAo() {
  return {
    init() {},
    needsDepth: () => false,
    encode() {},
    layoutEntries: () => [],
    resources: () => [],
    progress: () => 1,
    resize() {},
    dispose() {},
  };
}

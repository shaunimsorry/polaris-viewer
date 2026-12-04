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

// The materials of the Lit renderer (view modes design, sections 3.2, 3.3 and 8.3): a STUB that J4 ships so that the call sites exist. Owner: job J7c, who fills this
// file and `material.wgsl` and changes no other file. What `render/lit/index.js` calls:
//
//   init(ctx)          at the start of Lit's `init`, before its first await (see shadows.js); may return a promise
//   bucketStates()     once, after `init`: one entry per raster bucket of the cull, in bucket order, `{ cullMode, frontFace, double, blend?,
//                      alphaToCoverage?, entryPoint? }`. Lit makes one pipeline for each (`double` sets the shader's DOUBLE constant; `blend` marks a bucket
//                      that is NOT drawn with the opaque ones but by `drawBlend`: `true` is the premultiplied state `LIT_BLEND` of index.js and selects the
//                      entry point `fsBlend` of lit.wgsl (premultiplied colour, `Surface.alpha` as alpha; the target's sky share becomes what is behind it
//                      times one minus alpha), a `GPUBlendState` is used as it is; `alphaToCoverage` selects the entry point `fsMask`, which covers the
//                      samples of a pixel by `Surface.alpha`: the colour's alpha is the sky share, so the hardware's alpha-to-coverage, which reads it, is
//                      not used; `entryPoint` names any entry point of lit.wgsl and wins over both).
//                      The stub: today's three buckets (back faces culled counter-clockwise, culled clockwise for mirrored nodes, double-sided)
//   wantsTextures()    true: the lines of lit.wgsl that end in `// @tex` are kept (the material index, TEXCOORD_0 and TEXCOORD_1 and the tangent
//                      reach `surfaceOf` as the fields of `SurfaceIn`; false: they are stripped and the fields are zero)
//   groupLayout()      the layout of group 3 of the main pass (`ctx.textures.layout`), or null for none; Lit then binds `ctx.textures.group()` there
//   cullOptions()      options for the view's Culler while Lit is shown (the routing bit of the masked and blend buckets), or undefined
//   drawBlend(pass, f, drawBucket)  at the end of the last main pass, after the opaque buckets and the sky: `drawBucket(b, phase)` draws bucket `b`
//                      with its pipeline and the Lit bind groups from the lists of one phase of the cull (1: what was visible last frame, 2: the rest;
//                      phase 2 is empty in a frame without occlusion); `drawBucket(b)` draws both, phase 1 first. A blend bucket that phase 1 found
//                      must be drawn here too: the first pass skips it. The stub draws nothing
//   progress()         0 to 1 (textures still arriving); Lit's own progress is the smallest
//   dispose()
//
// The shading side is `surfaceOf(SurfaceIn) -> Surface` in `material.wgsl` (the stub gives the factors).

/** Today's three buckets of the cull. */
export const OPAQUE_BUCKETS = Object.freeze([
  { cullMode: 'back', frontFace: 'ccw', double: false },
  { cullMode: 'back', frontFace: 'cw', double: false },
  { cullMode: 'none', frontFace: 'ccw', double: true },
].map(Object.freeze));

/** @returns {{ init: Function, bucketStates: () => object[], wantsTextures: () => boolean, groupLayout: () => (GPUBindGroupLayout | null), cullOptions: () => (object | undefined), drawBlend: Function, progress: () => number, dispose: Function }} */
export function createMaterials() {
  return {
    init() {},
    bucketStates: () => OPAQUE_BUCKETS,
    wantsTextures: () => false,
    groupLayout: () => null,
    cullOptions: () => undefined,
    drawBlend() {},
    progress: () => 1,
    dispose() {},
  };
}

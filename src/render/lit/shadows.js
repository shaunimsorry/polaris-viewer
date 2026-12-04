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

// The sun's shadows of the Lit renderer (view modes design, sections 3.4 and 8.3): a STUB that J4 ships so that the call sites exist. Owner: job J5, who
// fills this file, `shadow.wgsl`, `shadowlookup.wgsl` and `sunview.js` and changes no other file. The object `createShadows()` returns is what
// `render/lit/index.js` calls, in these places and no others:
//
//   init(ctx)         at the start of Lit's `init`, before its first await (subscribe to `ctx.on` here: a renderer hears the events from its
//                     init on, and its own state is rebuilt on 'reset' and 'swap'); may return a promise, which Lit waits for
//   encode(f)         from Lit's `prepare(f)`, before the view's cull 1: the shadow maps are drawn into `f.encoder` here (`f` is the frame record
//                     of src/render/flat/index.js)
//   layoutEntries()   once, after `init`: the `GPUBindGroupLayoutEntry`s the fragment needs in group 2 of the main pass, binding 3 and up
//                     (bindings 0 to 2 are the lists, the bucket and the Lit uniform; binding 30, `LIT_MR_BINDING`, is Lit's own: stay below it);
//                     `shadowlookup.wgsl` declares the same bindings
//   resources(f)      every frame: the `GPUBindGroupEntry`s for those bindings; Lit makes its bind groups again when an entry's resource
//                     object is not the one it used before
//   progress()        0 to 1; below 1 the frame draws once more (the maps that are still being made); Lit's own progress is the smallest
//   dispose()
//
// The lookup is `shadowAt(rel, n, dist)` in `shadowlookup.wgsl`, called in uniform control flow in the fragment when `TERM_SHADOWS` is on (a
// comparison sampler may be used in it); the stub's answer is 1, the sun everywhere.

/** @returns {{ init: Function, encode: Function, layoutEntries: () => object[], resources: (f: object) => object[], progress: () => number, dispose: Function }} */
export function createShadows() {
  return {
    init() {},
    encode() {},
    layoutEntries: () => [],
    resources: () => [],
    progress: () => 1,
    dispose() {},
  };
}

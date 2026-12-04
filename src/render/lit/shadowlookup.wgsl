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

// The shadow lookup of the Lit renderer (view modes design, sections 3.4 and 8.3): a STUB. Owner: job J5, who replaces `shadowAt` and declares the
// bindings it needs in group 2 of the main pass, binding 3 and up (see shadows.js `layoutEntries`). The text is part of Lit's main-pass module,
// after `look.wgsl`, `shading.wgsl` and the sections of `scene.wgsl`, so it can read `litu` (the `LitUniform` of shading.wgsl: the look and the view)
// and `frame`.

/**
 * The share of the sun that reaches the point, 0 (all shadow) to 1 (all sun). `rel` is the camera-relative world position, `n` the unit
 * shading normal, `dist` the distance from the eye along the view ray (the cascade is chosen by it). Called in uniform control flow, only when
 * `TERM_SHADOWS` is on. The stub: 1.
 */
fn shadowAt(rel: vec3f, n: vec3f, dist: f32) -> f32 {
  return 1.0;
}

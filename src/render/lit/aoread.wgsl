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

// The ambient occlusion lookup of the Lit composite (view modes design, sections 3.5 and 8.3): a STUB. Owner: job J6, who replaces `aoAt` and declares the
// bindings it needs in group 0 of the composite, binding 1 and up (binding 0 is the HDR target; see ao.js `layoutEntries`). The text is part of the
// composite's module, after `composite.wgsl`'s own declarations and the `types` section of `scene.wgsl`.

/**
 * The occlusion of the sky light at the pixel `pixel` (integer pixel coordinates of the picture), 0 (fully occluded) to 1 (open). The composite
 * scales the sky share of the radiance by `1 - (1 - ao) * share`. The stub: 1.
 */
fn aoAt(pixel: vec2u) -> f32 {
  return 1.0;
}

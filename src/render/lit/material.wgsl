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

// The surface of the Lit renderer (view modes design, sections 3.3 and 8.3): the STUB of `surfaceOf`. Owner: job J7c, who replaces `surfaceOf` (maps, texture
// transform, normal maps, alpha mask) and, with `wantsTextures()` true in materials.js, reads the extra fields of `SurfaceIn`; no other file changes.
// The text is part of Lit's main-pass module, which defines `SurfaceIn` and `Surface` (lit.wgsl) and the group-3 bindings the textures declare.

/** The surface a fragment is: the factors of its material, nothing from textures. Called in uniform control flow. */
fn surfaceOf(si: SurfaceIn) -> Surface {
  var s: Surface;
  s.base = si.base;
  s.metallic = si.metallic;
  s.roughness = si.roughness;
  s.emissive = si.emissive;
  s.n = si.n;
  s.occlusion = 1.0;
  s.alpha = 1.0;
  return s;
}

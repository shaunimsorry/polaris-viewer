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

// The Look uniform of the lit modes (view modes design, section 4), the struct `Look`. Owner: job J3. src/core/look.js packs it
// (`packLook`) and lists the same fields (`LOOK_LAYOUT`); a test reads this text and a GPU round trip against that list, so a field
// added here is added there, in the same place. Every field is a vec4 (16 bytes, no padding to think about). Not bound here: a
// renderer declares `var<uniform> look: Look` in its own group.
//
// Units: lux for illuminance, metres, linear colours. Directions are glTF axes (+Y up). Exposure is 1 / (1.2 * 2^EV100).
//
// Frozen base for the lit modes (J4), the shadows (J5), the AO (J6) and the stills: a field is added here and in `LOOK_LAYOUT`
// (look.js) together, none changes meaning. `horizon` is the default colour at the horizon only; the shape of the sky gradient
// (horizon to zenith, the sun's glow and disc) belongs to J4's shader and may read more of this struct.

// The largest value a shaded colour is allowed to have before it is written to an HDR target (the half-float range ends at 65504;
// the margin keeps a blend or a blur of two such values finite). Every lit shader clamps to this one number.
const LOOK_HDR_MAX: f32 = 60000.0;

const TERM_BRDF: u32 = 1u;            // glTF metallic-roughness BRDF (off: the plain Lambert term)
const TERM_SKY_AMBIENT: u32 = 2u;     // uniform sky irradiance (1 + n_y) / 2
const TERM_HAZE: u32 = 4u;            // exponential height fog
const TERM_SHADOWS: u32 = 8u;         // the sun's shadow lookup
const TERM_SKY_BACKGROUND: u32 = 16u; // the sky gradient behind the scene (off: the flat sky colour)
const TERM_AO: u32 = 32u;             // ambient occlusion on the sky term
const TERM_WIRE: u32 = 64u;           // the wireframe overlay

struct Look {
  sun: vec4f,      // xyz: unit direction toward the sun, w: illuminance (lux)
  sunDisc: vec4f,  // x: angular diameter (radians), y: cos of the angular radius, z: solid angle (steradians), w: 0
  sky: vec4f,      // xyz: sky colour (linear), w: sky illuminance on a horizontal plane (lux)
  horizon: vec4f,  // xyz: the colour at the horizon (linear), w: the ground bounce (the ground's albedo, 0 turns it off; the look's `bounce`, read by groundBounce in lit.wgsl)
  exposure: vec4f, // x: exposure, y: EV100, zw: 0
  haze: vec4f,     // x: sigma0 (1/m) = 3.912 / visibility, y: scale height (m), z: base height h0 (m), w: visibility (m)
  ao: vec4f,       // x: radius (m), y: strength, z: policy (0 always, 1 when the view is still, 2 auto: always on a strong GPU, once after the camera stops on a weak one), w: 0
  shadow: vec4f,   // x: side of the nearest cascade's map (texels), y: side of the other maps, zw: 0
  terms: vec4u,    // x: the TERM_* flags that are on, yzw: 0
}

/** Is the shading term `bit` (a TERM_* flag) on? */
fn lookTerm(l: Look, bit: u32) -> bool {
  return (l.terms.x & bit) != 0u;
}

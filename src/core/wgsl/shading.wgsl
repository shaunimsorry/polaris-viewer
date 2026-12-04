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

// Shared shading code of the lit modes (view modes design, sections 3.3, 3.5, 3.6 and 4): the metallic-roughness BRDF with the sun and the
// sky light, the sky gradient (with the sun's glow and disc), the height haze, the view-ray helpers, the HDR output clamp and the tone curve.
// Owner: job J4. A later path tracer shares this file, so it depends on nothing but `look.wgsl`: a module that uses it is `look.wgsl` (the `Look`
// struct and the TERM_* flags), then this file, then the module's own text; it uses nothing of `scene.wgsl`, and its constants and structs are
// named so that they cannot clash with that file's (`SHADING_PI`, not `PI`).
//
// Units are the look contract's: illuminance in lux, radiance in lux / pi (so a white card under E lux has radiance E / pi), lengths in
// metres, linear colours, glTF axes (+Y up). Everything here returns radiance before exposure; `toHdr` applies the exposure and the HDR
// clamp (the only place where either happens, so that the clamp can never come before the exposure); `toneCurve` is applied by the composite.
//
// Calibration against Blender (view modes design, section 13), the three numbers a test reproduces: with `TERM_BRDF` off the surface is
// the plain Lambert term base / pi, so a white card under a sun of strength 1 at normal incidence has radiance 1 / pi (0.31831), at 60
// degrees from the normal cos(60) / pi (0.15915), and under a uniform sky of illuminance pi (a Blender world of strength 1) radiance 1.
// With the BRDF on, a rough white dielectric lands within 1 % of Blender's Principled (multiscatter GGX): the diffuse weight is one minus the
// specular lobe's directional albedo (`envBrdfApprox`), so the surface gives back the light it was given (a white furnace gives 1).

const SHADING_PI: f32 = 3.14159265358979;

/** 1 / pi: the Lambert term's normalisation (one place, so that a missing division is one edit). */
const DIFFUSE_NORM: f32 = 0.3183098861837907;

/** The smallest roughness the BRDF uses: a mirror under a point-like sun would be a single bright texel. */
const SHADING_MIN_ROUGHNESS: f32 = 0.045;

/** The dielectric's reflectance at normal incidence (index of refraction 1.5). */
const DIELECTRIC_F0: f32 = 0.04;

/** The sky gradient: `mix(horizon, zenith, sin(elevation)^SKY_GRADIENT_POWER)`. */
const SKY_GRADIENT_POWER: f32 = 0.5;

/**
 * The horizon's luminance over the zenith's. A clear sky is several times brighter at the horizon than overhead (the CIE clear-sky
 * gradation gives 3 to 4); 3 with the power above gives a dome whose mean is 1.4 times its zenith.
 */
const SKY_HORIZON_RATIO: f32 = 3.0;

/** The aureole around the sun: this fraction of the sun's illuminance, spread by a Henyey-Greenstein lobe of anisotropy `SKY_GLOW_ANISOTROPY`. */
const SKY_GLOW_STRENGTH: f32 = 0.02;
const SKY_GLOW_ANISOTROPY: f32 = 0.8;

/**
 * The view of a lit frame, after the `Look`: the inverse of the camera-relative view-projection matrix (column-major, reversed depth: 1 on the near plane,
 * 0 at infinity or at the far end of an orthographic range), the eye in world space and the size of the picture.
 */
struct LitView {
  invVp: mat4x4f,
  eye: vec4f,  // xyz: the eye in world space (the f64 eye rounded to f32: only its height is used, for the haze), w: 0
  size: vec4f, // x, y: the picture in pixels, z: the width of a wire line in pixels, w: 1 for an orthographic projection, 0 for a perspective one
}

/**
 * The numbers of the sky and the haze that depend on the look alone, worked out once per frame on the CPU (`skyConstants` in render/lit/index.js; a test holds it
 * to `skyConstsOf` below) so that the fragments of the main pass do not work them out again: the horizon radiance (xyz) and the aureole's scale (w), and the zenith's radiance.
 */
struct SkyConsts {
  horizon: vec4f, // xyz: the sky's radiance at the horizon, w: the aureole's scale, E_sun * SKY_GLOW_STRENGTH * (1 - g^2) / (4 pi) * (the sun's elevation gate)
  zenith: vec4f,  // xyz: the sky's radiance at the zenith
}

/** The uniform of the lit renderers: 272 bytes, `look` at 0, `view` at 144 and `sky` at 240. */
struct LitUniform {
  look: Look,
  view: LitView,
  sky: SkyConsts,
}

// ------------------------------------------------------------------------------------------------ rays

/** A ray of the view: where it starts (camera-relative: the eye is the origin of a perspective view) and its unit direction. */
struct ViewRay {
  origin: vec3f,
  dir: vec3f,
}

/** The pixel position (`@builtin(position).xy`) as normalised device coordinates, y up. */
fn ndcOf(pixel: vec2f, size: vec2f) -> vec2f {
  return vec2f(pixel.x / size.x * 2.0 - 1.0, 1.0 - pixel.y / size.y * 2.0);
}

/**
 * The ray through the point `ndc` of the picture, from the inverse view-projection matrix alone, so that it holds for every projection that has
 * the depth convention above. Two points of the ray are the unprojected `ndc` at depth 1 (on the near plane) and depth 0.5. A perspective ray
 * starts at the eye (the origin of the camera-relative space), whatever the near plane; an orthographic ray is parallel to all the others and
 * starts on the near plane, so the haze of an orthographic view counts from there. The two cases are told apart by the homogeneous coordinate
 * of the unprojected points: it changes with the depth in a perspective view and stays the same in an orthographic one.
 */
fn pixelRay(invVp: mat4x4f, ndc: vec2f) -> ViewRay {
  let ha = invVp * vec4f(ndc, 1.0, 1.0);
  let hb = invVp * vec4f(ndc, 0.5, 1.0);
  let a = ha.xyz / ha.w;
  let b = hb.xyz / hb.w;
  let ortho = abs(ha.w - hb.w) <= 1e-5 * max(abs(ha.w), abs(hb.w));
  var r: ViewRay;
  r.dir = normalize(b - a);
  r.origin = select(vec3f(0.0), a, ortho);
  return r;
}

/** The distance along the view ray from its origin to the point at `depth` (the depth buffer's value) under `ndc`: the eye's distance in a perspective view, the distance from the near plane in an orthographic one. */
fn distanceAt(invVp: mat4x4f, ndc: vec2f, depth: f32) -> f32 {
  return distanceAtRay(invVp, ndc, depth, pixelRay(invVp, ndc));
}

/** `distanceAt` for a caller that has the pixel's ray already (`ray = pixelRay(invVp, ndc)`). */
fn distanceAtRay(invVp: mat4x4f, ndc: vec2f, depth: f32, ray: ViewRay) -> f32 {
  let h = invVp * vec4f(ndc, depth, 1.0);
  if (abs(h.w) < 1e-30) { return 3.0e38; } // depth 0 at infinity
  return length(h.xyz / h.w - ray.origin);
}

/**
 * The view ray of a fragment of the main pass. `rel` is the fragment's camera-relative position. In a perspective view every ray starts at the eye (the
 * origin of that space), so the direction is `rel` normalised and no matrix is needed. An orthographic view (`view.size.w` not 0, set by `packLit` from the
 * projection matrix) takes the general path, `pixelRay`.
 */
fn fragmentRay(view: LitView, rel: vec3f, ndc: vec2f) -> ViewRay {
  if (view.size.w != 0.0) { return pixelRay(view.invVp, ndc); }
  var r: ViewRay;
  r.origin = vec3f(0.0);
  r.dir = normalize(rel);
  return r;
}

/** The distance of a fragment along its ray (see `distanceAtRay`), from `rel` itself in a perspective view; `ray` is `fragmentRay`'s. */
fn fragmentDistance(view: LitView, rel: vec3f, ndc: vec2f, depth: f32, ray: ViewRay) -> f32 {
  if (view.size.w != 0.0) { return distanceAtRay(view.invVp, ndc, depth, ray); }
  return length(rel);
}

// ------------------------------------------------------------------------------------------------ output

fn luminanceOf(c: vec3f) -> f32 {
  return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

/**
 * Radiance as the HDR target keeps it: times the exposure, a NaN taken as 0 (it would poison the MSAA resolve and every pixel the composite blends
 * it into; the bit test is used because a comparison of a NaN with itself may be folded away), then clamped to 0 .. `LOOK_HDR_MAX` (the sun's disc
 * would not fit the half-float range otherwise, and a negative value has no meaning). The exposure comes first: the clamp is on what the target holds.
 */
fn toHdr(radiance: vec3f, exposure: f32) -> vec3f {
  let c = radiance * exposure;
  let isNan = (bitcast<vec3u>(c) & vec3u(0x7fffffffu)) > vec3u(0x7f800000u);
  return clamp(select(c, vec3f(0.0), isNan), vec3f(0.0), vec3f(LOOK_HDR_MAX));
}

/**
 * The filmic curve of the Lit composite, applied to the exposed radiance (scene-linear: 1 is the exposure's saturation point) before the output
 * encoding. It is the rational fit of an ACES-like filmic curve, `x (a x + b) / (x (c x + d) + e)`, with the published coefficients
 * a 2.51, b 0.03, c 2.43, d 0.59, e 0.14 (K. Narkowicz, "ACES Filmic Tone Mapping Curve"), the numerator scaled by c / a so that the curve
 * approaches 1 and never reaches it: every radiance below the HDR maximum keeps its own output, the highlights roll off and do not clip.
 * Mid-grey 0.18 maps to 0.2584, 1 to 0.7782, 4 to 0.9468. Per channel, so a very bright saturated colour drifts toward white.
 * Emissive colours go through it like everything else, as the radiance the HDR target holds: an emissive factor of 1 (display-referred: 1 at the
 * target) shows as 0.78, a factor of 4 or more as near white.
 */
const TONE_A: f32 = 2.43;
const TONE_B: f32 = 0.029043824; // 0.03 * 2.43 / 2.51
const TONE_C: f32 = 2.43;
const TONE_D: f32 = 0.59;
const TONE_E: f32 = 0.14;

fn toneCurve(c: vec3f) -> vec3f {
  let x = max(c, vec3f(0.0));
  return (x * (TONE_A * x + vec3f(TONE_B))) / (x * (TONE_C * x + vec3f(TONE_D)) + vec3f(TONE_E));
}

/** sRGB-encoded colour (0..1) back to linear. */
fn srgbToLinear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow((c + vec3f(0.055)) / 1.055, vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}

// ------------------------------------------------------------------------------------------------ sky

/** A colour with its luminance made 1 (its tint). */
fn tintOf(c: vec3f) -> vec3f {
  return c / max(luminanceOf(c), 1e-9);
}

/** The radiance of the sky's gradient at its zenith and at its horizon (see `skyBudget`). */
struct SkyBudget {
  zenith: vec3f,
  horizon: vec3f,
}

/**
 * The sky dome's two end colours, normalised so that its horizontal illuminance is the look's `E_sky`. The gradient is `mix(H, Z, mu^p)` of the
 * elevation sine `mu` (H the horizon radiance, Z the zenith's, p `SKY_GRADIENT_POWER`); a horizontal plane gets `2 pi` times its integral of `mu`
 * over `mu` from 0 to 1, which is `pi (H (1 - w) + w Z)` with `w = 2 / (p + 2)`. The horizon's luminance is `SKY_HORIZON_RATIO` (R) times the
 * zenith's, so the luminance is fixed by `E_sky`'s luminance alone: `Lz = lum(E_sky c) / (pi k)`, `k = R (1 - w) + w`. The horizon takes the look's
 * horizon colour (its tint); the zenith's tint is what is left of the sky colour's per-channel budget, `(k c - R (1 - w) h) / w`, so that
 * each channel of the dome gives the horizontal plane the sky light's own colour as well as its luminance, and the zenith comes out deeper
 * in colour than the sky colour (a negative channel is cut and the tint normalised again).
 */
fn skyBudget(l: Look) -> SkyBudget {
  let w = 2.0 / (SKY_GRADIENT_POWER + 2.0);
  let k = SKY_HORIZON_RATIO * (1.0 - w) + w;
  let lz = l.sky.w * luminanceOf(l.sky.xyz) / (SHADING_PI * k);
  let ct = tintOf(l.sky.xyz);
  let ht = tintOf(l.horizon.xyz);
  let zt = tintOf(max((k * ct - SKY_HORIZON_RATIO * (1.0 - w) * ht) / w, vec3f(0.0)));
  var o: SkyBudget;
  o.zenith = lz * zt;
  o.horizon = SKY_HORIZON_RATIO * lz * ht;
  return o;
}

/** The `SkyConsts` of a look (what the CPU packs; see the struct). */
fn skyConstsOf(l: Look) -> SkyConsts {
  let b = skyBudget(l);
  let g = SKY_GLOW_ANISOTROPY;
  var o: SkyConsts;
  o.horizon = vec4f(b.horizon, l.sun.w * SKY_GLOW_STRENGTH * (1.0 - g * g) / (4.0 * SHADING_PI) * smoothstep(-0.1, 0.0, l.sun.y));
  o.zenith = vec4f(b.zenith, 0.0);
  return o;
}

/** The radiance of the uniform sky of the look (the term that is off for a flat sky background): `c * E_sky / pi`. */
fn skyFlatRadiance(l: Look) -> vec3f {
  return l.sky.xyz * l.sky.w / SHADING_PI;
}

/** The radiance of the sky's gradient in the direction `dir` (unit): the horizon radiance at and below the horizon, the zenith's straight up. No sun. */
fn skyGradient(l: Look, dir: vec3f) -> vec3f {
  let mu = clamp(dir.y, 0.0, 1.0);
  let b = skyBudget(l);
  return mix(b.horizon, b.zenith, pow(mu, SKY_GRADIENT_POWER));
}

/** The radiance of the sky at the horizon: the colour the haze takes in its light and the sky meets the ground in. */
fn skyHorizonRadiance(l: Look) -> vec3f {
  return skyBudget(l).horizon;
}

/**
 * The aureole around the sun (see `SKY_GLOW_STRENGTH`) in the direction `dir`, with no regard for where the ray points: it is gone only when the
 * sun is below the horizon. Not part of the budget `skyBudget` normalises (about 2 % of the sun's illuminance at most). The haze uses this form: fog
 * in front of distant ground that lies toward a low sun is lit by the sun like the fog in front of the sky.
 */
fn skyGlowOfSun(l: Look, dir: vec3f) -> vec3f {
  let g = SKY_GLOW_ANISOTROPY;
  let c = dot(dir, l.sun.xyz);
  let hg = (1.0 - g * g) / (4.0 * SHADING_PI * pow(1.0 + g * g - 2.0 * g * c, 1.5));
  let shown = smoothstep(-0.1, 0.0, l.sun.y);
  return vec3f(l.sun.w * SKY_GLOW_STRENGTH * hg * shown);
}

/** The aureole as the sky background shows it: `skyGlowOfSun`, gone below the horizon line. */
fn skyGlow(l: Look, dir: vec3f) -> vec3f {
  return skyGlowOfSun(l, dir) * smoothstep(-0.02, 0.02, dir.y);
}

/**
 * The sun's disc seen in direction `dir`: the sun's illuminance over its solid angle, white. `pixelAngle` is the angle one pixel covers (radians);
 * the edge of the disc is a linear ramp that wide, because the sky is shaded once per pixel and the multisampling would not smooth it.
 * The angle between two unit vectors is taken from the cross product and the dot product together (the dot product alone has no precision near 1).
 */
fn skyDisc(l: Look, dir: vec3f, pixelAngle: f32) -> vec3f {
  let s = l.sun.xyz;
  let ang = atan2(length(cross(dir, s)), dot(dir, s));
  let cover = clamp((0.5 * l.sunDisc.x - ang) / max(pixelAngle, 1e-6) + 0.5, 0.0, 1.0);
  let radiance = l.sun.w / max(l.sunDisc.z, 1e-9);
  return vec3f(radiance * cover * smoothstep(-0.01, 0.01, dir.y));
}

/** The sky background in direction `dir`: the gradient, the aureole and the disc. */
fn skyRadiance(l: Look, dir: vec3f, pixelAngle: f32) -> vec3f {
  return skyGradient(l, dir) + skyGlow(l, dir) + skyDisc(l, dir, pixelAngle);
}

// ------------------------------------------------------------------------------------------------ haze

/**
 * The optical depth of the exponential height fog along a ray of length `s` metres that starts at height `hA` and rises with the direction's vertical
 * cosine `dy`. The density is `sigma0 * exp(-(h - h0) / H)` (`haze` is the look's `haze` field: x sigma0, y H, z h0); along the ray the height is
 * `hA + dy t`, so the integral is `sigma0 exp(-(hA - h0) / H) s (1 - exp(-k)) / k` with `k = dy s / H`, and the limit of the last factor for
 * `k` near 0 (a horizontal ray) is 1 (written as its series there, so that nothing is divided by zero).
 */
fn hazeOpticalDepth(haze: vec4f, hA: f32, dy: f32, s: f32) -> f32 {
  let scale = max(haze.y, 1.0);
  let k = clamp(dy * s / scale, -80.0, 80.0);
  var phi = 1.0 - 0.5 * k + k * k / 6.0;
  if (abs(k) > 1e-3) { phi = (1.0 - exp(-k)) / k; }
  let base = exp(clamp(-(hA - haze.z) / scale, -80.0, 80.0));
  return min(haze.x * base * s * phi, 1.0e4);
}

/** The optical depth of the whole ray from height `hA` out to infinity (a pixel of the sky): the fog above the eye, `sigma0 exp(-(hA - h0) / H) H / dy`; a ray that does not rise is all fog. */
fn hazeOpticalDepthInfinite(haze: vec4f, hA: f32, dy: f32) -> f32 {
  let scale = max(haze.y, 1.0);
  if (dy <= 1e-6) { return 1.0e4; }
  let base = exp(clamp(-(hA - haze.z) / scale, -80.0, 80.0));
  return min(haze.x * base * scale / dy, 1.0e4);
}

/**
 * The light the fog adds along a ray in direction `dir`: the sky's horizon radiance and the aureole round the sun (the fog scatters forward).
 * The aureole is gated by the sun's elevation only, not by the ray's: a ray that points down at distant ground has fog in front of it too, and
 * a gate on the ray would cut a band of different colour along the horizon line toward a low sun.
 */
fn hazeInscatter(l: Look, dir: vec3f) -> vec3f {
  return hazeLight(skyConstsOf(l), l.sun.xyz, dir);
}

/** `hazeInscatter` from the constants of the frame (`sun` is the look's unit sun direction): what the fragments of the main pass call. */
fn hazeLight(k: SkyConsts, sun: vec3f, dir: vec3f) -> vec3f {
  let g = SKY_GLOW_ANISOTROPY;
  let glow = k.horizon.w / pow(1.0 + g * g - 2.0 * g * dot(dir, sun), 1.5);
  return k.horizon.xyz + vec3f(glow);
}

// ------------------------------------------------------------------------------------------------ BRDF

/** The result of lighting a surface: the radiance towards the viewer (before exposure) and the part of it that comes from the sky light (the ambient occlusion acts on that part alone). */
struct LitResult {
  radiance: vec3f,
  sky: vec3f,
}

/** The split-sum environment term for a uniform sky: scale and bias of the specular colour (Karis, "Physically based shading on mobile", an analytic fit of the table). */
fn envBrdfApprox(f0: vec3f, roughness: f32, nv: f32) -> vec3f {
  let c0 = vec4f(-1.0, -0.0275, -0.572, 0.022);
  let c1 = vec4f(1.0, 0.0425, 1.04, -0.04);
  let r = roughness * c0 + c1;
  let a004 = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
  let ab = vec2f(-1.04, 1.04) * a004 + r.zw;
  return f0 * ab.x + vec3f(ab.y);
}

/**
 * Light a surface point. `n` is the unit shading normal, `v` the unit vector toward the viewer, `sunVisible` the share of the sun that reaches the
 * point (1 without shadows). The glTF metallic-roughness BRDF (specification, appendix B): a Lambert diffuse term for the base colour of a dielectric,
 * a GGX specular lobe with the height-correlated Smith visibility and Schlick's Fresnel, `F0` the 4 % of a dielectric mixed toward the base colour by
 * the metalness. The diffuse term is weighted by one minus the specular lobe's directional albedo (`envBrdfApprox`, for the sun and for the sky), not
 * by the specification's one minus Fresnel: a rough white dielectric then gives back the light it receives, as Blender's Principled BSDF does (a
 * rough white card under a sun of 1 gives 0.3174 in Blender and 0.3166 here; the single-scatter pair of appendix B gives 0.3083). The sun is a
 * directional light of illuminance `E_sun` (radiance out = BRDF * E_sun * cos), the sky a uniform light of illuminance `E_sky` on a horizontal plane,
 * `(1 + n_y) / 2` of it on a surface of normal `n`, its specular part the split-sum fit for a uniform sky. With `TERM_BRDF` off the surface is the
 * plain Lambert term `base / pi` (the specular lobe and the metalness are gone); with `TERM_SKY_AMBIENT` off the sky light is gone.
 */
fn litRadiance(l: Look, n: vec3f, v: vec3f, base: vec3f, metallic: f32, roughness: f32, sunVisible: f32) -> LitResult {
  var o: LitResult;
  let nl = max(dot(n, l.sun.xyz), 0.0);
  let skyIrradiance = l.sky.w * l.sky.xyz * (0.5 + 0.5 * n.y);
  let skyOn = lookTerm(l, TERM_SKY_AMBIENT);
  if (!lookTerm(l, TERM_BRDF)) {
    o.sky = select(vec3f(0.0), base * DIFFUSE_NORM * skyIrradiance, skyOn);
    o.radiance = base * DIFFUSE_NORM * (l.sun.w * nl * sunVisible) + o.sky;
    return o;
  }
  let r = clamp(roughness, SHADING_MIN_ROUGHNESS, 1.0);
  let nv = max(dot(n, v), 1e-4);
  let f0 = mix(vec3f(DIELECTRIC_F0), base, metallic);
  let cdiff = base * (1.0 - metallic);
  let spec = envBrdfApprox(f0, r, nv); // what the specular lobe takes of the light, from all directions: the diffuse term gets the rest
  var sun = vec3f(0.0);
  if (nl > 0.0 && sunVisible > 0.0) {
    let a = r * r;
    let a2 = a * a;
    let h = normalize(v + l.sun.xyz);
    let nh = clamp(dot(n, h), 0.0, 1.0);
    let vh = clamp(dot(v, h), 0.0, 1.0);
    let d = nh * nh * (a2 - 1.0) + 1.0;
    let dGgx = a2 / (SHADING_PI * d * d);
    let vis = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2));
    let f = f0 + (vec3f(1.0) - f0) * pow(1.0 - vh, 5.0);
    let fr = (vec3f(1.0) - spec) * cdiff * DIFFUSE_NORM + f * (dGgx * vis);
    sun = fr * (l.sun.w * nl * sunVisible);
  }
  if (skyOn) {
    let refl = reflect(-v, n);
    let seen = clamp(0.5 + 0.5 * mix(refl.y, n.y, r), 0.0, 1.0); // the part of the reflection that looks at sky, not ground
    o.sky = (vec3f(1.0) - spec) * cdiff * DIFFUSE_NORM * skyIrradiance + spec * skyFlatRadiance(l) * seen;
  } else {
    o.sky = vec3f(0.0);
  }
  o.radiance = sun + o.sky;
  return o;
}

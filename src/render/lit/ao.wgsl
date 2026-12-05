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

// The ambient occlusion kernel of the Lit renderer (view modes design, section 3.5): the depth copies and a horizon-based kernel at half size, after the
// published family of horizon-based ambient occlusion (a horizon search along screen-space slices, weighted by distance). The module is the `common` section of
// aoread.wgsl (the uniform and the depth functions), then this file; ao.js makes one pipeline per entry point:
//   fsFull    the depth of the main pass (4 samples), sample 0, into `aoFull` (r32float); a value that is not a depth (negative, NaN, infinite, below 1e-9) is the sky
//   fsHalf    every second pixel of `aoFull` into `aoHalf`: the texel j is the pixel 2j
//   fsKernel  the occlusion of a texel of `aoHalf` and the texel's depth, into an rg32float texture (x: the occlusion, y: the depth, 0 on the sky: what the blurs and the
//             lookup read, one fetch per tap)
// The pass shapes are one full-screen triangle each (`vs`).
//
// The kernel, for the texel j with position P (the camera-relative position of the pixel 2j, from its depth):
//   the normal   from the positions of the four neighbouring texels: on each axis the difference to the neighbour on the nearer side (the smaller of the two),
//                so that the other side of an edge does not tilt it; the normal is cross(down, right), which faces the viewer for a surface that is seen;
//   the horizons 2 slices (screen directions a quarter turn apart) x 2 sides x 4 steps up to the radius (projected to pixels, at most 32 texels), the
//                directions and the step offsets from a 4x4 pattern over the texels (16 patterns x 4 directions: 64 directions round the circle; the blur is wider
//                than the pattern). A tap at the texel t has the position S (its own pixel's); H = S - P, s = n.H/|H| is the sine of the angle of S above the
//                tangent plane; the horizon on one side is the highest s seen, and what each new highest adds is weighted by 1 up to the distance AO_FALLOFF_START * R and falling linearly to 0 at R (taps outside
//                the radius, on the sky or off the picture are skipped). The sine is taken above a bias (AO_BIAS: surfaces that are curved or finely tessellated,
//                a plane seen at a grazing angle, would otherwise darken themselves);
//   the result   1 - the mean of the four sides' sums, over (1 - AO_BIAS).
// The depth-thickness fade (public technique, our own code): the tap's weight is also multiplied by clamp((AO_THICK_END * R - e) / ((AO_THICK_END - AO_THICK_START) * R), 0, 1)
// where e is how much nearer to the camera the tap's surface is than the centre's (the distance from the eye in a perspective view, the depth difference in metres in an
// orthographic one; e <= 0 for a tap that is behind or level): 1 up to 0.3 R, 0 from 0.6 R. A tap that is faded moves the horizon only by its weight (the horizon
// becomes mix(top, s, weight)), so it does not hide a real occluder behind it.
// A texel on the sky, or whose normal cannot be made (no neighbour on an axis), is 1.

const AO_PI: f32 = 3.14159265358979;
/** The sine of the angle above the tangent plane that does not count as occlusion (about 6 degrees). */
const AO_BIAS: f32 = 0.1;
/** The most the radius reaches, in texels of the half-size texture (64 pixels of the picture). */
const AO_MAX_TEXELS: f32 = 32.0;
const AO_STEPS: i32 = 4;
/** The part of the radius inside which a tap has its full weight; from there to the radius the weight falls linearly to 0 (the quadratic 1 - |H|^2 / R^2 it replaced halved a corner's effect by 0.7 R). */
const AO_FALLOFF_START: f32 = 0.6;
/** The depth-thickness fade: a tap whose surface is nearer to the camera than the centre's by up to AO_THICK_START * R keeps its weight; from there the weight falls linearly to 0 at AO_THICK_END * R (a plate in front of a wall is not the wall's own corner). */
const AO_THICK_START: f32 = 0.3;
const AO_THICK_END: f32 = 0.6;

@group(0) @binding(0) var<uniform> aop: AoParams;
@group(0) @binding(1) var aoDepth: texture_depth_multisampled_2d; // ao.js makes it `texture_depth_2d` for a frame without MSAA
@group(0) @binding(2) var aoFull: texture_2d<f32>;
@group(0) @binding(3) var aoHalf: texture_2d<f32>;

@vertex
fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4f {
  let p = vec2f(f32((vi << 1u) & 2u), f32(vi & 2u)); // (0, 0), (2, 0), (0, 2): one triangle that covers the target
  return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

/** The depth as it is stored: a finite positive number (a NaN or an infinity, a negative number or anything below 2^-30 is the sky, 0). */
fn aoStored(d: f32) -> f32 {
  let b = bitcast<u32>(d);
  return select(d, 0.0, b < 0x30800000u || b >= 0x7f800000u);
}

@fragment
fn fsFull(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let d = textureLoad(aoDepth, vec2i(pos.xy), 0);
  return vec4f(aoStored(d), 0.0, 0.0, 0.0);
}

@fragment
fn fsHalf(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let full = vec2i(aop.size.xy);
  let at = min(vec2i(pos.xy) * 2, full - vec2i(1));
  return vec4f(textureLoad(aoFull, at, 0).x, 0.0, 0.0, 0.0);
}

/** The kernel's result for a texel of depth `d`: its occlusion and its depth. */
fn aoResult(ao: f32, d: f32) -> vec4f {
  return vec4f(ao, d, 0.0, 0.0);
}

fn aoInside(j: vec2i) -> bool {
  return j.x >= 0 && j.y >= 0 && j.x < i32(aop.size.z) && j.y < i32(aop.size.w);
}

/** The position of the pixel 2j at depth `d`. */
fn aoTexelPosition(j: vec2i, d: f32) -> vec3f {
  return aoPosition(aop.invVp, aoNdc(vec2f(j * 2), aop.size.xy), d);
}

/** The shorter of two differences when both are usable, else the one that is. */
fn aoNearer(a: vec3f, aValid: bool, b: vec3f, bValid: bool) -> vec3f {
  if (aValid && bValid) { return select(b, a, dot(a, a) < dot(b, b)); }
  return select(b, a, aValid);
}

/** The order of the 4x4 pattern (a Bayer matrix): each texel of a block has another direction and another step offset. */
fn aoPatternIndex(j: vec2i) -> u32 {
  var bayer = array<u32, 16>(0u, 8u, 2u, 10u, 12u, 4u, 14u, 6u, 3u, 11u, 1u, 9u, 15u, 7u, 13u, 5u);
  return bayer[(u32(j.x) & 3u) + 4u * (u32(j.y) & 3u)];
}

@fragment
fn fsKernel(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let j = vec2i(pos.xy);
  let d0 = textureLoad(aoHalf, j, 0).x;
  if (aoIsSky(d0)) { return aoResult(1.0, 0.0); }
  let p = aoTexelPosition(j, d0);

  // the normal, from the four neighbours
  let jl = j + vec2i(-1, 0);
  let jr = j + vec2i(1, 0);
  let ju = j + vec2i(0, -1);
  let jd = j + vec2i(0, 1);
  var dl = 0.0; var dr = 0.0; var du = 0.0; var dd = 0.0;
  if (aoInside(jl)) { dl = textureLoad(aoHalf, jl, 0).x; }
  if (aoInside(jr)) { dr = textureLoad(aoHalf, jr, 0).x; }
  if (aoInside(ju)) { du = textureLoad(aoHalf, ju, 0).x; }
  if (aoInside(jd)) { dd = textureLoad(aoHalf, jd, 0).x; }
  let lv = !aoIsSky(dl); let rv = !aoIsSky(dr); let uv = !aoIsSky(du); let dv = !aoIsSky(dd);
  if (!(lv || rv) || !(uv || dv)) { return aoResult(1.0, d0); }
  let pl = select(vec3f(0.0), aoTexelPosition(jl, dl), lv);
  let pr = select(vec3f(0.0), aoTexelPosition(jr, dr), rv);
  let pu = select(vec3f(0.0), aoTexelPosition(ju, du), uv);
  let pd = select(vec3f(0.0), aoTexelPosition(jd, dd), dv);
  let right = aoNearer(pr - p, rv, p - pl, lv);
  let down = aoNearer(pd - p, dv, p - pu, uv);
  let nv = cross(down, right);
  let nlen = length(nv);
  if (nlen <= 1e-9 * length(right) * length(down)) { return aoResult(1.0, d0); }
  let n = nv / nlen;

  // the radius in texels: the metres one pixel of the picture covers at this depth (the same depth one pixel to the right), twice for a texel
  let metresPerPixel = length(aoPosition(aop.invVp, aoNdc(vec2f(j * 2) + vec2f(1.0, 0.0), aop.size.xy), d0) - p);
  let radius = aop.look.x;
  let reach = min(radius / (2.0 * max(metresPerPixel, 1e-9)), AO_MAX_TEXELS);
  if (reach < 1.5) { return aoResult(1.0, d0); }

  let index = aoPatternIndex(j);
  let phase0 = (f32(index) + 0.5) / 16.0 * (AO_PI * 0.5);
  let jitter = fract(f32(index) * 0.618034 + 0.25);
  var total = 0.0;
  for (var slice = 0; slice < 2; slice++) {
    let phi = phase0 + f32(slice) * (AO_PI * 0.5);
    let dir = vec2f(cos(phi), sin(phi));
    for (var side = 0; side < 2; side++) {
      let sgn = select(-1.0, 1.0, side == 1);
      var top = 0.0;
      var sum = 0.0;
      for (var k = 0; k < AO_STEPS; k++) {
        let t = (f32(k) + jitter) / f32(AO_STEPS);
        let offset = vec2i(round(dir * (sgn * max(1.0, t * reach))));
        if (offset.x == 0 && offset.y == 0) { continue; }
        let jt = j + offset;
        if (!aoInside(jt)) { continue; }
        let dt = textureLoad(aoHalf, jt, 0).x;
        if (aoIsSky(dt)) { continue; }
        let h = aoTexelPosition(jt, dt) - p;
        let dist2 = dot(h, h);
        if (dist2 >= radius * radius || dist2 < 1e-12) { continue; }
        let s = dot(n, h) * inverseSqrt(dist2) - AO_BIAS;
        if (s > top) {
          let nearer = select(length(p) - length(p + h), (dt - d0) * aop.look.w, aop.look.w > 0.0);
          let thick = clamp((AO_THICK_END * radius - nearer) / ((AO_THICK_END - AO_THICK_START) * radius), 0.0, 1.0);
          sum += (s - top) * thick * clamp((radius - sqrt(dist2)) / ((1.0 - AO_FALLOFF_START) * radius), 0.0, 1.0);
          top = mix(top, s, thick);
        }
      }
      total += sum;
    }
  }
  let ao = 1.0 - total / (4.0 * (1.0 - AO_BIAS));
  return aoResult(clamp(ao, 0.0, 1.0), d0);
}

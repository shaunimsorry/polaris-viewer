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

// The wire edge: Wire mode and the wire overlay of Solid, Lit and Material (view modes design, section 3.7).
// Owner: job J1c. This file is plain WGSL with no dependency (it uses no section of scene.wgsl), so a renderer
// appends it to its own text (`ctx.shaders.edges`) and calls the three functions below; nobody copies them.
//
// The cluster draws are non-indexed: three vertices per triangle, so `vertex_index % 3` is the corner of the
// triangle a vertex is, and the barycentric coordinate of a vertex costs nothing to fetch. Use:
//
//   // vertex stage: one more output, `@location(n) bary: vec3f`
//   o.bary = wireBary(vi);
//   // fragment stage, in uniform control flow (it takes derivatives): 0 inside the triangle, 1 on an edge
//   let e = wireEdge(i.bary, 1.5);                       // 1.5 = the width of a line in pixels
//   let colour = mix(fillOut, wireInk(fillOut), e);      // fillOut: the fill as it will be written to the target
//
// `vi` must be the vertex number inside the draw of the work item (the `vi` that `clusterVertex` takes), not an
// index into the file's index buffer: the file's indices may be shared between triangles, the draw's are not.
//
// Three rules every caller keeps:
//  1. The ink is `wireInk(fillOut)`, the one rule for all renderers: dark ink on a light fill, light ink on a dark
//     one, so the line shows on both. A renderer does not pick an ink of its own (no constant grey).
//  2. The mix happens in output-encoded colour, the values that reach the target, because that is what `wireInk`
//     judges and what the MSAA resolve blends. A renderer that shades in HDR radiance (Lit) mixes AFTER its exposure
//     and output transform, or passes the coverage `e` on to its composite pass and mixes there; it never mixes the
//     ink into radiance (a constant ink would come out black at day exposure and bright at night exposure).
//  3. `bary` is an ordinary perspective-interpolated `vec3f` (no `@interpolate(flat)`, no `centroid`, no `linear`):
//     `wireEdge` takes its derivatives at the pixel centre, and any other interpolation breaks them.

/** The ink: a dark grey over a light fill, a light grey over a dark one. `fillOut` is output-encoded colour (see rule 2). */
fn wireInk(fillOut: vec3f) -> vec3f {
  let luma = dot(fillOut, vec3f(0.2126, 0.7152, 0.0722));
  return vec3f(select(0.04, 0.95, luma <= 0.4));
}

/** The corner of its triangle that vertex `vi` of a cluster draw is: (1,0,0), (0,1,0) or (0,0,1). */
fn wireBary(vi: u32) -> vec3f {
  let k = vi % 3u;
  return vec3f(f32(k == 0u), f32(k == 1u), f32(k == 2u));
}

/**
 * How much of this pixel the edges of its triangle cover, 0 to 1, for lines `widthPx` pixels wide.
 *
 * `bary` is the interpolated `wireBary`. The distance in pixels from the pixel to the side opposite corner i is
 * bary[i] divided by the length of that coordinate's screen gradient (the coordinate changes from 0 on the side to 1
 * at the corner, so its gradient is one over the height of the triangle in pixels, as the screen shows it, whatever
 * the camera distance or the triangle's size). The pixel's coverage by the strip that reaches half the width in from
 * the nearest side is a linear ramp one pixel wide, which anti-aliases the line; the triangle on the other side of a
 * shared edge draws the other half, so a shared edge is `widthPx` wide and a silhouette edge half of it. With 4x MSAA
 * the fragment runs once per pixel and the ramp comes on top of the sample coverage of the silhouette.
 *
 * The fade. A triangle smaller than the line is all line: its two or three edges cover every pixel it reaches, and a field of
 * such triangles (a far road seen from a car, a dense mesh at a distance) comes out solid ink. So the coverage is scaled by the
 * size of the triangle on the screen: its shortest height in pixels (one over the largest gradient length above) over twice the
 * line width, up to 1. A triangle whose shortest height is `2 * widthPx` or more is not changed (the ramp above is exactly as it
 * was); a smaller one fades in proportion, so that a field of triangles that are a fraction of a pixel across draws mostly
 * the fill. The shortest height, not the longest: a sliver (long and thin, as a road is far away) fades like the tiny
 * triangles it is made of. The signature is the same, so every caller keeps working.
 *
 * Must be called in uniform control flow in a fragment shader.
 */
fn wireEdge(bary: vec3f, widthPx: f32) -> f32 {
  let g = sqrt(dpdx(bary) * dpdx(bary) + dpdy(bary) * dpdy(bary));
  let dist = bary / max(g, vec3f(1e-9));
  let nearest = min(dist.x, min(dist.y, dist.z));
  let line = clamp(0.5 * widthPx + 0.5 - nearest, 0.0, 1.0);
  let height = 1.0 / max(max(g.x, max(g.y, g.z)), 1e-9); // the shortest height of the triangle, in pixels
  let fade = clamp(height / (2.0 * widthPx), 0.0, 1.0);
  return line * fade;
}

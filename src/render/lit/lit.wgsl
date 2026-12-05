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

// The main pass of the Lit renderer (view modes design, sections 2.1, 3.3 and 8.3). A shader module is the sections `types`, `frame`, `pool`, `pull`,
// `bindings`, `attrs` and `vertex` of src/core/wgsl/scene.wgsl, then look.wgsl, shading.wgsl, edges.wgsl, shadowlookup.wgsl, material.wgsl, then this
// file. The draws are Flat's: one drawIndirect per raster bucket, instance i is the work item lists[bucket.x + i], 3 * CLUSTER_TRIS vertices each.
//
// The fragment lights the surface with `litRadiance` (shading.wgsl) in physical units, applies the height haze, and writes `toHdr`: the exposed
// radiance clamped to `LOOK_HDR_MAX`, in rgb, and in a the share of that colour that the sky light gives (the composite applies the ambient
// occlusion to that share). Every term is behind its flag in the look's term mask (`litu.look.terms`); a flag is a uniform, so a branch on it
// is uniform control flow and `shadowAt` may sample a shadow map in it.
//
// The normal: where the primitive has NORMAL, the world normal of each vertex (`worldNormal`), interpolated and renormalised per pixel, turned
// to face the viewer on the back of a double-sided face; where it has none, Flat's derivative normal.
//
// The lines that end in `// @wire` are the wire overlay's (the barycentric corner is one more interpolant); the lines that end in `// @tex` are
// the textures' (the texture coordinates and the tangent): the renderer keeps each set in the text of the pipelines that need it and strips the
// lines from the others (see index.js `moduleText`). The wire overlay passes its coverage on to the composite, as edges.wgsl asks (rule 2): in a frame
// with the overlay the alpha of the HDR target is the coverage of the line and not the sky share (the composite mixes the ink into the encoded
// picture after the tone curve; the ambient occlusion is not applied in such a frame, its share is not stored).
//
// The entry points: `fs` (opaque), `fsMask` (the covered samples follow the surface's alpha) and `fsBlend` (premultiplied colour, and the surface's alpha
// in the alpha channel, for the pipeline state `LIT_BLEND` of index.js: the colour is added to what is behind it times one minus alpha, and the
// target's alpha, the sky share, becomes what is behind it times one minus alpha). A bucket state of the materials hook may name any of them.

override DOUBLE: bool = false; // the pipeline of the double-sided bucket (no culling, front faces are the counter-clockwise ones)

@group(2) @binding(0) var<storage, read> lists: array<u32>;
@group(2) @binding(1) var<uniform> bucket: vec4u; // x: first entry of this bucket's list
@group(2) @binding(2) var<uniform> litu: LitUniform;
// Binding 30 is Lit's own (the shadows hook's entries are bindings 3 and up, below it): one bit per material slot, set for a material that has a
// metallicRoughnessTexture. J7c (surfaceOf with textures) removes this stopgap; see `shade`.
@group(2) @binding(30) var<uniform> mrTextured: array<vec4u, 1024>;

/** What `surfaceOf` (material.wgsl) is given for a fragment. The fields that are not filled in are zero. */
struct SurfaceIn {
  rel: vec3f,       // camera-relative world position
  n: vec3f,         // the unit shading normal, facing the viewer
  base: vec3f,      // base colour factor of the material (or the node's colour)
  metallic: f32,
  roughness: f32,
  emissive: vec3f,  // emissive factor, display-referred (1 is white at any exposure)
  front: bool,      // the front of the face is seen
  material: u32,    // the material's slot in the materials table (`// @tex`)
  uv0: vec2f,       // TEXCOORD_0 and TEXCOORD_1 (`// @tex`)
  uv1: vec2f,
  tangent: vec4f,   // TANGENT in world space, w the handedness (`// @tex`)
}

/** What `surfaceOf` returns. */
struct Surface {
  base: vec3f,
  metallic: f32,
  roughness: f32,
  emissive: vec3f,
  n: vec3f,         // the unit shading normal (a normal map changes it)
  occlusion: f32,   // 1 open: scales the sky light
  alpha: f32,       // for a masked material: the coverage `fsMask` gives the multisampled pass
}

struct VOut {
  @builtin(position) pos: vec4f,
  @location(0) rel: vec3f,
  @location(1) @interpolate(flat) colour: vec4f,     // base colour, metallic
  @location(2) @interpolate(flat) emissive: vec4f,   // emissive, roughness
  @location(3) @interpolate(perspective, centroid) wn: vec3f,   // the world normal of the vertex; zero when the primitive has no NORMAL; at the centroid, so that an MSAA edge pixel is not extrapolated (`rel` and `bary` stay at the pixel centre: edges.wgsl rule 3)
  @location(4) bary: vec3f,   // @wire
  @location(5) @interpolate(flat) material: u32,   // the material's slot (`SurfaceIn.material`, and the stopgap of `mrTextured`)
  @location(6) uv: vec4f,   // @tex
  @location(7) tangent: vec4f,   // @tex
}

@vertex
fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let wi = lists[bucket.x + ii];
  let cv = clusterVertex(wi, vi);
  var o: VOut;
  o.bary = wireBary(vi);   // @wire
  o.material = 0u;
  o.uv = vec4f(0.0);   // @tex
  o.tangent = vec4f(0.0);   // @tex
  if (!cv.ok) {
    o.pos = vec4f(2.0, 2.0, 2.0, 1.0); // outside the clip volume: the triangle is dropped
    o.rel = vec3f(0.0);
    o.colour = vec4f(0.0);
    o.emissive = vec4f(0.0);
    o.wn = vec3f(0.0);
    return o;
  }
  o.pos = frame.vp * vec4f(cv.rel, 1.0);
  o.rel = cv.rel;
  let item = items[work[wi].y];
  let m = materials[item.material];
  o.colour = vec4f(cv.colour, m.mrac.x);
  o.emissive = vec4f(m.emissive, m.mrac.y);
  o.wn = vec3f(0.0); // no NORMAL: nothing is fetched, the fragment lights it with Flat's normal
  let p = prims[cv.prim];
  let nd = nodes[cv.node];
  let row = attrRow(p, SEM_NORMAL, 0u);
  if (row != NO_ROW) {
    o.wn = worldNormal(nd, fetchAttrRow(p, row, cv.vertex).xyz);
    // the double-sided bucket takes counter-clockwise for the front, so the front of a mirrored node (clockwise on the screen) reads as the back
    // there: the normal is turned here, and `front_facing` in `fs` then turns it back where it is the back
    if (DOUBLE && (nd.flags & NODE_MIRRORED) != 0u) { o.wn = -o.wn; }
  }
  o.material = item.material;
  o.uv = vec4f(fetchUv(p, 0u, cv.vertex), fetchUv(p, 1u, cv.vertex));   // @tex
  let tl = fetchTangent(p, cv.vertex);   // @tex
  let tw = vec3f(dot(nd.r0.xyz, tl.xyz), dot(nd.r1.xyz, tl.xyz), dot(nd.r2.xyz, tl.xyz));   // @tex
  let tlen = length(tw);   // @tex
  let mirrored = dot(nd.r0.xyz, cross(nd.r1.xyz, nd.r2.xyz)) < 0.0;   // @tex
  o.tangent = vec4f(select(vec3f(0.0), tw / max(tlen, 1e-20), tlen > 0.0), select(tl.w, -tl.w, mirrored));   // @tex
  return o;
}

/** What `shade` gives: the colour for the HDR target, and the alpha of the surface (for the coverage of a masked material). */
struct Shaded {
  colour: vec4f,
  alpha: f32,
}

/**
 * The light the ground sends back up (the look's `bounce`, in `horizon.w`: the ground's albedo, 0 = off): the sky light of a surface, so the ambient occlusion
 * darkens it and a shadow never touches it. The ground is lit by the sun (its elevation's sine, the horizontal illuminance) and by the sky, and sends
 * `bounce` of that on to the surfaces that face down, `(1 - n.y) / 2` of it (the opposite half of the sky's `(1 + n.y) / 2`: a wall gets half, a face that
 * looks up none, exactly: `n.y` is 1 there). Up is +Y: the scene's up axis, which every axis preset names and none of them turns. The diffuse weight is
 * the one `litRadiance` gives its sky light (one minus the specular lobe's albedo, times the diffuse colour), so the BRDF term gates it the same way; it
 * goes with the sky ambient term.
 */
fn groundBounce(l: Look, n: vec3f, v: vec3f, base: vec3f, metallic: f32, roughness: f32, sunVisible: f32) -> vec3f {
  let rho = l.horizon.w;
  if (!(rho > 0.0) || !lookTerm(l, TERM_SKY_AMBIENT)) { return vec3f(0.0); }
  let below = max(0.5 - 0.5 * n.y, 0.0);
  let incident = vec3f(l.sun.w * max(l.sun.y, 0.0)) + l.sky.w * l.sky.xyz;
  var diffuse = base;
  if (lookTerm(l, TERM_BRDF)) {
    let r = clamp(roughness, SHADING_MIN_ROUGHNESS, 1.0);
    let nv = max(dot(n, v), 1e-4);
    let f0 = mix(vec3f(DIELECTRIC_F0), base, metallic);
    diffuse = (vec3f(1.0) - envBrdfApprox(f0, r, nv)) * base * (1.0 - metallic);
  }
  return diffuse * DIFFUSE_NORM * (rho * below) * incident;
}

fn shade(i: VOut, front: bool) -> Shaded {
  let look = litu.look;
  let ndc = ndcOf(i.pos.xy, litu.view.size.xy);
  let ray = fragmentRay(litu.view, i.rel, ndc);
  // Flat's normal (the derivatives are taken in uniform control flow, so always): what a primitive without NORMAL is lit with
  var n = cross(dpdx(i.rel), dpdy(i.rel));
  let len = length(n);
  if (len > 0.0) { n = n / len; } else { n = vec3f(0.0, 1.0, 0.0); }
  if (dot(n, ray.dir) > 0.0) { n = -n; }
  let len2 = dot(i.wn, i.wn);
  if (len2 > 1e-12) { // the stored normal, interpolated, a unit vector again, turned to face the viewer on the back of a double-sided face
    n = i.wn * inverseSqrt(len2);
    if (!front) { n = -n; }
  }
  var si: SurfaceIn;
  si.rel = i.rel;
  si.n = n;
  si.base = i.colour.rgb;
  si.metallic = i.colour.a;
  // Until J7c reads the metallicRoughnessTexture, a material that has one is shown with metallic 0 (and its roughness factor): the factor of
  // such a file is usually 1 (the glTF default) and the texture is what says where the metal is, so the factor alone would show dark metal.
  if ((mrTextured[i.material >> 7u][(i.material >> 5u) & 3u] & (1u << (i.material & 31u))) != 0u) { si.metallic = 0.0; }
  si.roughness = i.emissive.a;
  si.emissive = i.emissive.rgb;
  si.front = front;
  si.material = i.material;
  si.uv0 = i.uv.xy;   // @tex
  si.uv1 = i.uv.zw;   // @tex
  si.tangent = i.tangent;   // @tex
  let s = surfaceOf(si);
  let ex = max(look.exposure.x, 1e-12);
  // the distance along the ray is needed by the haze and by the shadow cascades only
  var dist = 0.0;
  if (lookTerm(look, TERM_HAZE) || lookTerm(look, TERM_SHADOWS)) { dist = fragmentDistance(litu.view, i.rel, ndc, i.pos.z, ray); }
  var sunVisible = 1.0;
  if (lookTerm(look, TERM_SHADOWS)) { sunVisible = shadowAt(i.rel, s.n, dist); }
  let lit = litRadiance(look, s.n, -ray.dir, s.base, s.metallic, s.roughness, sunVisible);
  let bounce = groundBounce(look, s.n, -ray.dir, s.base, s.metallic, s.roughness, sunVisible);
  let sky = (lit.sky + bounce) * s.occlusion; // the ground's light is part of the sky share (the alpha below), so AO darkens it and the shadows do not
  var radiance = lit.radiance - lit.sky + sky + s.emissive / ex; // emissive is display-referred: this value times the exposure is the emissive factor
  var skyShare = sky;
  if (lookTerm(look, TERM_HAZE)) {
    let eyeHeight = litu.view.eye.y + ray.origin.y;
    let t = exp(-hazeOpticalDepth(look.haze, eyeHeight, ray.dir.y, dist));
    radiance = radiance * t + hazeLight(litu.sky, look.sun.xyz, ray.dir) * (1.0 - t);
    skyShare = skyShare * t;
  }
  let rgb = toHdr(radiance, ex);
  var a = clamp(luminanceOf(skyShare) / max(luminanceOf(radiance), 1e-12), 0.0, 1.0);
  let e = wireEdge(i.bary, litu.view.size.z);   // @wire: in uniform control flow, like every line of the overlay
  if (lookTerm(look, TERM_WIRE)) { a = e; }   // @wire: the alpha of a frame with the overlay is the line's coverage (see the top of this file)
  var o: Shaded;
  o.colour = vec4f(rgb, a);
  o.alpha = s.alpha;
  return o;
}

@fragment
fn fs(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  return shade(i, front).colour;
}

/** The entry point of the blended buckets: premultiplied colour, the surface's alpha as the blend factor (see the top of this file). */
@fragment
fn fsBlend(i: VOut, @builtin(front_facing) front: bool) -> @location(0) vec4f {
  let s = shade(i, front);
  return vec4f(s.colour.rgb * s.alpha, s.alpha);
}

struct MaskOut {
  @location(0) colour: vec4f,
  @builtin(sample_mask) mask: u32,
}

/** The entry point of the masked buckets: the covered samples of a pixel follow the surface's alpha (a 4 x 4 ordered dither over four samples), which hardware alpha-to-coverage could not do here: the colour's alpha is the sky share. */
@fragment
fn fsMask(i: VOut, @builtin(front_facing) front: bool) -> MaskOut {
  let s = shade(i, front);
  let px = vec2u(i.pos.xy) & vec2u(3u);
  var bayer = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
  let dither = (bayer[px.y * 4u + px.x] + 0.5) / 16.0;
  let covered = u32(clamp(s.alpha * 4.0 + dither, 0.0, 4.0));
  var o: MaskOut;
  o.colour = s.colour;
  o.mask = (1u << covered) - 1u;
  return o;
}

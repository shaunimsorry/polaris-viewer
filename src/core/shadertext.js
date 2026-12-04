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

// Shader text helpers. src/core/wgsl/scene.wgsl is cut into named sections by the
// "// #section" lines; a shader module is the plain join of the sections it needs (no build
// step). The `pool` section is generated: the geometry pool pages as storage bindings.

import { isBroken } from './testhooks.js';

/** The text between "// #section name" and the next section line. */
export function section(text, name) {
  // A checkout that turns line ends into CR LF (a Windows git setting) must not break the section lines.
  if (!isBroken('shader-crlf-not-handled')) text = text.replace(/\r\n/g, '\n');
  const marker = `// #section ${name}\n`;
  const at = text.indexOf(marker);
  if (at < 0) throw new Error(`scene.wgsl has no section "${name}"`);
  const from = at + marker.length;
  const next = text.indexOf('\n// #section ', from);
  const body = text.slice(from, next < 0 ? text.length : next + 1);
  return name === 'shade' && isBroken('pin-shade-text-changed') ? `${body} ` : body; // planted break: one space more in the shade section (the pinned text hashes)
}

/** The pool pages as storage bindings 0..pages-1 and `poolWord(page, i)`. */
export function poolSection(pages) {
  let s = '';
  for (let i = 0; i < pages; i++) s += `@group(0) @binding(${i}) var<storage, read> pool${i}: array<u32>;\n`;
  s += 'fn poolWord(page: u32, i: u32) -> u32 {\n  switch page {\n';
  for (let i = 0; i < pages; i++) s += `    case ${i}u: { return pool${i}[i]; }\n`;
  s += '    default: { return 0u; }\n  }\n}\n';
  return s;
}

/** Join sections of scene.wgsl (and `extra`, the shader's own text) into one module. */
export function composeShader(sceneText, names, { pages = 1, extra = '' } = {}) {
  const parts = names.map((n) => (n === 'pool' ? poolSection(pages) : section(sceneText, n)));
  return `${parts.join('\n')}\n${extra}`;
}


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

// A tiny sample of module text for the test that checks src/core/ for browser code
// (tests/reader.js). `sample()` returns a clean module; with the planted break
// `core-touches-browser` it returns one that calls a browser service, so the test
// can prove its scanner would notice. Nothing in the viewer uses this module.

import { isBroken } from './testhooks.js';

export function sample() {
  const lines = [
    'export async function readRange(source, offset, length) {',
    '  return source.read(offset, length);',
    '}',
  ];
  // Spelled in two pieces so that a plain text search for the name does not land here.
  if (isBroken('core-touches-browser')) lines.splice(1, 0, '  const extra = await fet' + 'ch(String(source));');
  return lines.join('\n');
}

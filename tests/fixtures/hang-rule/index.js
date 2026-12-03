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

// Fixture for `helper.py selfcheck`, run with a 1 s rule timeout. Must be a HARNESS error that
// names the hung test, and the second test must NOT run on top of the hung one.
export default ['./index.js'];

import { isBroken } from '../../../src/core/testhooks.js';

export const tests = [
  {
    name: 'fixture: hangs forever',
    break: 'fixture-b',
    rule: () => new Promise(() => {}),
  },
  {
    name: 'fixture: after the hang',
    break: 'fixture-c',
    rule: async () => { if (isBroken('fixture-c')) throw new Error('planted break'); },
  },
];

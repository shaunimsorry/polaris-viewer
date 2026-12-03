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

import { isBroken } from '../../../src/core/testhooks.js';

// Fixture for `helper.py selfcheck`. Must be REFUSED ("uncaught"): the only (so the last) test
// is otherwise fine, but leaves a rejected promise that nobody handles.
export default ['./index.js'];

export const tests = [
  {
    name: 'fixture: leaves a rejection floating',
    break: 'fixture-b',
    rule: async () => {
      if (isBroken('fixture-b')) throw new Error('planted break');
      Promise.reject(new Error('floating rejection'));
    },
  },
];

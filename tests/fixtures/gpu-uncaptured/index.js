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

// Fixture for `helper.py selfcheck`. Must be REFUSED ("GPU uncaptured"): the rule makes an
// invalid GPU object outside any error scope. The rule itself never notices.
export default ['./index.js'];

export const tests = [
  {
    name: 'fixture: uncaptured GPU error',
    break: 'fixture-b',
    rule: async (ctx) => {
      const { device } = await ctx.gpu();
      device.createBuffer({ size: 16, usage: 0 }); // invalid usage: validation error
      if (isBroken('fixture-b')) throw new Error('planted break');
    },
  },
];

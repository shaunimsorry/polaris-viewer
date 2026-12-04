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

// The tabs of the right panel (Info and Look): the button of the tab shown has `aria-selected="true"`, the others "false", and
// only the panel of the tab shown is visible. The roles and the links between a tab and its panel (`aria-controls`,
// `aria-labelledby`) are in index.html.

import { isBroken } from '../core/testhooks.js';

/**
 * @param {{ name: string, button: HTMLElement, panel: HTMLElement }[]} tabs the first one is shown at the start
 * @param {{ onChange?(name: string): void }} [o]
 * @returns {{ show(name: string): void, selected(): string }}
 */
export function wireTabs(tabs, { onChange = () => {} } = {}) {
  let current = tabs[0].name;
  const sync = (announce = true) => {
    for (const t of tabs) {
      const on = t.name === current;
      // planted break: the pressed state of a toggle button is set, which a tab does not have, and a screen reader hears no selected tab
      t.button.setAttribute(isBroken('tabs-pressed-not-selected') ? 'aria-pressed' : 'aria-selected', String(on));
      t.panel.hidden = !on;
    }
    if (announce) onChange(current);
  };
  for (const t of tabs) t.button.addEventListener('click', () => { current = t.name; sync(); });
  sync(false);
  return {
    show(name) { if (tabs.some((t) => t.name === name)) { current = name; sync(); } },
    selected: () => current,
  };
}

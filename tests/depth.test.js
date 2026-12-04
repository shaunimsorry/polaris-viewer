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

// Depth precision: reversed-Z with an infinite far plane resolves a 20 mm step at 1 km.

import { makeFrame, openBytes, readPixels, pixel } from './lib/engine.js';
import { stepScene } from './lib/synth.js';

const deg = Math.PI / 180;

/**
 * The centre patch of a picture looking straight down from 1 km: it must show the plate (green), not the
 * ground (red). Anything else (the sky, when nothing was drawn) is neither.
 */
async function centreIsPlate(ctx, plateFirst) {
  const env = await makeFrame(ctx, { width: 128, height: 128 });
  try {
    await openBytes(env.frame, stepScene({ step: 0.02, size: 800, plateFirst }).bytes);
    env.frame.camera.setView({ target: [0, 0, 0], distance: 1000, azimuth: 0.3, elevation: 89 * deg });
    env.frame.renderFrame();
    const pic = await readPixels(env.device, env.target.texture, 128, 128);
    let green = 0;
    let red = 0;
    for (let y = 40; y < 88; y++) {
      for (let x = 40; x < 88; x++) {
        const [r, g, b] = pixel(pic, 128, x, y);
        if (g > r && g > b) green++;
        else if (r > g) red++;
      }
    }
    return { green, red };
  } finally { env.done(); }
}

export const tests = [
  {
    name: 'depth: a plate 20 mm above the ground is in front of it at 1 km, whichever is drawn first',
    break: 'depth-not-reversed',
    rule: async (ctx) => {
      for (const plateFirst of [false, true]) {
        const { green, red } = await centreIsPlate(ctx, plateFirst);
        ctx.eq(green, 48 * 48, `plateFirst=${plateFirst}: centre pixels that show the plate`);
        ctx.eq(red, 0, `plateFirst=${plateFirst}: ${red} centre pixels show the ground through the plate (${green} show the plate)`);
      }
    },
  },
];

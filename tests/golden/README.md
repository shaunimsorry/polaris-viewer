# Pinned pictures of the Flat view

`tests/pin.test.js` draws five committed scenes (`scenes/*.glb`) from fixed cameras, 256 x 144,
Flat mode, default look, occlusion on and off (20 pictures), and compares **every byte** with the
pictures stored for the GPU it runs on: `<adapter key>/*.rgba.gz` (raw RGBA, gzipped). The key is the
adapter's vendor and architecture (`nvidia-blackwell`, `amd-rdna-2`). `manifest.json` holds the
SHA-256 of the scene files, of the shader text that decides Flat's pixels (the `shade` section, the
`outputTransform` function, the `Frame` struct, `flat.wgsl`) and each stored set with its adapter,
Chrome version and date.

A GPU with no stored set **fails** the test ("no golden for this GPU"); it never skips.

## When the pin test fails

Re-record from the tag `flat-pin-2`, on the machine where the test failed:

1. Make a worktree of the tag `flat-pin-2` (outside the repository's own folders).
2. In it: `python -I tools/golden.py record --out <scratch folder> --note "<why>"`
   (for the other adapter add `--chrome-arg=--use-adapter-luid=<high>,<low>`).
3. `python -I tools/golden.py compare <scratch folder>/<key> tests/golden/<key>`

- **Equal** to the stored set: the tag still draws the stored picture, so **our code changed the
  picture**. Fix the code. Do not touch the stored files.
- **Not equal**: the driver or the browser changed the picture. Record again into `tests/golden`
  (no `--out`) with `--note` saying what changed and why; the manifest keeps the date. Commit the new
  set alone, never together with a code change.

A text hash that fails is always our code (the tag's text is the pinned text): fix the code, or, if the
change of Flat's shader is wanted, say so in the commit and re-record every set with `--write-text`. Each change of Flat's shader text gets the next tag (`flat-pin-3`, ...); the newest tag is the pinned text.

To run the pin test on another adapter of a machine: `python -I tools/golden.py test --chrome-arg=--use-adapter-luid=<high>,<low>`.

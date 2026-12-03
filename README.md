# Polaris

Polaris is a GLB / glTF 2.0 viewer for large 3D scenes, built from scratch on the browser's WebGPU with no outside libraries. It is plain JavaScript modules with no build step, made to open big scenes quickly and keep them smooth to move through. Work in progress.

## Run it

1. Double-click `start-polaris.cmd`.
2. A small server starts on your own computer and Chrome (or else Edge, or else your default browser) opens on the viewer. The window prints the address, for example `http://127.0.0.1:8080/`. Close the window to stop.
3. Open a GLB: drag it onto the page, use the file picker on the page, or drag the `.glb` file onto `start-polaris.cmd` itself.

The server listens on `127.0.0.1` only, so no other machine can reach it. It uses port 8080, or the next free port if that one is taken. It serves only the viewer pages and the `src/` folder, plus the one GLB you dragged onto the script.

Options (give them to `start-polaris.cmd` after the name, or to `tools/helper.py serve`):

- `--browser chrome`, `--browser edge` or `--browser default` chooses the browser. The default is Chrome, else Edge, else your default browser.
- `--port 9000` starts at another port. `--no-open` prints the address and opens no browser.

Opening `index.html` straight from a folder does not work, because browsers do not let a page loaded from a file load its own modules. The page tells you so and points to `start-polaris.cmd`.

## Requirements

- Windows.
- Python 3 (from python.org; tick "Add python.exe to PATH" in the installer). Nothing else is installed or downloaded, and Python's standard library is all that is used.
- A browser with WebGPU: current Chrome or Edge, with an up-to-date graphics driver.

If Python is missing, `start-polaris.cmd` says so and waits for a key.

## Tests

```
python -I tools/helper.py test
python -I tools/selfcheck.py
```

`test` runs every test in `tests/` in a headless, throw-away Chrome and exits 0 only when all pass. Every test has a planted break that must make it fail. `selfcheck` proves that each guard of the test harness matters by switching it off and showing that a false pass appears; it exits 0 when every guard is proven.

## Licence

Apache License 2.0. See `LICENSE` and `NOTICE`.

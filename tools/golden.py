# Copyright 2026 Shaun Ansari
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Records and compares the pinned pictures of the Flat view (tests/golden/).

Windows only. Python standard library only. Always run it isolated:

    python -I tools/golden.py record  [--root DIR] [--out DIR] [--note TEXT] [--write-text]
                                      [--chrome PATH] [--chrome-arg ARG ...] [--timeout S]
    python -I tools/golden.py scenes  [--root DIR] [--chrome PATH]
    python -I tools/golden.py compare DIR_A DIR_B
    python -I tools/golden.py test    [--filter TEXT] [--chrome PATH] [--chrome-arg ARG ...]

`record` serves src/ and tests/ of --root (default: this repository) on 127.0.0.1, opens
tests/golden/record.html in headless Chrome, which draws every picture on the adapter it gets
and sends the raw rgba bytes back. The files are written, gzipped with a fixed header so the
same pixels always make the same bytes, to <out>/<adapter key>/ (default out:
<root>/tests/golden), and the adapter's entry in <out>/manifest.json is updated. The shader text
hashes and the scene file hashes are written when the manifest has none yet, or with
--write-text; otherwise a difference is reported as a warning and the exit code is 1.

--chrome-arg passes one more switch to Chrome, for example --chrome-arg=--use-adapter-luid=0,104122
to draw on another adapter of the machine. `scenes` writes the five scene files again (they are
committed; do this only to make new ones). `compare` says whether two golden folders hold the same
bytes: the scene files, every picture file, the hashes and the adapter entries (not the date or note).
`test` runs the test suite of tools/helper.py unchanged, but with the extra Chrome switches added, so the
pin test can be run on another adapter of the machine (default filter: "pin:").

Chrome runs inside a job object and is stopped only through it (tools/helper.py does the work).

Exit codes: 0 done / equal; 1 not equal or a warning; 2 could not run.
"""

import argparse
import datetime
import gzip
import hashlib
import json
import os
import pathlib
import secrets
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import helper  # noqa: E402

ROOT = HERE.parent
EXIT_OK, EXIT_DIFF, EXIT_ERROR = 0, 1, 2
DEFAULT_TIMEOUT_S = 120.0
GOLDEN = ('tests', 'golden')
FORMAT = 1


class PageBrowser(helper.Browser):
    """The helper's headless Chrome, with the switches the caller asks for added."""

    def __init__(self, exe, work, extra=()):
        super().__init__(exe, work, headless=True)
        self.extra = list(extra)

    def start(self, url):
        args = [
            self.exe, f'--user-data-dir={os.path.join(self.work.path, "profile")}',
            '--no-first-run', '--no-default-browser-check',
            '--disable-extensions', '--disable-component-update', '--disable-background-networking',
            '--disable-sync', '--mute-audio',
            '--disable-background-timer-throttling', '--disable-renderer-backgrounding',
            '--disable-backgrounding-occluded-windows',
            '--window-size=1280,800', '--headless=new',
        ] + self.extra + [url]
        try:
            self.proc = helper.spawn(args, self.work.job, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        except OSError as e:
            raise helper.HarnessError(f'could not start the browser: {e}')


def run_page(root, mode, routes, args):
    """Serve `root`, open record.html?mode=... and wait until a route sets `done` or `failed`.

    routes: {'/path': fn(body, query) -> None}. Returns (error text or None).
    """
    token = secrets.token_hex(16)
    done, lock = threading.Event(), threading.Lock()
    state = {'failed': None}

    def wrap(fn):
        def route(body, query, headers):
            if headers.get('X-Golden-Token', '') != token:
                return 403, b'{}'
            with lock:
                fn(body, query)
            return 200, b'{}'
        return route

    def on_failed(body, query):
        state['failed'] = body.decode('utf-8', 'replace')[:2000]
        done.set()

    def on_done(body, query):
        if '/done' in routes:
            routes['/done'](body, query)
        done.set()

    posts = {path: wrap(fn) for path, fn in routes.items() if path != '/done'}
    posts['/done'] = wrap(on_done)
    posts['/failed'] = wrap(on_failed)
    helper.sweep()
    work = helper.Workdir()
    server = None
    error = None
    try:
        server, port = helper.serve_root(str(root), posts)
        browser = PageBrowser(helper.find_chrome(args.chrome), work, args.chrome_arg)
        try:
            browser.start(f'http://127.0.0.1:{port}/tests/golden/record.html?mode={mode}&token={token}')
            deadline = time.perf_counter() + args.timeout
            while not done.wait(0.05):
                if time.perf_counter() > deadline:
                    error = f'timed out after {args.timeout:g} s'
                    break
                if not browser.alive():
                    if not done.wait(0.3):
                        error = f'Chrome exited (code {browser.proc.returncode}) before the page reported'
                    break
        finally:
            browser.stop()
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        work.remove()
        work.close()
    if error is None and state['failed']:
        error = 'the page failed: ' + state['failed']
    return error


def write_json(path, value):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(json.dumps(value, indent=2, sort_keys=True) + '\n')


def gz(raw):
    """gzip with a fixed header (no time, no name): the same pixels always make the same bytes."""
    return gzip.compress(raw, compresslevel=9, mtime=0)


# ---------------------------------------------------------------------- scenes

def cmd_scenes(args):
    root = pathlib.Path(args.root).resolve()
    target = root.joinpath(*GOLDEN, 'scenes')
    target.mkdir(parents=True, exist_ok=True)
    scenes = {}

    def on_scene(body, query):
        name = query.get('name', [''])[0]
        if not name.replace('-', '').isalnum():
            raise ValueError('bad scene name')
        scenes[name] = body

    error = run_page(root, 'scenes', {'/scene': on_scene}, args)
    if error:
        helper.say(f'ERROR: {error}')
        return EXIT_ERROR
    for name, body in sorted(scenes.items()):
        (target / f'{name}.glb').write_bytes(body)
        helper.say(f'wrote {name}.glb ({len(body)} bytes, sha256 {hashlib.sha256(body).hexdigest()[:12]})')
    return EXIT_OK


# --------------------------------------------------------------------- record

def cmd_record(args):
    root = pathlib.Path(args.root).resolve()
    out = pathlib.Path(args.out).resolve() if args.out else root.joinpath(*GOLDEN)
    pictures = {}
    result = {}

    def on_picture(body, query):
        pictures[query['id'][0]] = body

    def on_done(body, query):
        result.update(json.loads(body.decode('utf-8')))

    error = run_page(root, 'pictures', {'/picture': on_picture, '/done': on_done}, args)
    if error:
        helper.say(f'ERROR: {error}')
        return EXIT_ERROR
    width, height = result['size']
    for pid, raw in pictures.items():
        if len(raw) != width * height * 4:
            helper.say(f'ERROR: picture {pid} has {len(raw)} bytes, expected {width * height * 4}')
            return EXIT_ERROR
    if sorted(pictures) != sorted(result['pictures']):
        helper.say('ERROR: the pictures received are not the pictures announced')
        return EXIT_ERROR
    key = result['key']
    folder = out / key
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob('*.rgba.gz'):
        if old.name[:-len('.rgba.gz')] not in pictures:
            old.unlink()
    for pid, raw in sorted(pictures.items()):
        (folder / f'{pid}.rgba.gz').write_bytes(gz(raw))

    manifest_path = out / 'manifest.json'
    status = EXIT_OK
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    else:
        manifest = {'format': FORMAT, 'size': result['size'], 'msaa': result['msaa'], 'frames': result['frames'],
                    'text': result['text'], 'scenes': result['scenes'], 'sets': {}}
        args.write_text = True
    for field in ('text', 'scenes'):
        if manifest.get(field) != result[field]:
            if args.write_text:
                manifest[field] = result[field]
            else:
                helper.warn(f'the {field} hashes of the recorded tree differ from the manifest (use --write-text to replace them)')
                status = EXIT_DIFF
    for field in ('size', 'msaa', 'frames'):
        if manifest.get(field) != result[field]:
            helper.warn(f'{field} differs from the manifest: {result[field]} against {manifest.get(field)}')
            status = EXIT_DIFF
    manifest['sets'][key] = {
        'adapter': result['adapter'], 'chrome': result['chrome'], 'recorded': datetime.date.today().isoformat(),
        'note': args.note, 'pictures': result['pictures'],
    }
    write_json(manifest_path, manifest)
    total = sum(p.stat().st_size for p in folder.glob('*.rgba.gz'))
    helper.say(f'recorded {len(pictures)} pictures for "{key}" ({result["adapter"]["description"] or "no description"}, Chrome {result["chrome"]})')
    helper.say(f'  {folder} ({total} bytes stored)')
    return status


# --------------------------------------------------------------------- compare

def read_tree(folder):
    """{relative path: bytes} of every file under `folder`."""
    folder = pathlib.Path(folder)
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob('*')) if p.is_file()}


def cmd_compare(args):
    a, b = read_tree(args.a), read_tree(args.b)
    problems = []
    for path in sorted(set(a) | set(b)):
        if path == 'manifest.json':
            continue
        if path not in a or path not in b:
            problems.append(f'only in {"B" if path in b else "A"}: {path}')
        elif a[path] != b[path]:
            problems.append(f'bytes differ: {path}')
    ma = json.loads(a['manifest.json']) if 'manifest.json' in a else {}
    mb = json.loads(b['manifest.json']) if 'manifest.json' in b else {}
    for field in ('format', 'size', 'msaa', 'frames', 'text', 'scenes'):
        if ma.get(field) != mb.get(field):
            problems.append(f'manifest field differs: {field}')
    for key in sorted(set(ma.get('sets', {})) | set(mb.get('sets', {}))):
        sa, sb = ma.get('sets', {}).get(key), mb.get('sets', {}).get(key)
        if sa is None or sb is None:
            problems.append(f'manifest set only on one side: {key}')
            continue
        for field in ('adapter', 'chrome', 'pictures'):
            if sa.get(field) != sb.get(field):
                problems.append(f'manifest set {key} differs: {field}')
    files = [p for p in a if p != 'manifest.json']
    if problems:
        for p in problems:
            helper.say(p)
        helper.say(f'NOT EQUAL ({len(problems)} differences)')
        return EXIT_DIFF
    helper.say(f'EQUAL: {len(files)} files byte for byte, manifest hashes and adapter entries the same')
    return EXIT_OK


def cmd_test(args):
    extra = list(args.chrome_arg)
    helper.Browser = lambda exe, work, headless=True: PageBrowser(exe, work, extra)
    argv = ['test', '--filter', args.filter]
    if args.chrome:
        argv += ['--chrome', args.chrome]
    return helper.main(argv)


def build_parser():
    parser = argparse.ArgumentParser(prog='golden.py', description='Record and compare the pinned pictures.')
    sub = parser.add_subparsers(dest='cmd', required=True)

    def common(p):
        p.add_argument('--root', default=str(ROOT), help='the tree whose src/ and tests/ are served (default: this repository)')
        p.add_argument('--chrome', default=None, help='path to chrome.exe')
        p.add_argument('--chrome-arg', action='append', default=[], help='one more switch for Chrome (repeatable)')
        p.add_argument('--timeout', type=float, default=DEFAULT_TIMEOUT_S, help='seconds to wait for the page')

    p = sub.add_parser('record', help='draw the pictures and store them under the adapter key')
    common(p)
    p.add_argument('--out', default=None, help='the golden folder to write (default: <root>/tests/golden)')
    p.add_argument('--note', default='', help='why this set was recorded (kept in the manifest)')
    p.add_argument('--write-text', action='store_true', help='replace the manifest text and scene hashes with these')
    p = sub.add_parser('scenes', help='write the scene files again')
    common(p)
    p = sub.add_parser('test', help='run the tests of tools/helper.py on an adapter chosen with --chrome-arg')
    common(p)
    p.add_argument('--filter', default='pin:', help='run only tests whose name contains this text')
    p = sub.add_parser('compare', help='are two golden folders byte-equal?')
    p.add_argument('a')
    p.add_argument('b')
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        return {'record': cmd_record, 'scenes': cmd_scenes, 'compare': cmd_compare, 'test': cmd_test}[args.cmd](args)
    except helper.HarnessError as e:
        helper.say(f'ERROR: {e}')
        return EXIT_ERROR
    except KeyboardInterrupt:
        helper.say('interrupted')
        return EXIT_ERROR


if __name__ == '__main__':
    sys.exit(main())

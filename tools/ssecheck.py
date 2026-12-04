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

"""Check the watched-file routes of `helper.py serve`: /file, /file-stat and /events (Server-Sent Events).

    python -I tools/ssecheck.py

The page test runner serves no such routes (they belong to `serve`), so the check lives here, in Python,
and runs the real server in this process on 127.0.0.1. It does the work of the viewer's side: it
replaces the served file the way an editor does (write a temporary file, rename it over the file) and listens,
reads ranges of the file the way the viewer does, and asks with other Host headers than the server's own.

Every rule runs normally and then once with a defect planted in the server through the environment
(helper.SSE_BREAK_VAR); the rule must pass normally and must fail with the defect, or the check says
`CANNOT FAIL`. Exit 0 when every rule is proven, 1 when not.
"""

import contextlib
import http.client
import importlib.util
import json
import os
import pathlib
import socket
import sys
import tempfile
import threading
import time

TOOLS = pathlib.Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('polaris_helper', TOOLS / 'helper.py')
helper = importlib.util.module_from_spec(spec)
sys.modules['polaris_helper'] = helper
spec.loader.exec_module(helper)

EVENT_WAIT_S = 1.0  # the helper looks every 0.1 s; a second is generous
QUIET_S = 1.0


class Failure(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Failure(why)


@contextlib.contextmanager
def planted(name):
    old = os.environ.get(helper.SSE_BREAK_VAR)
    if name:
        os.environ[helper.SSE_BREAK_VAR] = name
    else:
        os.environ.pop(helper.SSE_BREAK_VAR, None)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(helper.SSE_BREAK_VAR, None)
        else:
            os.environ[helper.SSE_BREAK_VAR] = old


@contextlib.contextmanager
def served(with_file=True, first_size=100):
    """The `serve` server on a file in a temporary folder. Yields (server, port, replace)."""
    with tempfile.TemporaryDirectory(prefix='polaris-ssecheck-') as tmp:
        target = os.path.join(tmp, 'live.glb')
        with open(target, 'wb') as f:
            f.write(b'a' * first_size)
        counter = [0]

        def replace(size, fill=b'b'):
            """Write a temporary file and rename it over the served file: what an editor that saves safely does."""
            counter[0] += 1
            part = os.path.join(tmp, f'part{counter[0]}.tmp')
            with open(part, 'wb') as f:
                f.write(fill * size)
            os.replace(part, target)

        server, port = helper.start_serve(helper.ROOT, target if with_file else None, 0)
        try:
            yield server, port, replace
        finally:
            server.shutdown()
            server.server_close()


class Events:
    """A client of /events: reads the stream line by line in a thread and keeps the events."""

    def __init__(self, port):
        self.conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        self.conn.request('GET', '/events')
        self.resp = self.conn.getresponse()
        self.events = []
        self.cond = threading.Condition()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        name, data = None, []
        try:
            while True:
                line = self.resp.fp.readline()
                if not line:
                    return
                line = line.decode('utf-8').rstrip('\r\n')
                if line == '':
                    if name is not None:
                        with self.cond:
                            self.events.append((time.time(), name, json.loads('\n'.join(data)) if data else None))
                            self.cond.notify_all()
                    name, data = None, []
                elif line.startswith('event:'):
                    name = line[6:].strip()
                elif line.startswith('data:'):
                    data.append(line[5:].strip())
        except (OSError, ValueError):
            return

    def wait_for(self, name, timeout, after=0):
        """The first event called `name` after the first `after` events, or None."""
        end = time.time() + timeout
        with self.cond:
            while True:
                found = [e for e in self.events[after:] if e[1] == name]
                if found:
                    return found[0]
                left = end - time.time()
                if left <= 0:
                    return None
                self.cond.wait(left)

    def close(self):
        try:
            self.conn.close()
        except OSError:
            pass


def get_json(port, path):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        c.request('GET', path)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def ask(port, method, path, headers=None):
    """One request. Returns (status, response headers as a dict with lower-case names, body). The Host header is the connection's own unless `headers` has one."""
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        c.request(method, path, headers=headers or {})
        r = c.getresponse()
        body = r.read() if method != 'HEAD' else b''
        return r.status, {k.lower(): v for k, v in r.getheaders()}, body
    finally:
        c.close()


# ------------------------------------------------------------------ the rules

def rule_stat_follows_the_file():
    with served() as (server, port, replace):
        status, body = get_json(port, '/file-stat')
        need(status == 200, f'/file-stat answered {status}')
        first = json.loads(body)
        need(first['size'] == 100, f'the size of the served file is 100, /file-stat says {first}')
        replace(250)
        time.sleep(0.4)
        second = json.loads(get_json(port, '/file-stat')[1])
        need(second['size'] == 250, f'after the file was replaced /file-stat says {second}')
        need(second['mtimeUs'] != first['mtimeUs'], 'the modification time did not change')
        need(isinstance(second['mtimeUs'], int), 'the time must be an exact integer (microseconds)')


def rule_change_is_pushed_quickly():
    with served() as (server, port, replace):
        ev = Events(port)
        try:
            need(ev.wait_for('hello', 2.0) is not None, 'no hello event on connecting')
            t0 = time.time()
            replace(321)
            got = ev.wait_for('change', EVENT_WAIT_S)
            need(got is not None, f'no change event within {EVENT_WAIT_S} s of the file being replaced')
            late = got[0] - t0
            need(late < 0.5, f'the change event took {late:.3f} s')
            need(got[2]['size'] == 321, f'the event says {got[2]}')
            need(got[2]['prevAt'] <= got[2]['seenAt'], 'the time of the last look at the old file is after the change was seen')
        finally:
            ev.close()


def rule_nothing_pushed_when_nothing_changed():
    with served() as (server, port, replace):
        ev = Events(port)
        try:
            need(ev.wait_for('hello', 2.0) is not None, 'no hello event on connecting')
            need(ev.wait_for('change', QUIET_S) is None, 'a change event arrived although the file did not change')
            replace(400)
            need(ev.wait_for('change', EVENT_WAIT_S) is not None, 'no change event after a real change')
            need(ev.wait_for('change', QUIET_S, after=len(ev.events)) is None, 'a second event for one change')
        finally:
            ev.close()


def rule_every_client_hears_and_a_burst_ends_on_the_last_version():
    with served() as (server, port, replace):
        a, b = Events(port), Events(port)
        try:
            need(a.wait_for('hello', 2.0) and b.wait_for('hello', 2.0), 'no hello')
            for size in (500, 600, 700, 800):
                replace(size)
                time.sleep(0.03)
            time.sleep(0.6)
            for name, client in (('first', a), ('second', b)):
                changes = [e for e in client.events if e[1] == 'change']
                need(changes, f'the {name} client heard nothing')
                need(changes[-1][2]['size'] == 800, f'the {name} client\'s last event says {changes[-1][2]}, not the last version')
        finally:
            a.close()
            b.close()


def rule_loopback_only_and_no_events_without_a_file():
    with served() as (server, port, replace):
        need(server.server_address[0] == '127.0.0.1', f'listening on {server.server_address[0]}')
    with served(with_file=False) as (server, port, replace):
        status, _ = get_json(port, '/events')
        need(status in (403, 404), f'/events answered {status} although no file is served')


def rule_a_gone_client_and_a_stop_do_not_hang_the_server():
    with served() as (server, port, replace):
        ev = Events(port)
        need(ev.wait_for('hello', 2.0) is not None, 'no hello event on connecting')
        ev.close()
        gone = Events(port)
        need(gone.wait_for('hello', 2.0) is not None, 'a new client could not connect after another went away')
        replace(222)
        need(gone.wait_for('change', EVENT_WAIT_S) is not None, 'no change event for the client that stayed')
        t0 = time.time()
        server.shutdown()
        server.server_close()
        need(time.time() - t0 < 3.0, 'stopping the server with a client connected took too long')
        gone.close()
        try:
            socket.create_connection(('127.0.0.1', port), timeout=0.5).close()
            answers = True
        except OSError:
            answers = False
        need(not answers, 'the port still answers after the server was stopped')


def rule_a_same_size_save_between_two_range_reads_is_caught():
    with served() as (server, port, replace):
        status, head, _ = ask(port, 'HEAD', '/file')
        need(status == 200, f'HEAD /file answered {status}')
        etag = head.get('etag')
        need(etag and not etag.startswith('W/'), f'the file needs a strong ETag, the answer has {etag!r}')
        need(head.get('accept-ranges') == 'bytes', 'the file must be offered in ranges')
        status, h1, body = ask(port, 'GET', '/file', {'Range': 'bytes=0-9', 'If-Range': etag})
        need(status == 206 and body == b'a' * 10 and h1.get('etag') == etag, f'the first range read: {status} {h1.get("content-range")} {body[:12]!r}')
        replace(100, b'c')  # the same size, other bytes: a recolour
        status, h2, body = ask(port, 'GET', '/file', {'Range': 'bytes=10-19', 'If-Range': etag})  # at once: no wait for the watch thread
        need(status == 200, f'a range read of a replaced file with the old ETag in If-Range must get the whole file (200), got {status}')
        need(h2.get('etag') != etag, 'the new version has the old ETag')
        need(body == b'c' * 100, 'the body is not the whole new file')
        status, h3, body = ask(port, 'GET', '/file', {'Range': 'bytes=10-19', 'If-Range': h2['etag']})
        need(status == 206 and body == b'c' * 10, f'a range read with the new ETag: {status}')
        status, _, _ = ask(port, 'GET', '/file', {'Range': 'bytes=500-600', 'If-Range': h2['etag']})
        need(status == 416, f'a range past the end answered {status}')


def rule_the_etag_is_the_open_files_own():
    with served() as (server, port, replace):
        seen = set()
        for size in (100, 100, 150, 150):
            replace(size, b'x' if len(seen) % 2 else b'y')
            etags = {ask(port, 'GET', '/file', {'Range': 'bytes=0-0'})[1]['etag'], ask(port, 'HEAD', '/file')[1]['etag']}
            need(len(etags) == 1, f'a range read and HEAD of one version gave two ETags: {etags}')
            seen |= etags
        need(len(seen) == 4, f'four saves should give four ETags, got {len(seen)}')


def rule_file_stat_is_the_file_now_not_the_watch_threads_last_look():
    with served() as (server, port, replace):
        last = json.loads(get_json(port, '/file-stat')[1])
        for size in (110, 120, 130, 140, 150):
            replace(size)
            now = json.loads(get_json(port, '/file-stat')[1])  # at once: the watch thread looks every 0.1 s
            need(now['size'] == size and now['mtimeUs'] != last['mtimeUs'], f'right after a save of {size} bytes /file-stat says {now}')
            last = now


def rule_a_rename_onto_the_file_works_while_it_is_read():
    with served(first_size=48 * 1024 * 1024) as (server, port, replace):
        sock = socket.create_connection(('127.0.0.1', port), timeout=10)
        try:
            sock.sendall(f'GET /file HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n'.encode('ascii'))
            got = b''
            while len(got) < 64 * 1024:
                part = sock.recv(64 * 1024)
                need(part, 'the server closed the connection before sending the file')
                got += part
            time.sleep(0.3)  # the client reads no more: the server is stuck in the middle of the file, with it open
            try:
                replace(200)
            except OSError as e:
                raise Failure(f'saving over the file (write a temporary file, rename it onto the file) failed while it was being read: {e}')
            status, head, _ = ask(port, 'HEAD', '/file')
            need(head.get('content-length') == '200', f'the replaced file is not the one served now: {head.get("content-length")}')
        finally:
            sock.close()


def rule_a_file_saved_in_the_middle_of_an_answer_is_never_sent_torn():
    size = 24 * 1024 * 1024
    with served(first_size=size) as (server, port, replace):
        sock = socket.create_connection(('127.0.0.1', port), timeout=10)
        try:
            sock.sendall(f'GET /file HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n'.encode('ascii'))
            got = b''
            while len(got) < 64 * 1024:
                part = sock.recv(64 * 1024)
                need(part, 'the server closed the connection before sending the file')
                got += part
            time.sleep(0.3)
            replace(size, b'z')  # the same size, other bytes, while the answer is half sent
            while True:
                try:
                    part = sock.recv(1 << 20)
                except OSError:
                    break
                if not part:
                    break
                got += part
        finally:
            sock.close()
        body = got.split(b'\r\n\r\n', 1)[1]
        need(b'z' not in body, 'bytes of the new version were sent in an answer that began with the old one')
        need(len(body) < size, 'the whole body arrived although the file was replaced in the middle of it')


def rule_only_requests_that_name_this_server_are_answered():
    with served() as (server, port, replace):
        good = (f'127.0.0.1:{port}', f'localhost:{port}', f'LocalHost:{port}')
        bad = ('evil.example', f'evil.example:{port}', f'127.0.0.1:{port + 1}', 'localhost', f'127.0.0.1.evil.example:{port}', '')
        routes = (('GET', '/file-stat'), ('HEAD', '/file'), ('GET', '/'))
        for host in good:
            for method, path in routes:
                status = ask(port, method, path, {'Host': host})[0]
                need(status == 200, f'{method} {path} with Host {host!r} answered {status}')
        for host in bad:
            for method, path in routes + (('GET', '/events'),):
                status = ask(port, method, path, {'Host': host})[0]
                need(status == 403, f'{method} {path} with Host {host!r} answered {status}, not 403')


def rule_a_file_that_cannot_be_opened_in_the_middle_of_an_answer_is_a_changed_piece():
    size = 24 * 1024 * 1024
    with served(first_size=size) as (server, port, replace):
        escaped = []

        def handle_error(request, client_address):  # what the owner's console would print
            exc = sys.exc_info()[1]
            if not isinstance(exc, (ConnectionError, TimeoutError)):
                escaped.append(f'{type(exc).__name__}: {exc}')

        server.handle_error = handle_error
        sock = socket.create_connection(('127.0.0.1', port), timeout=10)
        try:
            sock.sendall(f'GET /file HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n'.encode('ascii'))
            got = b''
            while len(got) < 64 * 1024:
                part = sock.recv(64 * 1024)
                need(part, 'the server closed the connection before sending the file')
                got += part
            time.sleep(0.3)  # the server is stuck in the middle of the first piece
            os.remove(server.watch.path)  # an editor that saves by deleting the file and then renaming the new one in: for a moment there is no file
            while True:
                try:
                    part = sock.recv(1 << 20)
                except OSError:
                    break
                if not part:
                    break
                got += part
        finally:
            sock.close()
        time.sleep(0.3)
        body = got.split(b'\r\n\r\n', 1)[1]
        need(len(body) < size, 'the whole body arrived although the file was deleted in the middle of it')
        need(not escaped, f'the handler ended with an error the owner would see in the console: {escaped}')


def rule_the_bare_host_is_accepted_at_port_80():
    with served() as (server, port, replace):
        need(helper._allowed_hosts(80) >= {'127.0.0.1', 'localhost', '127.0.0.1:80', 'localhost:80'}, f'at port 80 the allowed hosts are {sorted(helper._allowed_hosts(80))}')
        need(not (helper._allowed_hosts(8080) & {'127.0.0.1', 'localhost'}), f'at port 8080 a Host without a port must be refused: {sorted(helper._allowed_hosts(8080))}')
        # the real handler, as it would answer when listening on port 80 (the test server cannot be sure to bind it)
        listening = server.server_address
        server.server_address = ('127.0.0.1', 80)
        try:
            for host in ('127.0.0.1', 'localhost', 'LocalHost'):
                status = ask(port, 'GET', '/file-stat', {'Host': host})[0]
                need(status == 200, f'GET /file-stat with Host {host!r} at port 80 answered {status}')
            for host in (f'127.0.0.1:{port}', 'evil.example', '127.0.0.1.evil.example'):
                status = ask(port, 'GET', '/file-stat', {'Host': host})[0]
                need(status == 403, f'GET /file-stat with Host {host!r} at port 80 answered {status}, not 403')
        finally:
            server.server_address = listening
        status = ask(port, 'GET', '/file-stat', {'Host': '127.0.0.1'})[0]
        need(status == 403, f'a Host without a port at port {port} answered {status}, not 403')


RULES = [
    ('stat follows the file', rule_stat_follows_the_file, 'stat-frozen'),
    ('a change is pushed within half a second', rule_change_is_pushed_quickly, 'no-push'),
    ('nothing is pushed when nothing changed, and one event per change', rule_nothing_pushed_when_nothing_changed, 'push-unchanged'),
    ('every client hears, and a burst ends on the last version', rule_every_client_hears_and_a_burst_ends_on_the_last_version, 'no-push'),
    ('loopback only, and no events without a file', rule_loopback_only_and_no_events_without_a_file, None),
    ('a gone client and a stop do not hang the server', rule_a_gone_client_and_a_stop_do_not_hang_the_server, 'no-push'),
    ('a same-size save between two range reads is caught (If-Range)', rule_a_same_size_save_between_two_range_reads_is_caught, 'helper-range-ignores-if-range'),
    ('the ETag is the open file\'s own: one per version, the same for HEAD and a range', rule_the_etag_is_the_open_files_own, None),
    ('/file-stat is the file now, not the watch thread\'s last look', rule_file_stat_is_the_file_now_not_the_watch_threads_last_look, 'helper-stat-snapshot'),
    ('a rename onto the file works while the file is being read', rule_a_rename_onto_the_file_works_while_it_is_read, 'helper-open-blocks-rename'),
    ('a file saved in the middle of an answer is never sent torn', rule_a_file_saved_in_the_middle_of_an_answer_is_never_sent_torn, 'helper-piece-unchecked'),
    ('only requests that name this server in Host are answered', rule_only_requests_that_name_this_server_are_answered, 'helper-host-unchecked'),
    ('a file that cannot be opened in the middle of an answer is a changed piece, not a traceback', rule_a_file_that_cannot_be_opened_in_the_middle_of_an_answer_is_a_changed_piece, 'helper-open-error-escapes'),
    ('a Host without a port is accepted when the port is 80, and only then', rule_the_bare_host_is_accepted_at_port_80, 'helper-host-port80-refused'),
]


def attempt(fn, brk):
    with planted(brk):
        try:
            fn()
            return None
        except Failure as e:
            return str(e)
        except Exception as e:  # noqa: BLE001 - anything else is a failure of the rule too
            return f'{type(e).__name__}: {e}'


def main():
    problems = 0
    for name, fn, brk in RULES:
        normal = attempt(fn, None)
        if normal is not None:
            print(f'FAIL  {name}: {normal}')
            problems += 1
            continue
        if brk is None:
            print(f'ok    {name}  (no defect to plant)')
            continue
        broken = attempt(fn, brk)
        if broken is None:
            print(f'CANNOT FAIL  {name}: it passed with "{brk}" planted')
            problems += 1
        else:
            print(f'ok    {name}  (fails with "{brk}": {broken[:70]})')
    print(f'ssecheck: {len(RULES)} rules, {problems} problem(s)')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())

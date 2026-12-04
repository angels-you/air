# SPDX-License-Identifier: AGPL-3.0-only
"""The analysis process. Essentia holds the GIL for seconds at a time, so
the analysis cannot share a process with the HTTP server: /ready would
stop answering while a track is analyzed. One child process imports
essentia, loads the models once and then analyzes file after file; the
server talks to it over a pipe, kills it on the deadline and starts a
new one."""
import multiprocessing
import threading


def main(conn, models_dir, only, enabled):
    """The child: load once, then answer every path sent over the pipe."""
    try:
        import essentia
        import essentia.standard as es

        import analyze
        import mtg

        models = None
        if enabled:
            models = mtg.Models(models_dir, only)
            models.load(es)
        conn.send({'version': essentia.__version__, 'models': models.describe() if models is not None else None})
    except Exception as exc:  # the server reports why it is not ready
        conn.send({'error': str(exc)[:300]})
        return

    while True:
        try:
            path = conn.recv()
        except EOFError:
            return
        try:
            conn.send(('ok', analyze.analyze(path, models)))
        except analyze.TooShort as exc:
            conn.send(('error', 422, 'too_short', str(exc)))
        except ValueError as exc:
            conn.send(('error', 422, 'invalid_audio', str(exc)[:200]))
        except Exception as exc:
            conn.send(('error', 500, 'analysis_failed', str(exc)[:200]))


class Failed(Exception):
    """An analysis that ended with an error: http status, code, message."""

    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class Worker:
    """One analysis process and the pipe to it."""

    def __init__(self, models_dir, only, enabled):
        self.args = (models_dir, only, enabled)
        self.lock = threading.Lock()
        self.proc = self.conn = None
        self.info = {'error': 'starting'}

    def start(self):
        """Starts the child and waits until its models are loaded."""
        ctx = multiprocessing.get_context('spawn')
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=main, args=(child, *self.args), daemon=True)
        self.proc.start()
        child.close()
        try:
            self.info = self.conn.recv()
        except EOFError:
            self.info = {'error': 'the analysis process died while loading (out of memory?)'}

    def stop(self):
        if self.proc is not None and self.proc.is_alive():
            self.proc.kill()
            self.proc.join()

    def analyze(self, path, timeout):
        """The answer for one decoded file, or Failed."""
        with self.lock:
            if self.proc is None or not self.proc.is_alive():
                self.start()
                if 'error' in self.info:
                    raise Failed(503, 'not_ready', self.info['error'])
            try:
                self.conn.send(path)
                if not self.conn.poll(timeout):
                    # the only way to stop native code: kill, the next call restarts
                    self.stop()
                    raise Failed(504, 'timeout', 'Analysis exceeded deadline')
                answer = self.conn.recv()
            except (EOFError, OSError):
                self.stop()
                raise Failed(500, 'analysis_failed', 'the analysis process died (out of memory?)')
            if answer[0] == 'error':
                raise Failed(*answer[1:])
            return answer[1]

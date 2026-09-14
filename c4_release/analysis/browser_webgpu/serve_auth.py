#!/usr/bin/env python3
"""serve_auth.py — password-protected static server for the WebGPU doom page.

Serves ./web behind HTTP Basic Auth so the tailscale-serve endpoint
(https://<machine>/webgpu.html) requires a password even inside the tailnet.

Usage:
    python3 serve_auth.py [port]          # defaults to 8931
    C4_SERVE_USER / C4_SERVE_PASS env     # override credentials
"""
import base64
import hashlib
import os
import secrets
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

USER = os.environ.get("C4_SERVE_USER", "doom")
PASS = os.environ.get("C4_SERVE_PASS") or secrets.token_urlsafe(12)
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8931

# constant-time compare of the digest of both sides
EXPECT = hashlib.sha256(f"{USER}:{PASS}".encode()).hexdigest()


class AuthHandler(SimpleHTTPRequestHandler):
    def _authorized(self) -> bool:
        hdr = self.headers.get("Authorization", "")
        if not hdr.startswith("Basic "):
            return False
        try:
            got = base64.b64decode(hdr[6:]).decode("utf-8", "replace")
        except Exception:
            return False
        return secrets.compare_digest(
            hashlib.sha256(got.encode()).hexdigest(), EXPECT)

    def do_GET(self):
        if not self._authorized():
            self.send_response(401)
            self.send_header("WWW-Authenticate",
                             'Basic realm="c4-vm webgpu", charset="UTF-8"')
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"password required\n")
            return
        super().do_GET()

    def end_headers(self):
        # do not leak server version; keep it simple
        super().end_headers()

    def log_message(self, fmt, *args):
        pass  # quiet; auth attempts visible via 401s in tailscale serve logs if needed


if __name__ == "__main__":
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), "web"))
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), AuthHandler)
    print(f"serving ./web on 127.0.0.1:{PORT}  user={USER!r} pass={PASS!r}",
          flush=True)
    srv.serve_forever()

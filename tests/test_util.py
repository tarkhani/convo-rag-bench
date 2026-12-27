"""HTTP helper."""


def test_post_json_retries_then_explains(monkeypatch):
    import json, threading, socket
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from ragzoo import util
    monkeypatch.setattr("time.sleep", lambda s: None)
    hits = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            hits.append(1)
            self.rfile.read(int(self.headers["Content-Length"]))
            code, body = (503, b"busy") if len(hits) == 1 else (200, json.dumps({"ok": 1}).encode())
            self.send_response(code); self.end_headers(); self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    assert util.post_json(f"http://127.0.0.1:{srv.server_port}/x", {"a": 1}) == {"ok": 1} and len(hits) == 2
    srv.shutdown()
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]   # held, not listening
    import pytest
    with pytest.raises(RuntimeError, match="connection refused"):
        util.post_json(f"http://127.0.0.1:{port}/x", {})
    s.close()

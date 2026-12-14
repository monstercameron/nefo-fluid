"""A local static server for the repo plus a dump sink for flip/dump_driver.js.

    py -3 flip/dump_server.py [--port 8853]

GET serves the repository root (so /webgpu/tank3d_flip.html and /flip/dump_driver.js load from one origin).
POST /dump/<name> takes [u32 header length][JSON header][float32 arrays] and writes
runs/debug/flip/dumps/<name>.json (header) and <name>.bin (arrays). Binds 127.0.0.1 only.
"""
import argparse
import json
import re
import struct
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "debug" / "flip" / "dumps"


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, fmt, *args):   # quiet: only dumps are logged
        pass

    def do_POST(self):
        m = re.fullmatch(r"/dump/([A-Za-z0-9_.-]+)", self.path)
        if not m:
            self.send_error(404)
            return
        body = self.rfile.read(int(self.headers["Content-Length"]))
        (hlen,) = struct.unpack_from("<I", body, 0)
        header = json.loads(body[4:4 + hlen].decode())
        data = body[4 + hlen:]
        want = 4 * sum(n for _, n in header["arrays"])
        if len(data) != want:
            self.send_error(400, f"{len(data)} bytes of arrays, header says {want}")
            return
        OUT.mkdir(parents=True, exist_ok=True)
        name = m.group(1)
        (OUT / f"{name}.json").write_text(json.dumps(header), newline="\n")
        (OUT / f"{name}.bin").write_bytes(data)
        print(f"dump {name}: {len(data) / 1e6:.2f} MB", flush=True)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8853)
    a = ap.parse_args()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), partial(Handler, directory=str(ROOT)))
    print(f"serving {ROOT.name} on 127.0.0.1:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()

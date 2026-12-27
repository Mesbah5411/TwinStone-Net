"""Kidney box checker. Runs only on this computer (no internet needed).
Start it with 1_check_boxes.bat, or:  python label_tool.py
Each save writes labels/<split>/<image>.txt and ticks the image off in review.json."""
import json
import sys
import threading
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from common import HERE, load_review, read_boxes, read_gray, write_boxes

SPLITS = ("train", "val", "test", "check")
START = "#check" if "check" in sys.argv else ""
PORT = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8765
IMAGES = {f"{s}/{p.stem}": p for s in SPLITS for p in sorted((HERE / "images" / s).glob("*.jpg"))}
LOCK = threading.Lock()


def item(key):
    split, stem = key.split("/")
    h, w = read_gray(IMAGES[key]).shape
    saved, draft = HERE / "labels" / split / f"{stem}.txt", HERE / "drafts" / split / f"{stem}.txt"
    checked = key in load_review() and saved.exists()
    src = saved if checked else draft
    return dict(w=w, h=h, checked=checked, boxes=read_boxes(src, w, h) if src.exists() else [])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, body, kind="application/json", code=200):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        return self.headers.get("Host", "") in (f"127.0.0.1:{PORT}", f"localhost:{PORT}")

    def do_GET(self):
        if not self.local():
            return self.reply({"error": "local only"}, code=403)
        if self.path == "/":
            return self.reply((HERE / "label_tool.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/list":
            done = load_review()
            return self.reply([dict(key=k, checked=k in done) for k in IMAGES])
        kind, _, key = self.path[1:].partition("/")
        if key in IMAGES and kind == "image":
            return self.reply(IMAGES[key].read_bytes(), "image/jpeg")
        if key in IMAGES and kind == "item":
            return self.reply(item(key))
        self.reply({"error": "not found"}, code=404)

    def do_POST(self):
        key = self.path.removeprefix("/save/")
        if not self.local() or self.headers.get("Content-Type") != "application/json" or key not in IMAGES:
            return self.reply({"error": "refused"}, code=403)
        boxes = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["boxes"]
        split, stem = key.split("/")
        h, w = read_gray(IMAGES[key]).shape
        clean = []
        for a, b, c, d in boxes:
            a, c = sorted((min(max(float(a), 0), w), min(max(float(c), 0), w)))
            b, d = sorted((min(max(float(b), 0), h), min(max(float(d), 0), h)))
            if c - a >= 3 and d - b >= 3:
                clean.append([a, b, c, d])
        with LOCK:
            write_boxes(HERE / "labels" / split / f"{stem}.txt", clean, w, h)
            done = load_review()
            done[key] = dict(boxes=len(clean), saved=datetime.now().isoformat(timespec="seconds"))
            tmp = HERE / "review.json.tmp"
            tmp.write_text(json.dumps(done, indent=0))
            tmp.replace(HERE / "review.json")
        self.reply(dict(ok=True, boxes=len(clean)))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"Kidney box checker: http://127.0.0.1:{PORT}   (close this window to stop)")
    if "--no-browser" not in sys.argv:
        webbrowser.open(f"http://127.0.0.1:{PORT}/{START}")
    server.serve_forever()

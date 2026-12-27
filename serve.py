"""Open the leaf app on this computer, or on a phone on the same Wi-Fi.

    python serve.py            this computer only
    python serve.py --phone    also phones on the same Wi-Fi (shows the address to type)

Only the files inside `web` are served.
"""
import argparse
import functools
import http.server
import socket
import threading
import webbrowser
from pathlib import Path

WEB = Path(__file__).resolve().parent / "web"


class Files(http.server.SimpleHTTPRequestHandler):
    # Windows sometimes lists the wrong types, and browsers refuse the app then
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript", ".mjs": "text/javascript",
                      ".wasm": "application/wasm", ".webmanifest": "application/manifest+json"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, *args):
        pass


def wifi_address():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))      # reserved test address: nothing is sent, it only picks the network card
            return s.getsockname()[0]
        except OSError:
            return None


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phone", action="store_true")
    p.add_argument("--port", type=int, default=8058)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    server = http.server.ThreadingHTTPServer(("0.0.0.0" if a.phone else "127.0.0.1", a.port), functools.partial(Files, directory=str(WEB)))
    print(f"This computer: http://localhost:{a.port}")
    if a.phone:
        ip = wifi_address()
        print(f"Phone on the same Wi-Fi: http://{ip}:{a.port}" if ip else "No Wi-Fi address found.")
        print("If Windows asks, allow access on private networks.")
    print("Press Ctrl+C to stop.")
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [f"http://localhost:{a.port}"]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

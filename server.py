"""
TF-IDF Search Engine — Flask Web Server
Serves the frontend and exposes JSON API endpoints.
"""

import os
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs, unquote_plus
from engine import SearchEngine



# Bootstrap the engine
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
STATIC_DIR = os.path.join(BASE_DIR, "static")

engine = SearchEngine(DATASET_DIR)
engine.build_index()
print(f"[engine] Index built. "
      f"{len(engine.raw_docs)} documents | "
      f"{len(engine.idf_scores)} unique terms")


#  HTTP Handler
class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        # Suppress default noisy logging
        print(f"  {self.address_string()} → {fmt % args}")

    def send_json(self, data: dict, status: int = 200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: str):
        ext = os.path.splitext(path)[1]
        content_types = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css",
            ".js": "application/javascript",
            ".ico": "image/x-icon",
        }
        content_type = content_types.get(ext, "application/octet-stream")
        try:
            with open(path, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except FileNotFoundError:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"404 Not Found")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        #  API: search
        if path == "/api/search":
            params = parse_qs(parsed.query)
            query = unquote_plus(params.get("q", [""])[0])
            result = engine.search(query)
            self.send_json(result)

        #  API: index stats
        elif path == "/api/stats":
            self.send_json(engine.get_index_stats())

        # Frontend: serve index.html for root
        elif path == "/" or path == "/index.html":
            self.send_file(os.path.join(STATIC_DIR, "index.html"))

        #  Static files
        else:
            file_path = os.path.join(STATIC_DIR, path.lstrip("/"))
            if os.path.isfile(file_path):
                self.send_file(file_path)
            else:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"404 Not Found")

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")
        self.end_headers()


# Entry point
if __name__ == "__main__":
    PORT = 8080
    server = HTTPServer(("0.0.0.0", PORT), Handler)
    print(f"\n🔍 Search Engine running at http://localhost:{PORT}\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[server] Shutting down.")
        server.server_close()

import http.server
import socketserver
from pathlib import Path
import os
import mimetypes

# Ensure correct MIME types for ONNX + external data
mimetypes.add_type("application/octet-stream", ".onnx")
mimetypes.add_type("application/octet-stream", ".data")

PORT = 8000
DIST_DIR = Path(__file__).parent / "dist"

# Serve from dist/
os.chdir(DIST_DIR)

class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self):
        # This is a bit of a "brute force" way to ensure the header is sent
        super().end_headers()

    def guess_type(self, path):
        # Get the standard guess first
        mime_type = super().guess_type(path)
        
        # List of extensions that need UTF-8 encoding
        utf8_extensions = {'.html', '.js', '.css', '.json', '.svg'}
        extension = Path(path).suffix.lower()

        if extension in utf8_extensions:
            return f"{mime_type}; charset=utf-8"
        
        return mime_type

with socketserver.TCPServer(("0.0.0.0", PORT), Handler) as httpd:
    print(f"Serving dist/ at http://0.0.0.0:{PORT}")
    httpd.serve_forever()

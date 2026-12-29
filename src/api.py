"""REST API using only the standard library http.server.

Run:  python3 -m src.api
Then: GET  /health
      GET  /documents
      POST /ask   {"question": "What is negative marking in JKPSI?"}
"""
import json
from http.server import BaseHTTPRequestHandler, HTTPServer

from .qa import DocumentQA

qa = DocumentQA.from_sample_data()


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "documents": len(qa.documents),
                             "chunks": len(qa.chunks)})
        elif self.path == "/documents":
            self._send(200, {"documents": qa.list_documents()})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/ask":
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self._send(400, {"error": "invalid JSON"})
            return
        question = (data.get("question") or "").strip()
        if not question:
            self._send(400, {"error": "question is required"})
            return
        self._send(200, qa.ask(question))

    def log_message(self, *args):  # keep console quiet
        pass


if __name__ == "__main__":
    print("Document QA API on http://localhost:8000")
    HTTPServer(("localhost", 8000), Handler).serve_forever()

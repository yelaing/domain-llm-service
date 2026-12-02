# -*- coding: utf-8 -*-
"""抓包：打印 AgentScope 实际发过来的 HTTP 请求，然后回一个 OpenAI 形状的响应。"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.stdout.reconfigure(encoding="utf-8")

CAPTURED = []


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b""
        print("\n" + "=" * 70)
        print("PATH:", self.path)
        print("HEADERS:")
        for k, v in self.headers.items():
            print(f"   {k}: {v}")
        print(f"BODY ({len(raw)} bytes):")
        try:
            print(json.dumps(json.loads(raw.decode("utf-8")), ensure_ascii=False, indent=1)[:2000])
        except Exception:
            print(repr(raw[:800]))
        print("=" * 70, flush=True)

        resp = {
            "id": "chatcmpl-fake", "object": "chat.completion", "created": 0,
            "model": "qwen2.5-1.5b-cs",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "你好"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
        body = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        body = b'{"status":"ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print(f"capture server on {port}", flush=True)
    HTTPServer(("0.0.0.0", port), H).serve_forever()

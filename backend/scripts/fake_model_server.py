from __future__ import annotations

import argparse
import json
import socket
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


ANSWER = (
    "Good question! Light from the Sun hits molecules in the air, and shorter blue "
    "wavelengths scatter much more than red ones, so blue light reaches your eyes "
    "from every direction of the sky."
)
KEYWORDS = ("notfound", "error500", "empty", "stall", "hang", "fail", "slow")
 
 
def pick_mode(body: dict) -> str:
    messages = body.get("messages") or []
    last_user = next((m for m in reversed(messages) if m.get("role") == "user"), {})
    content = last_user.get("content", "")
    if isinstance(content, list):
        content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    text = str(content).lower()
    return next((word for word in KEYWORDS if word in text), "normal")
 
 
def chunk(delta: dict, finish: str | None = None) -> bytes:
    data = {
        "id": "chatcmpl-fake",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "fake-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(data)}\n\n".encode()
 
 
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # chunked encoding, so a dropped connection is detectable
 
    def log_message(self, fmt: str, *args: object) -> None:
        print(f"[fake-model] {self.address_string()} {fmt % args}", flush=True)
 
    def send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
 
    def write_chunk(self, data: bytes) -> None:
        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()
 
    def do_GET(self) -> None:
        if self.path.rstrip("/").endswith("/models"):
            self.send_json(200, {"object": "list", "data": [{"id": "fake-model"}]})
        else:
            self.send_json(200, {"status": "ok"})
 
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if not self.path.rstrip("/").endswith("/chat/completions"):
            return self.send_json(404, {"error": {"message": "Unknown path"}})
 
        mode = pick_mode(body)
        print(f"[fake-model] mode={mode} stream={bool(body.get('stream'))}", flush=True)
 
        if mode == "notfound":
            return self.send_json(
                404,
                {"error": {"message": "The model does not exist.", "code": "model_not_found"}},
            )
        if mode == "error500":
            return self.send_json(500, {"error": {"message": "Simulated server error"}})
 
        words = [] if mode == "empty" else [w + " " for w in ANSWER.split()]
 
        if not body.get("stream"):
            if mode == "hang":
                time.sleep(300)
            return self.send_json(
                200,
                {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "fake-model",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "".join(words)},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )
 
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            self.write_chunk(chunk({"role": "assistant", "content": ""}))
            if mode == "hang":
                time.sleep(300)
            for index, word in enumerate(words):
                if index == 6 and mode == "stall":
                    time.sleep(300)
                if index == 6 and mode == "fail":
                    # Drop the connection mid-stream without finishing the response.
                    self.connection.shutdown(socket.SHUT_RDWR)
                    self.close_connection = True
                    return
                self.write_chunk(chunk({"content": word}))
                time.sleep(1.0 if mode == "slow" else 0.05)
            self.write_chunk(chunk({}, finish="stop"))
            self.write_chunk(b"data: [DONE]\n\n")
            self.write_chunk(b"")  # zero-length chunk ends the response
        except (BrokenPipeError, ConnectionResetError):
            print("[fake-model] client disconnected", flush=True)
 
 
def main() -> None:
    parser = argparse.ArgumentParser(description="Fake model server for failure testing")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9000)
    args = parser.parse_args()
    print(f"[fake-model] listening on http://{args.host}:{args.port}/v1", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
 
 
if __name__ == "__main__":
    main()

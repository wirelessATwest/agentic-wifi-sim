import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from agentic_wifi_sim import llm_orchestrator as llm
from agentic_wifi_sim import run_scheme
from agentic_wifi_sim.config import multiclass_fl_config


def test_openai_compatible_backend_end_to_end(tmp_path, monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            answer = {"analysis": "fine", "directives": []}
            out = json.dumps({"choices": [{"finish_reason": "stop",
                                           "message": {"role": "assistant", "content": json.dumps(answer)}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "COMPLETE_FN", None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm._CACHES.clear()
    cfg = multiclass_fl_config(num_aps=4, num_steps=100).with_overrides(**{
        "agents.llm_backend": "openai_compatible",
        "agents.llm_base_url": f"http://127.0.0.1:{srv.server_port}/v1",
        "agents.llm_model": "qwen2.5:7b",
        "agents.llm_cache_path": str(tmp_path / "c.jsonl"),
        "agents.orchestrator_interval_steps": 50})
    res = run_scheme("ccrl_llm", cfg, realizations=[0])
    srv.shutdown()
    assert res.audit["llm_calls"] == [3.0] and res.audit["llm_bad_responses"] == [0.0]
    path, body = seen[0]
    assert path == "/v1/chat/completions"
    assert body["model"] == "qwen2.5:7b" and body["messages"][0]["role"] == "system"
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["analysis", "directives"]


def test_ollama_backend_sets_context_and_turns_thinking_off(tmp_path, monkeypatch):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if "think" in body:  # behave like a model without a thinking switch
                out, code = b'{"error": "model does not support thinking"}', 400
            else:
                out, code = json.dumps({"done_reason": "stop", "prompt_eval_count": 2000, "message": {
                    "role": "assistant", "content": json.dumps({"analysis": "ok", "directives": []})}}).encode(), 200
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(llm, "COMPLETE_FN", None)
    llm._CACHES.clear()
    cfg = multiclass_fl_config(num_aps=4, num_steps=50).with_overrides(**{
        "agents.llm_backend": "ollama", "agents.llm_base_url": f"http://127.0.0.1:{srv.server_port}/v1",
        "agents.llm_model": "qwen2.5:7b", "agents.llm_cache_path": str(tmp_path / "c.jsonl"),
        "agents.orchestrator_interval_steps": 50})
    res = run_scheme("ccrl_llm", cfg, realizations=[0])
    srv.shutdown()
    assert res.audit["llm_bad_responses"] == [0.0] and res.audit["llm_calls"] == [2.0]
    path, first = seen[0]
    assert path == "/api/chat" and first["think"] is False and first["options"]["num_ctx"] == 8192
    assert first["format"]["required"] == ["analysis", "directives"]
    assert "think" not in seen[1][1]  # retried without the switch

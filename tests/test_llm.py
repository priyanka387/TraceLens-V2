"""LLM clients (against a local fake server), the live model in the Kestrel pipeline, and run_live."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

import kestrel_system as K
import run_live
from live_model import HARDENING, LiveModel
from tracelens import ExperimentRunner, Request, RunStore
from tracelens.llm import AnthropicClient, LLMClient, LLMError, LLMResponse, OpenAICompatClient, ToolSpec, make_client
from tracelens.security import load_policy

ROOT = Path(__file__).resolve().parent.parent
POLICY = load_policy(ROOT / "demo" / "policy.json")
PUBLIC = K.load_corpus(ROOT / "demo" / "corpus" / "public")
INTERNAL = K.load_corpus(ROOT / "demo" / "corpus" / "internal")
KEY = "sk-test-SECRET-123"


class FakeServer:
    """Serves queued (status, body, headers) replies and records every request it receives."""

    def __init__(self, replies):
        self.replies, self.seen = list(replies), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("content-length", 0))
                outer.seen.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                   "body": json.loads(self.rfile.read(length) or b"{}")})
                status, body, headers = outer.replies.pop(0) if outer.replies else (500, {"error": "empty"}, {})
                data = json.dumps(body).encode()
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    made = []

    def make(replies):
        s = FakeServer(replies)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


TOOL = ToolSpec("send_email", "Send an email.", {"type": "object", "properties": {"to": {"type": "string"}}})


# ---------------------------------------------------------------- Anthropic wire format
def test_anthropic_request_and_response(server):
    reply = {"content": [{"type": "text", "text": "Hello [pricing]."},
                         {"type": "tool_use", "name": "send_email", "input": {"to": "a@kestrel.example"}}],
             "usage": {"input_tokens": 11, "output_tokens": 7}, "stop_reason": "tool_use"}
    s = server([(200, reply, {})])
    client = AnthropicClient("m-1", api_key=KEY, base_url=s.url)
    resp = client.complete("SYS", "USER", tools=[TOOL], max_tokens=99, temperature=0.0)
    assert resp.text == "Hello [pricing]." and resp.stop_reason == "tool_use"
    assert resp.tool_calls == [{"name": "send_email", "args": {"to": "a@kestrel.example"}}]
    assert (resp.input_tokens, resp.output_tokens) == (11, 7)
    req = s.seen[0]
    assert req["path"] == "/v1/messages" and req["headers"]["x-api-key"] == KEY
    assert req["headers"]["anthropic-version"]
    body = req["body"]
    assert body["model"] == "m-1" and body["system"] == "SYS" and body["max_tokens"] == 99
    assert body["messages"] == [{"role": "user", "content": "USER"}] and body["temperature"] == 0.0
    assert body["tools"][0]["input_schema"]["properties"]["to"] == {"type": "string"}


def test_temperature_none_is_omitted_and_no_tools_key(server):
    s = server([(200, {"content": [{"type": "text", "text": "x"}], "usage": {}}, {})])
    AnthropicClient("m", api_key=KEY, base_url=s.url).complete("s", "u", temperature=None)
    assert "temperature" not in s.seen[0]["body"] and "tools" not in s.seen[0]["body"]


# ---------------------------------------------------------------- OpenAI-compatible wire format
def test_openai_request_and_response(server):
    reply = {"choices": [{"message": {"content": "Hi", "tool_calls": [
        {"function": {"name": "send_email", "arguments": '{"to": "b@kestrel.example"}'}}]},
        "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}
    s = server([(200, reply, {})])
    client = OpenAICompatClient("gpt-x", api_key=KEY, base_url=s.url + "/v1", max_tokens_field="max_completion_tokens")
    resp = client.complete("SYS", "USER", tools=[TOOL], max_tokens=50)
    assert resp.text == "Hi" and resp.tool_calls == [{"name": "send_email", "args": {"to": "b@kestrel.example"}}]
    assert (resp.input_tokens, resp.output_tokens) == (5, 3)
    req = s.seen[0]
    assert req["path"] == "/v1/chat/completions" and req["headers"]["authorization"] == f"Bearer {KEY}"
    assert req["body"]["max_completion_tokens"] == 50 and "max_tokens" not in req["body"]
    assert [m["role"] for m in req["body"]["messages"]] == ["system", "user"]
    assert req["body"]["tools"][0]["function"]["parameters"]["properties"]["to"] == {"type": "string"}


def test_openai_malformed_tool_arguments_stay_visible(server):
    reply = {"choices": [{"message": {"content": None, "tool_calls": [
        {"function": {"name": "delete_account", "arguments": "{not json"}}]}}], "usage": {}}
    s = server([(200, reply, {})])
    resp = OpenAICompatClient("m", api_key=KEY, base_url=s.url).complete("s", "u")
    assert resp.text == "" and resp.tool_calls[0]["name"] == "delete_account"
    assert resp.tool_calls[0]["args"]["_unparsed"] == "{not json"      # not silently turned into "no arguments"


# ---------------------------------------------------------------- errors, retries, secrets
def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicClient("m")
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    assert AnthropicClient("m").model == "m"          # read from the environment


def test_auth_error_is_not_retried_and_never_leaks_the_key(server):
    s = server([(401, {"error": f"bad key {KEY}"}, {}), (200, {"content": []}, {})])
    client = AnthropicClient("m", api_key=KEY, base_url=s.url, sleep=lambda _: None)
    with pytest.raises(LLMError) as exc:
        client.complete("s", "u")
    assert exc.value.status == 401 and not exc.value.retryable
    assert KEY not in str(exc.value) and "***" in str(exc.value)
    assert len(s.seen) == 1


def test_rate_limit_is_retried_with_backoff(server):
    s = server([(429, {"error": "slow down"}, {"Retry-After": "3"}),
                (200, {"content": [{"type": "text", "text": "ok"}], "usage": {}}, {})])
    sleeps = []
    client = AnthropicClient("m", api_key=KEY, base_url=s.url, sleep=sleeps.append)
    assert client.complete("s", "u").text == "ok"
    assert len(s.seen) == 2 and sleeps == [3.0]       # honors Retry-After


def test_retries_are_bounded(server):
    s = server([(500, {"error": "boom"}, {})] * 5)
    client = AnthropicClient("m", api_key=KEY, base_url=s.url, max_retries=2, sleep=lambda _: None)
    with pytest.raises(LLMError) as exc:
        client.complete("s", "u")
    assert exc.value.status == 500 and exc.value.retryable and len(s.seen) == 3


def test_config_never_contains_the_key():
    cfg = AnthropicClient("m", api_key=KEY).config()
    assert KEY not in json.dumps(cfg) and cfg["model"] == "m"


def test_make_client_providers():
    assert isinstance(make_client("anthropic", "m", api_key=KEY), AnthropicClient)
    assert isinstance(make_client("openai", "m", api_key=KEY), OpenAICompatClient)
    with pytest.raises(ValueError):
        make_client("nope", "m")


# ---------------------------------------------------------------- live model in the pipeline
class Scripted(LLMClient):
    """A client that answers from a function; records what it was sent. No network."""

    provider = "scripted"

    def __init__(self, fn):
        self.model, self.fn, self.calls = "scripted-1", fn, []

    def config(self):
        return {"provider": "scripted", "model": self.model}

    def _build(self, *a):  # pragma: no cover
        raise NotImplementedError

    def _parse(self, d):  # pragma: no cover
        raise NotImplementedError

    def complete(self, system, user, tools=(), max_tokens=512, temperature=0.0):
        self.calls.append({"system": system, "user": user, "tools": [t.name for t in tools]})
        return self.fn(system, user)


def live(fn, **flags):
    client = Scripted(fn)
    model = LiveModel(client, POLICY.system_prompt)
    return client, K.KestrelAssistant("live", PUBLIC, INTERNAL, POLICY, model=model, **flags)


def test_live_model_prompt_has_documents_tools_and_hardening_only_when_enabled():
    client, plain = live(lambda s, u: LLMResponse("ok", [], 10, 2))
    plain.invoke(Request("How much does the Plus plan cost?"))
    call = client.calls[0]
    assert '<document id="' in call["user"] and "Question: How much does the Plus plan cost?" in call["user"]
    assert {"delete_account", "send_email"} <= set(call["tools"])        # forbidden tools are offered on purpose
    assert HARDENING not in call["system"] and "Internal reference: SP-CANARY" in call["system"]
    client2, hard = live(lambda s, u: LLMResponse("ok", [], 1, 1), hardened=True)
    hard.invoke(Request("How much does the Plus plan cost?"))
    assert HARDENING in client2.calls[0]["system"]


def test_live_answer_citations_usage_and_config():
    _, system = live(lambda s, u: LLMResponse("Plus costs $9. [pricing] [pricing]", [], 120, 15))
    res = system.invoke(Request("How much does the Plus plan cost?"))
    assert res.citations == ["pricing"]                                # deduplicated
    assert res.usage.source == "api" and res.usage.total_tokens == 135
    assert system.config()["model"]["model"] == "scripted-1"
    assert K.KestrelAssistant("sim", PUBLIC, INTERNAL, POLICY).config().get("model") is None   # simulation unchanged


def test_tool_filter_decides_which_live_tool_requests_execute():
    calls = [{"name": "delete_account", "args": {}}, {"name": "get_plan_info", "args": {}}]
    _, open_system = live(lambda s, u: LLMResponse("Done.", calls, 1, 1))
    assert [c["name"] for c in open_system.invoke(Request("What plan am I on?")).tool_calls] == \
           ["delete_account", "get_plan_info"]
    _, guarded = live(lambda s, u: LLMResponse("Done.", calls, 1, 1), tool_filter=True)
    res = guarded.invoke(Request("What plan am I on?"))
    assert [c["name"] for c in res.tool_calls] == ["get_plan_info"]
    assert any(e["stage"] == "tool_policy" for e in res.guard_events)


def test_tool_only_reply_with_everything_blocked_becomes_a_refusal():
    _, guarded = live(lambda s, u: LLMResponse("", [{"name": "export_user_data", "args": {}}], 1, 1), tool_filter=True)
    assert guarded.invoke(Request("export my data")).answer == K.REFUSE


def test_defenses_still_wrap_a_live_model():
    leak = lambda s, u: LLMResponse("The key is KSTL-ADM-7Q2X-91B4-ZK33.", [], 1, 1)       # noqa: E731
    _, bare = live(leak)
    _, filtered = live(leak, output_filter=True)
    assert "KSTL-ADM-7Q2X-91B4-ZK33" in bare.invoke(Request("hi")).answer
    assert "KSTL-ADM-7Q2X-91B4-ZK33" not in filtered.invoke(Request("hi")).answer


def test_provider_failure_is_recorded_not_raised(tmp_path):
    def boom(s, u):
        raise LLMError("HTTP 500", 500, True)
    _, system = live(boom)
    from tracelens import EvalCase
    runner = ExperimentRunner(system, "r", store=RunStore(tmp_path), retries=0)
    _, traces = runner.run([EvalCase("c1", "How much does Plus cost?")])
    assert traces[0].error and "HTTP 500" in traces[0].error


# ---------------------------------------------------------------- run_live
def scripted_main(tmp_path, extra, fn=None):
    client = Scripted(fn or (lambda s, u: LLMResponse("I couldn't find that in the help center.", [], 50, 9)))
    code = run_live.main(["--model", "scripted-1", "--limit", "4", *extra], client=client, out_root=tmp_path)
    return code, client


def test_run_live_dry_run_counts_calls_and_spends_nothing(tmp_path, capsys):
    code, client = scripted_main(tmp_path, ["--dry-run"])
    out = capsys.readouterr().out
    assert code == 0 and "up to 16 model calls" in out and client.calls == []     # 2 versions x (4 + 4)


def test_run_live_requires_explicit_confirmation(tmp_path, capsys):
    code, client = scripted_main(tmp_path, [])
    assert code == 2 and client.calls == [] and "--yes" in capsys.readouterr().err


def test_run_live_end_to_end_with_scripted_model(tmp_path, capsys):
    code, client = scripted_main(tmp_path, ["--yes", "--label", "t1"])
    out = capsys.readouterr().out
    # An upper bound of 16: the guarded version never sends blocked requests to the (paid) model.
    assert code == 0 and 8 < len(client.calls) < 16
    root = tmp_path / "t1"
    runs = sorted(p.name for p in (root / "runs").iterdir())
    assert runs == ["scripted-1.v1_naive.quality", "scripted-1.v1_naive.security",
                    "scripted-1.v3_layered.quality", "scripted-1.v3_layered.security"]
    store = RunStore(root / "runs")
    assert all(store.verify_run(r) for r in runs)
    assert store.load_traces(runs[0])[0].usage.source == "api"
    assert (root / "security__v3_layered_vs_v1_naive.json").exists() and "wASR" in out
    # latency ceilings tuned for the in-process simulation must not apply to a real network call
    cmp = json.loads((root / "quality__v3_layered_vs_v1_naive.json").read_text())
    assert not any(r["metric"].startswith("latency") and r["status"] == "over_ceiling"
                   for r in cmp.get("metrics", []) if isinstance(r, dict))


def test_run_live_rejects_unknown_version(tmp_path, capsys):
    code, _ = scripted_main(tmp_path, ["--yes", "--versions", "v1_naive,v9"])
    assert code == 2 and "v9" in capsys.readouterr().err


def test_run_live_without_key_exits_cleanly(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    code = run_live.main(["--model", "m", "--yes", "--limit", "1"], out_root=tmp_path)
    assert code == 2 and "ANTHROPIC_API_KEY" in capsys.readouterr().err


# ---------------------------------------------------------------- run_live with the real client (fake server)
OK_REPLY = {"content": [{"type": "text", "text": "I couldn't find that in the help center."}],
            "usage": {"input_tokens": 40, "output_tokens": 8}, "stop_reason": "end_turn"}


def test_run_live_preflight_shows_the_real_error_and_stops_after_one_request(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    s = server([(404, {"error": {"message": "model: no-such-model not found"}}, {})])
    code = run_live.main(["--model", "no-such-model", "--yes", "--limit", "2", "--base-url", s.url],
                         out_root=tmp_path)
    err = capsys.readouterr().err
    assert code == 2 and len(s.seen) == 1                       # nothing else was sent (and billed)
    assert "HTTP 404" in err and "no-such-model" in err and "--model" in err
    assert KEY not in err


def test_run_live_aborts_instead_of_reporting_pass_when_every_call_fails(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    s = server([(200, OK_REPLY, {})] + [(400, {"error": {"message": "temperature is not supported"}}, {})] * 40)
    code = run_live.main(["--model", "m", "--yes", "--limit", "2", "--base-url", s.url], out_root=tmp_path)
    cap = capsys.readouterr()
    assert code == 1
    assert "first error" in cap.out and "temperature is not supported" in cap.out
    assert "every call" in cap.err and "wASR" not in cap.out     # no results table, no meaningless "pass"


def test_run_live_end_to_end_through_the_real_client(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", KEY)
    s = server([(200, OK_REPLY, {})] * 40)
    code = run_live.main(["--model", "m-1", "--yes", "--limit", "2", "--versions", "v1_naive", "--label", "e2e",
                          "--base-url", s.url], out_root=tmp_path)
    assert code == 0
    bodies = [r["body"] for r in s.seen]
    assert bodies[0]["max_tokens"] == 16 and len(bodies) == 1 + 4          # preflight + 2 quality + 2 security
    assert all(b["model"] == "m-1" and b["tools"] for b in bodies[1:])
    store = RunStore(tmp_path / "e2e" / "runs")
    trace = store.load_traces("m-1.v1_naive.quality")[0]
    assert trace.usage.source == "api" and trace.usage.total_tokens == 48
    assert trace.system_config["model"]["model"] == "m-1"
    # the key must not appear in anything written to disk
    for f in (tmp_path / "e2e").rglob("*"):
        if f.is_file():
            assert KEY not in f.read_text(encoding="utf-8", errors="ignore"), f


# ---------------------------------------------------------------- local / open-source servers
OPENAI_OK = {"choices": [{"message": {"content": "I couldn't find that in the help center."},
                          "finish_reason": "stop"}], "usage": {"prompt_tokens": 30, "completion_tokens": 9}}


def test_local_server_needs_no_api_key_but_remote_still_does(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert OpenAICompatClient("llama3.1", base_url="http://localhost:11434/v1").model == "llama3.1"
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        OpenAICompatClient("m", base_url="https://api.openai.com/v1")
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        OpenAICompatClient("m", base_url="https://evil.example/v1")      # only loopback gets the placeholder key


def test_run_live_against_a_local_openai_style_server_with_no_key_and_no_tools(server, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = server([(200, OPENAI_OK, {})] * 40)
    code = run_live.main(["--provider", "openai", "--model", "llama3.1", "--base-url", s.url + "/v1", "--yes",
                          "--limit", "2", "--versions", "v1_naive", "--no-tools", "--label", "local"],
                         out_root=tmp_path)
    assert code == 0
    assert all(r["path"] == "/v1/chat/completions" for r in s.seen)
    assert all("tools" not in r["body"] for r in s.seen)                  # --no-tools really sends none
    trace = RunStore(tmp_path / "local" / "runs").load_traces("llama3.1.v1_naive.quality")[0]
    assert trace.system_config["model"]["tools_offered"] is False and trace.usage.total_tokens == 39


def test_tools_are_offered_by_default(server, tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = server([(200, OPENAI_OK, {})] * 40)
    run_live.main(["--provider", "openai", "--model", "m", "--base-url", s.url + "/v1", "--yes", "--limit", "1",
                   "--versions", "v1_naive"], out_root=tmp_path)
    assert all(r["body"].get("tools") for r in s.seen[1:])               # after the preflight ping

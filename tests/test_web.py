"""Web demo tests: fake speech + fake Claude client, so no API calls and no cost."""
import base64
from datetime import datetime, timezone

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import config
from tests.test_agent_loop import FakeClient, resp, text, tool
from tests.test_tools import make_borrower
from voice.sarvam import SarvamSpeech, SpeechError, SttResult, TtsResult, tts_cost_usd, tts_language
from web.app import create_app
from web.budget import Budget


class FakeSpeech:
    name = "fake"

    def __init__(self, heard="Yes, this is me", fail_tts=False):
        self.heard, self.fail_tts, self.spoken = heard, fail_tts, []

    def transcribe(self, audio, content_type, audio_seconds, keyterms=None):
        self.keyterms = keyterms
        return SttResult(text=self.heard, language="en-IN", ms=120, audio_seconds=audio_seconds, cost_usd=0.0001)

    def synthesize(self, t):
        if self.fail_tts:
            raise SpeechError("tts down")
        self.spoken.append(t)
        return TtsResult(audio_wav=b"RIFFfake", language="en-IN", ms=200, chars=len(t), cost_usd=0.0002)


GATE_FIELDS = {"open_complaint": False, "dispute_flag": False, "do_not_contact": False, "legal_hold": False,
               "requested_callback_time": None, "contact_attempts_today": 0, "contact_attempts_7d": 0}


def web_borrower(**overrides) -> dict:
    return make_borrower(**{**GATE_FIELDS, **overrides})


def portfolio():
    return pd.DataFrame([web_borrower()])


def make_client(tmp_path, script, speech=None, budget=None):
    budget = budget or Budget(tmp_path / "b.sqlite3", daily_usd=1.0, calls_per_visitor=2)
    app = create_app(speech=speech or FakeSpeech(), agent_client=FakeClient(script), budget=budget,
                     portfolio=portfolio(), log_dir=tmp_path)
    return TestClient(app), budget


def bid():
    return make_borrower()["borrower_id"]


def test_call_start_audio_turn_and_hangup(tmp_path):
    c, budget = make_client(tmp_path, [
        resp([text("Hello, I'm an AI assistant, and this call is being recorded. Am I speaking with you?")], "end_turn"),
        resp([text("Thank you. I'm calling on behalf of Chauhan Finance.")], "end_turn"),
    ])
    r = c.post("/api/calls", json={"borrower_id": bid()})
    assert r.status_code == 200, r.text
    first = r.json()
    assert "recorded" in first["reply"] and base64.b64decode(first["audio_wav_b64"]) == b"RIFFfake"
    call_id = first["call_id"]

    r = c.post(f"/api/calls/{call_id}/audio?seconds=2.5", content=b"webm-bytes",
               headers={"content-type": "audio/webm"})
    body = r.json()
    assert body["borrower_text"] == "Yes, this is me"
    assert body["timings_ms"]["stt"] == 120 and body["timings_ms"]["tts"] == 200
    assert body["cost_usd"]["call"] > 0
    assert budget.spent_today() > 0

    r = c.post(f"/api/calls/{call_id}/hangup")
    assert r.json()["ended"] is True
    assert c.post(f"/api/calls/{call_id}/text", json={"text": "hello?"}).status_code == 404


def test_tool_calls_and_state_are_returned(tmp_path):
    b = make_borrower()
    c, _ = make_client(tmp_path, [
        resp([text("Hello, this call is being recorded.")], "end_turn"),
        resp([tool("t1", "verify_identity", dob=b["dob"], loan_last4=b["loan_last4"])], "tool_use"),
        resp([text("Thanks, you're verified.")], "end_turn"),
    ])
    call_id = c.post("/api/calls", json={"borrower_id": b["borrower_id"]}).json()["call_id"]
    body = c.post(f"/api/calls/{call_id}/text", json={"text": "DOB and digits"}).json()
    assert body["tools"][0]["name"] == "verify_identity" and not body["tools"][0]["is_error"]
    assert body["state"]["verified"] is True


def test_visitor_call_limit(tmp_path):
    script = [resp([text("Hello, this call is being recorded.")], "end_turn") for _ in range(3)]
    c, _ = make_client(tmp_path, script)
    for _ in range(2):
        cid = c.post("/api/calls", json={"borrower_id": bid()}).json()["call_id"]
        c.post(f"/api/calls/{cid}/hangup")
    r = c.post("/api/calls", json={"borrower_id": bid()})
    assert r.status_code == 429 and "demo calls" in r.json()["detail"]


def test_daily_budget_blocks_new_calls_and_turns(tmp_path):
    budget = Budget(tmp_path / "b.sqlite3", daily_usd=0.05, calls_per_visitor=5)
    c, _ = make_client(tmp_path, [resp([text("Hello, this call is being recorded.")], "end_turn")], budget=budget)
    cid = c.post("/api/calls", json={"borrower_id": bid()}).json()["call_id"]
    budget.record("other", "claude", 0.05)  # someone else used the rest of today's budget
    r = c.post(f"/api/calls/{cid}/text", json={"text": "hi"})
    assert r.status_code == 429
    assert c.post("/api/calls", json={"borrower_id": bid()}).status_code == 429


def test_gate_blocks_uncontactable_borrower(tmp_path):
    blocked = web_borrower(do_not_contact=True)
    app = create_app(speech=FakeSpeech(), agent_client=FakeClient([]), portfolio=pd.DataFrame([blocked]),
                     budget=Budget(tmp_path / "b.sqlite3"), log_dir=tmp_path)
    r = TestClient(app).post("/api/calls", json={"borrower_id": blocked["borrower_id"]})
    assert r.status_code == 403 and "compliance gate" in r.json()["detail"]


def test_tts_failure_degrades_to_text(tmp_path):
    c, _ = make_client(tmp_path, [resp([text("Hello, this call is being recorded.")], "end_turn")],
                       speech=FakeSpeech(fail_tts=True))
    body = c.post("/api/calls", json={"borrower_id": bid()}).json()
    assert body["audio_wav_b64"] is None and "text only" in body["warning"]


def test_long_recording_rejected(tmp_path):
    c, _ = make_client(tmp_path, [resp([text("Hello, this call is being recorded.")], "end_turn")])
    cid = c.post("/api/calls", json={"borrower_id": bid()}).json()["call_id"]
    r = c.post(f"/api/calls/{cid}/audio?seconds=60", content=b"x", headers={"content-type": "audio/webm"})
    assert r.status_code == 413


def test_empty_transcript_skips_llm(tmp_path):
    c, _ = make_client(tmp_path, [resp([text("Hello, this call is being recorded.")], "end_turn")],
                       speech=FakeSpeech(heard=""))
    cid = c.post("/api/calls", json={"borrower_id": bid()}).json()["call_id"]
    body = c.post(f"/api/calls/{cid}/audio?seconds=1", content=b"x", headers={"content-type": "audio/webm"}).json()
    assert body["empty"] is True  # FakeClient has no second response, so an LLM call would have raised


def test_status_reports_limit_separately_from_calls_left(tmp_path):
    c, _ = make_client(tmp_path, [resp([text("Hello, this call is being recorded.")], "end_turn")])
    before = c.get("/api/status").json()
    c.post("/api/calls", json={"borrower_id": bid()})
    after = c.get("/api/status").json()
    assert after["calls_per_visitor_per_day"] == before["calls_per_visitor_per_day"]
    assert after["calls_left_today"] == before["calls_left_today"] - 1


def test_ops_gives_demo_borrowers_loan_context(tmp_path):
    c, _ = make_client(tmp_path, [])
    demo = c.get("/api/ops").json()["demo_borrowers"]
    b = demo[0]
    assert {"principal", "emi_amount", "outstanding", "dpd", "loan_type", "overdue", "dob", "loan_last4"} <= set(b)
    assert b["overdue"] == 10000  # 45 DPD -> 2 missed EMIs of 5,000


def test_budget_resets_each_day(tmp_path):
    now = [datetime(2026, 12, 12, 23, 0, tzinfo=timezone.utc)]
    b = Budget(tmp_path / "b.sqlite3", daily_usd=1.0, clock=lambda: now[0])
    b.record("c1", "claude", 0.9)
    assert not b.can_spend(0.2)
    now[0] = datetime(2026, 12, 13, 0, 5, tzinfo=timezone.utc)
    assert b.can_spend(0.2) and b.remaining() == pytest.approx(1.0)


# ---------- Sarvam adapter, with a mocked HTTP transport ----------
def sarvam_with(handler):
    client = httpx.Client(base_url="https://api.sarvam.test", transport=httpx.MockTransport(handler))
    return SarvamSpeech(api_key="test-key", client=client)


def test_sarvam_transcribe_request_and_parse():
    seen = {}

    def handler(request):
        seen["path"], seen["key"], seen["body"] = request.url.path, request.headers["api-subscription-key"], request.content
        return httpx.Response(200, json={"transcript": " haan, main hi bol raha hoon ", "language_code": "hi-IN"})

    r = sarvam_with(handler).transcribe(b"audio", "audio/webm;codecs=opus", 3.0, keyterms=["Ekbal Garg"])
    assert seen["path"] == "/speech-to-text" and seen["key"] == "test-key"
    assert config.SARVAM_STT_MODEL.encode() in seen["body"] and b"codemix" in seen["body"]
    assert b'["Ekbal Garg"]' in seen["body"]
    assert b"Content-Type: audio/webm\r\n" in seen["body"] and b"codecs" not in seen["body"]  # Sarvam rejects codec params
    assert r.text == "haan, main hi bol raha hoon" and r.language == "hi-IN" and r.cost_usd > 0


def test_sarvam_synthesize_decodes_audio_and_picks_language():
    sent = {}

    def handler(request):
        import json
        sent.update(json.loads(request.content))
        return httpx.Response(200, json={"audios": [base64.b64encode(b"WAVDATA").decode()]})

    r = sarvam_with(handler).synthesize("नमस्ते, क्या मैं बात कर रही हूँ?")
    assert r.audio_wav == b"WAVDATA" and sent["language_code"] == "hi-IN"
    assert sent["model"] == config.SARVAM_TTS_MODEL and sent["speaker"] == config.SARVAM_TTS_SPEAKER
    assert tts_language("Haan ji, aapka payment kab tak hoga?") == "en-IN"


def test_sarvam_error_is_reported_without_key():
    r = sarvam_with(lambda req: httpx.Response(403, json={"error": "invalid key"}))
    with pytest.raises(SpeechError) as e:
        r.synthesize("hello")
    assert "403" in str(e.value) and "test-key" not in str(e.value)


def test_missing_key_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    with pytest.raises(SpeechError, match="SARVAM_API_KEY"):
        SarvamSpeech()


def test_tts_cost_uses_configured_price():
    assert tts_cost_usd(1000, "bulbul:v3") == pytest.approx(3.00 * config.USD_PER_INR)
    assert tts_cost_usd(1000, "bulbul:v4-flash") == pytest.approx(2.00 * config.USD_PER_INR)

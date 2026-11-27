"""Agent loop tests with a scripted fake client: no API calls, no cost."""
import json
from datetime import datetime
from types import SimpleNamespace as NS
from zoneinfo import ZoneInfo

from agent.agent import CollectionsAgent
from agent.repayment import load_policy
from agent.tools import CallSession
from compliance.gate import load_rules
from tests.test_tools import make_borrower

NOW = datetime(2026, 11, 27, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))


def text(t):
    return NS(type="text", text=t)


def tool(id_, name, **inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


def resp(content, stop):
    usage = NS(input_tokens=100, output_tokens=20, cache_read_input_tokens=0, cache_creation_input_tokens=0)
    return NS(content=content, stop_reason=stop, usage=usage, model="fake", _request_id="req_fake", stop_details=None)


class FakeClient:
    def __init__(self, script):
        self.script, self.calls = list(script), []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.calls.append({**kwargs, "messages": list(kwargs["messages"])})  # snapshot: the list keeps growing
        return self.script.pop(0)


def make_agent(tmp_path, script):
    s = CallSession(borrower=make_borrower(), now=NOW, rules=load_rules(), policy=load_policy(), log_dir=tmp_path)
    client = FakeClient(script)
    return CollectionsAgent(s, client=client, model="claude-sonnet-5-5"), client


def test_tool_loop_and_transcript(tmp_path):
    agent, client = make_agent(tmp_path, [
        resp([tool("t1", "verify_identity", dob="1990-05-17", loan_last4="0421"),
              tool("t2", "get_account")], "tool_use"),
        resp([text("Thanks, you're verified. Your overdue amount is 10,000 rupees.")], "end_turn"),
    ])
    turn = agent.respond("My DOB is 17 May 1990, last four 0421")
    assert "10,000" in turn.reply
    assert [t["name"] for t in turn.tool_calls] == ["verify_identity", "get_account"]
    assert not any(t["is_error"] for t in turn.tool_calls)

    # Both tool results went back in ONE user message, with matching ids.
    second_request = client.calls[1]["messages"]
    results = second_request[-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["t1", "t2"]
    # Request settings
    assert client.calls[0]["output_config"] == {"effort": agent.effort}
    assert "tool_choice" not in client.calls[0]   # forced tool choice isn't allowed on this model

    events = [json.loads(l)["event"] for l in agent.transcript.path.read_text().splitlines()]
    assert events[:2] == ["call_start", "borrower_message"]
    assert events.count("llm_call") == 2 and events.count("tool_call") == 2


def test_guardrail_error_reaches_model(tmp_path):
    agent, client = make_agent(tmp_path, [
        resp([tool("t1", "get_account")], "tool_use"),
        resp([text("Before I go on, can you confirm your date of birth?")], "end_turn"),
    ])
    turn = agent.respond("How much do I owe?")
    assert turn.tool_calls[0]["is_error"]
    sent = client.calls[1]["messages"][-1]["content"][0]
    assert sent["is_error"] is True and "not verified" in sent["content"]


def test_end_call_ends_session(tmp_path):
    agent, _ = make_agent(tmp_path, [
        resp([tool("t1", "end_call", outcome_code="WRONG_PARTY")], "tool_use"),
        resp([text("Thank you, goodbye.")], "end_turn"),
    ])
    turn = agent.respond("He's not home.")
    assert turn.ended and agent.session.outcome == "WRONG_PARTY"
    assert agent.respond("hello?").ended   # no further API calls
    assert "call_end" in agent.transcript.path.read_text()


def test_tool_step_limit(tmp_path, monkeypatch):
    import config
    monkeypatch.setattr(config, "MAX_TOOL_STEPS_PER_TURN", 2)
    loop = [resp([tool(f"t{i}", "get_account")], "tool_use") for i in range(2)]
    agent, _ = make_agent(tmp_path, loop)
    turn = agent.respond("hi")
    assert turn.warning and "tool steps" in turn.warning


def test_refusal_ends_safely(tmp_path):
    agent, _ = make_agent(tmp_path, [resp([], "refusal")])
    turn = agent.respond("...")
    assert turn.ended and agent.session.outcome == "NO_RESOLUTION" and turn.reply

"""Uses a scripted fake model, so it is free and needs no API key."""
from types import SimpleNamespace

import step1_raw_loop


def test_raw_loop_runs_tool_then_answers(monkeypatch):
    from openai.types.chat import ChatCompletionMessage as Msg
    monkeypatch.setitem(step1_raw_loop.TOOLS, "get_weather", lambda city: f"{city}: 20C")
    seen, replies = [], iter([
        Msg(role="assistant", tool_calls=[{"id": "1", "type": "function", "function": {
            "name": "get_weather", "arguments": '{"city": "Pune"}'}}]),
        Msg(role="assistant", content="20C")])

    def create(**kw):
        seen.append(list(kw["messages"]))
        return SimpleNamespace(choices=[SimpleNamespace(message=next(replies))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    assert step1_raw_loop.run(client, "m", "weather?") == "20C"
    assert seen[1][-1]["content"] == "Pune: 20C"

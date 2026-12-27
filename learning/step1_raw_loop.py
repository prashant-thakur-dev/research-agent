"""STEP 1: an agent with NO framework. Read this first.
An agent is just: ask the model -> run the tool it picked -> give back the
result -> repeat until it answers. Interviewers love asking about this loop."""
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent.parent))  # tools.py is one folder up
from tools import get_weather, web_search

TOOLS = {"get_weather": get_weather, "web_search": web_search}


def schema(name, description, arg):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {arg: {"type": "string"}}, "required": [arg]}}}


SCHEMAS = [schema("get_weather", "Get the current weather for a city.", "city"),
           schema("web_search", "Search the web.", "query")]


def run(client, model, question, max_steps=8):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_steps):  # always cap the loop
        msg = client.chat.completions.create(
            model=model, messages=messages, tools=SCHEMAS).choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return msg.content  # no tool wanted: this is the final answer
        for call in msg.tool_calls:
            print(f"  -> {call.function.name}({call.function.arguments})")
            try:
                result = TOOLS[call.function.name](**json.loads(call.function.arguments))
            except Exception as e:
                result = f"Tool error: {e}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
    return "Stopped: too many steps."


if __name__ == "__main__":
    load_dotenv()
    provider, model = os.environ["MODEL"].split(":", 1)
    if provider == "google_genai":  # Gemini also accepts OpenAI-style requests
        client = OpenAI(api_key=os.environ["GOOGLE_API_KEY"],
                        base_url="https://generativelanguage.googleapis.com/v1beta/openai/")
    else:
        client = OpenAI()
    print(run(client, model, "Is it warmer in Pune or Delhi right now?"))

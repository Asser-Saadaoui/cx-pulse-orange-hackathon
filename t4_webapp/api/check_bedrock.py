"""Check that this machine can use Bedrock the way the CX agent does. Sends only generic sentences and a dummy tool:
no data at all. Run on EC2:  .venv/bin/python api/check_bedrock.py

Checks, in the agent's order of need:
  1. Converse              (plain answer; required)
  2. ConverseStream        (answers appear as they are written; optional, the agent falls back to 1)
  3. Tool use              (the model asks for a tool; required, it is how the agent gets the app's numbers)
"""
import os
import sys

import boto3

MODEL = os.environ.get("CX_BEDROCK_MODEL", "amazon.nova-lite-v1:0")
REGION = os.environ.get("AWS_REGION", "eu-north-1")
ok = True


def check(name, fn, required=True):
    global ok
    try:
        print(f"[ok]   {name}: {fn()}")
    except Exception as e:  # noqa: BLE001
        print(f"[{'FAIL' if required else 'warn'}] {name}: {type(e).__name__}: {e}")
        ok = ok and not required


print(f"Model {MODEL}, region {REGION}")
try:
    who = boto3.client("sts", region_name=REGION).get_caller_identity()["Arn"].split("/")
    print(f"Role: {who[1] if len(who) > 1 else '?'}")  # role name only, no account id
except Exception as e:  # noqa: BLE001
    print(f"[FAIL] AWS identity: {type(e).__name__}: {e}\nRun this on the EC2 instance (workspace role), not on a laptop.")
    sys.exit(1)
br = boto3.client("bedrock-runtime", region_name=REGION)
msg = [{"role": "user", "content": [{"text": "Reply with the single word OK."}]}]


def converse():
    r = br.converse(modelId=MODEL, messages=msg, inferenceConfig={"maxTokens": 16})
    return r["output"]["message"]["content"][0]["text"].strip()


def stream():
    parts = []
    for ev in br.converse_stream(modelId=MODEL, messages=msg, inferenceConfig={"maxTokens": 16})["stream"]:
        if "contentBlockDelta" in ev:
            parts.append(ev["contentBlockDelta"]["delta"].get("text", ""))
    return f"{''.join(parts).strip()} ({len(parts)} pieces)"


def tools():
    cfg = {"tools": [{"toolSpec": {"name": "get_weather", "description": "Weather of a city.",
                                   "inputSchema": {"json": {"type": "object", "properties": {"city": {"type": "string"}},
                                                            "required": ["city"]}}}}]}
    r = br.converse(modelId=MODEL, toolConfig=cfg, inferenceConfig={"maxTokens": 200},
                    messages=[{"role": "user", "content": [{"text": "What is the weather in Paris? Use the tool."}]}])
    calls = [c["toolUse"] for c in r["output"]["message"]["content"] if "toolUse" in c]
    if not calls:
        raise RuntimeError(f"no tool call (stopReason={r.get('stopReason')})")
    return f"called {calls[0]['name']}({calls[0]['input']})"


check("Converse", converse)
check("ConverseStream", stream, required=False)
check("Tool use", tools)
print("\nBedrock ready for the CX agent." if ok else "\nBedrock NOT ready: see FAIL lines above.")
sys.exit(0 if ok else 1)

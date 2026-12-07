#!/usr/bin/env python3
"""synthesize-trajectories — generate harness training rows from a teacher model.

The corpus gap: harvesting this box yields ~124 real tool-call trajectories, and a harness adapter
needs thousands. Harvesting more sessions cannot close that; the trajectories have to be produced
against the real Hermes tool schemas and then validated.

Every row is checked before it is written:
  - the tool name must exist in tool-schemas.json
  - the arguments must parse as JSON and carry every required key with the right JSON type
  - the trajectory is dropped silently rather than written malformed (a bad row teaches bad habits)

Teacher is any OpenAI-compatible /v1/chat/completions endpoint with tool support - the local lane on
:8095 is enough for volume, a stronger model for quality.

  synthesize-trajectories.py --n 500 --teacher-url http://127.0.0.1:8095/v1 \
      [--model local] [--out ~/turbofit/datasets/synthetic.jsonl] [--multi-turn]
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
SCHEMAS = os.path.join(HERE, "tool-schemas.json")

SYSTEM = (
    "You are a Hermes agent operating a Linux workstation. You act by calling tools, not by "
    "describing actions. Call exactly one tool per turn, with complete arguments. Do not explain "
    "before calling. If a task needs several steps, do the first one now."
)


def load_schemas():
    with open(SCHEMAS) as f:
        d = json.load(f)
    return d["tools"], d["task_families"]


def openai_tools(tools):
    out = []
    for name, spec in tools.items():
        props = {k: {"type": v} for k, v in spec["types"].items()}
        out.append({"type": "function",
                    "function": {"name": name,
                                 "description": f"Hermes {name} tool",
                                 "parameters": {"type": "object", "properties": props,
                                                "required": spec["required"]}}})
    return out


def validate(call, tools):
    fn = call.get("function") or {}
    name, args = fn.get("name"), fn.get("arguments")
    if name not in tools:
        return None, f"unknown tool {name!r}"
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError as e:
            return None, f"arguments not JSON: {e}"
    if not isinstance(args, dict):
        return None, "arguments not an object"
    spec = tools[name]
    for req in spec["required"]:
        if req not in args:
            return None, f"{name} missing required {req!r}"
        want = spec["types"].get(req)
        if want == "string" and not isinstance(args[req], str):
            return None, f"{name}.{req} not a string"
        if want == "array" and not isinstance(args[req], list):
            return None, f"{name}.{req} not an array"
    return {"type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}, None


def ask(url, model, messages, tools, timeout=180, temperature=0.8):
    body = json.dumps({"model": model, "messages": messages, "tools": tools,
                       "tool_choice": "auto", "temperature": temperature, "max_tokens": 512}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


# clarify is a human-interaction tool: including it teaches a model to ASK instead of ACT, which is
# the opposite of what a harness adapter exists to do.
EXCLUDED_TOOLS = {"clarify"}


def diversity_report(rows):
    """A corpus that is 89% `terminal` trains a shell reflex, not a tool policy."""
    import collections
    counts = collections.Counter()
    for r in rows:
        for m in r.get("messages", []):
            for tc in (m.get("tool_calls") or []):
                counts[(tc.get("function") or {}).get("name")] += 1
    total = sum(counts.values()) or 1
    print("tool mix:", {k: f"{v} ({v * 100 // total}%)" for k, v in counts.most_common()})
    if counts and counts.most_common(1)[0][1] / total > 0.7:
        print("WARNING: one tool exceeds 70% of all calls - regenerate with a more varied prompt mix")
    if len(counts) < 5:
        print(f"WARNING: only {len(counts)} distinct tools exercised - the model cannot learn the rest")
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher-url", default="http://127.0.0.1:8095/v1")
    ap.add_argument("--model", default="local")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default=os.path.expanduser("~/turbofit/datasets/synthetic.jsonl"))
    ap.add_argument("--multi-turn", action="store_true", help="append a tool result and ask for a second call")
    ap.add_argument("--sleep", type=float, default=0.0)
    args = ap.parse_args()

    tools, families = load_schemas()
    oa = openai_tools(tools)
    # Never offer a human-interaction tool to the teacher: a model cannot emit what it is not shown,
    # and if it could, the row would teach asking instead of acting.
    oa = [t for t in oa if t["function"]["name"] not in EXCLUDED_TOOLS]
    tasks = [t for ts in families.values() for t in ts]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    kept = dropped = 0
    reasons = {}
    out = open(args.out, "a")
    for i in range(args.n):
        task = random.choice(tasks)
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
        try:
            resp = ask(args.teacher_url, args.model, msgs, oa)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            print(f"teacher error: {e}", file=sys.stderr)
            continue
        msg = (resp.get("choices") or [{}])[0].get("message") or {}
        calls = msg.get("tool_calls") or []
        if not calls:
            dropped += 1
            reasons["no tool call produced"] = reasons.get("no tool call produced", 0) + 1
            continue
        good, err = validate(calls[0], tools)
        if good is None:
            dropped += 1
            reasons[err.split()[0] if err else "invalid"] = reasons.get(err.split()[0] if err else "invalid", 0) + 1
            continue
        row = {"messages": msgs + [{"role": "assistant", "content": msg.get("content") or "",
                                    "tool_calls": [good]}]}
        if args.multi_turn:
            row["messages"].append({"role": "tool", "content": "exit 0\n(truncated output)"})
            try:
                resp2 = ask(args.teacher_url, args.model, row["messages"], oa)
                m2 = (resp2.get("choices") or [{}])[0].get("message") or {}
                c2 = m2.get("tool_calls") or []
                if c2:
                    good2, _ = validate(c2[0], tools)
                    if good2:
                        row["messages"].append({"role": "assistant", "content": m2.get("content") or "",
                                                "tool_calls": [good2]})
            except Exception:
                pass
        out.write(json.dumps(row) + "\n")
        kept += 1
        if args.sleep:
            time.sleep(args.sleep)
        if (i + 1) % 25 == 0:
            print(f"  {i+1}/{args.n} attempted, kept {kept}, dropped {dropped}")
    out.close()
    print(f"kept {kept}, dropped {dropped} -> {args.out}")
    if reasons:
        print("drop reasons:", dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:5]))
    # Report the mix, not just the count: 300 rows that are 89% one tool train a reflex, not a policy.
    try:
        with open(args.out) as f:
            diversity_report([json.loads(l) for l in f if l.strip()])
    except Exception as e:
        print(f"diversity report unavailable: {e}")
    if kept == 0:
        sys.exit("no rows produced - teacher endpoint probably has no tool support")


if __name__ == "__main__":
    main()

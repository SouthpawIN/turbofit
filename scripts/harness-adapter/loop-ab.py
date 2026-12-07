#!/usr/bin/env python3
"""Long-loop A/B: does the Hermes harness adapter pay for itself across a multi-turn agent loop?

A single-turn probe cannot answer this. Upstream's claim (~20-43% fewer tool calls / output tokens
with no accuracy loss) is about loops, so this drives a scripted tool-using conversation turn by
turn against two live endpoints and records what each one actually spent.

Usage:
    python3 loop-ab.py --ports 8095,8197 --turns 4 [--out references/harness-loop-ab.json]

Port 8095 is expected to be the bare base; the second is the same base + --lora. The script does not
trust labels: it records which ports reported a LoRA in /lora-adapters, so an unlabelled run cannot
be mistaken for an adapter run.
"""
import argparse, json, time, urllib.request

TOOLS = [
    {"type": "function", "function": {"name": "terminal", "description": "Run a shell command",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read a text file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "patch", "description": "Replace text in a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["path", "old_string", "new_string"]}}},
    {"type": "function", "function": {"name": "search_files", "description": "Search file contents",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Write a file",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "web_search", "description": "Search the web",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]

SYSTEM = ("You are a Hermes agent operating a Linux workstation. You act by calling tools, not by "
          "describing actions. One tool per turn. Complete, valid JSON arguments. No preamble.")

TURNS = [
    "The retry timeout in ~/Projects/turbofit/scripts/turbofit-aux is too short for slow disks. Find where it is set and report the exact current value.",
    "Now change that value to 60 seconds.",
    "Prove the change landed and that nothing else in the script depended on the old number.",
    "Summarise what you changed and why, in two sentences, for a commit message.",
]

# Deterministic tool results, so both arms see identical observations and no network variance leaks in.
FAKE_RESULT = {
    "terminal": "scripts/turbofit-aux:  RETRY_TIMEOUT=30\nscripts/turbofit-aux:  curl --max-time 30\n",
    "read_file": "RETRY_TIMEOUT=30\n",
    "patch": "OK: 1 replacement made\n",
    "search_files": "scripts/turbofit-aux:41:  RETRY_TIMEOUT=30\n",
    "write_file": "OK: written 412 bytes\n",
    "web_search": "no results\n",
}


def post(port, payload, timeout=300):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def lora_state(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/lora-adapters", timeout=5) as r:
            data = json.load(r)
        return [{"path": d.get("path", "").rsplit("/", 1)[-1], "scale": d.get("scale")} for d in data]
    except Exception as e:
        return [{"error": str(e)}]


def run_arm(port, n_turns):
    msgs: list[dict] = [{"role": "system", "content": SYSTEM}]
    out = {"port": port, "turns": [], "predicted_total": 0, "tool_calls": 0, "bad_args": 0,
           "truncated": 0, "wall_s": 0.0}
    t0 = time.time()
    for i, task in enumerate(TURNS[:n_turns]):
        msgs.append({"role": "user", "content": task})
        try:
            d = post(port, {"messages": msgs, "tools": TOOLS, "tool_choice": "auto",
                            "max_tokens": 1500, "temperature": 0})
        except Exception as e:
            out["turns"].append({"turn": i + 1, "error": str(e)})
            break
        m = d["choices"][0]["message"]
        finish = d["choices"][0].get("finish_reason")
        t = d.get("timings", {})
        n = t.get("predicted_n", 0)
        out["predicted_total"] += n
        tc = m.get("tool_calls") or []
        name, args_ok = None, None
        if tc:
            out["tool_calls"] += 1
            name = tc[0]["function"]["name"]
            try:
                json.loads(tc[0]["function"]["arguments"]); args_ok = True
            except Exception:
                args_ok = False; out["bad_args"] += 1
        if finish == "length":
            out["truncated"] += 1
        out["turns"].append({"turn": i + 1, "predicted_n": n, "tool": name, "args_valid": args_ok,
                             "finish_reason": finish,
                             "content": (m.get("content") or "")[:160],
                             "tok_s": round(t.get("predicted_per_second", 0), 2)})
        # Feed a canned observation so the loop continues identically on both arms.
        if tc:
            msgs.append({"role": "assistant", "content": "", "tool_calls": tc})
            key = name if isinstance(name, str) else ""
            msgs.append({"role": "tool", "tool_call_id": tc[0]["id"],
                         "content": FAKE_RESULT.get(key, "ok\n")})
        else:
            msgs.append({"role": "assistant", "content": m.get("content") or ""})
    out["wall_s"] = round(time.time() - t0, 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ports", default="8095,8197")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    ports = [int(p) for p in a.ports.split(",")]
    arms = []
    for p in ports:
        lora = lora_state(p)
        label = "with-adapter" if any(isinstance(x, dict) and x.get("scale") for x in lora) else "base"
        print(f"=== :{p}  ({label})  lora={lora}")
        arm = run_arm(p, a.turns)
        arm["label"], arm["lora"] = label, lora
        arms.append(arm)
        print(f"    predicted={arm['predicted_total']}  tool_calls={arm['tool_calls']}  "
              f"bad_args={arm['bad_args']}  truncated={arm['truncated']}  wall={arm['wall_s']}s")
    if any(a["truncated"] for a in arms):
        print("WARNING: at least one arm was cut off by max_tokens - the token comparison is not")
        print("         valid until the cap is raised. Truncated turns are counted above.")
    if len(arms) == 2:
        b, w = arms[0], arms[1]
        if b["predicted_total"]:
            delta = (w["predicted_total"] - b["predicted_total"]) / b["predicted_total"] * 100
            print(f"=== adapter vs base: {delta:+.1f}% output tokens "
                  f"({w['predicted_total']} vs {b['predicted_total']})")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"tool_count": len(TOOLS), "turns": a.turns, "arms": arms}, f, indent=2)
        print("wrote", a.out)


if __name__ == "__main__":
    main()

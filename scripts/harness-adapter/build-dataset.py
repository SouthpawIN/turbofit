#!/usr/bin/env python3
"""build-dataset — turn real Hermes tool-calling traces into SFT rows for a harness adapter.

Why this exists: no upstream Hermes adapter exists for Qwen4-35B-A3B (50 harness-hub repos
checked, zero Qwen4). The one LoRA found on disk was trained against an abliterated sibling
(MouseWurX/...Uncensored), so it cannot be used with the official base our GGUFs come from. A
harness adapter teaches the tool protocol, so it has to be trained from traces of the protocol
actually in use here.

Source: ~/.hermes/state.db -> messages. The protocol lives in the `tool_calls` column (JSON) and
its results in `tool` role rows, NOT in message text: a text-only heuristic found 2 usable rows out
of 304 messages on this profile, while reading the column finds the real count.

Emits chat-format JSONL (system/user/assistant/tool), the shape both --jinja llama.cpp and trl's
SFTTrainer accept.

  build-dataset.py --out ~/turbofit/datasets/harness.jsonl [--stats-only] [--db PATH]
"""
import argparse
import json
import os
import sqlite3
import sys
from collections import Counter


def rows_as_dicts(db):
    if not os.path.exists(db):
        sys.exit(f"no trace store at {db}")
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        cur = con.execute(
            "SELECT id, session_id, role, content, tool_calls, tool_name, timestamp "
            "FROM messages ORDER BY session_id, timestamp, id"
        )
    except sqlite3.OperationalError as e:
        sys.exit(f"unexpected schema: {e}")
    return [dict(r) for r in cur]


def normalise_tool_calls(raw):
    """Hermes stores OpenAI-style tool_calls JSON; return a compact list or None."""
    if not raw:
        return None
    try:
        calls = json.loads(raw) if isinstance(raw, str) else raw
    except (json.JSONDecodeError, TypeError):
        return None
    if isinstance(calls, dict):
        calls = [calls]
    if not isinstance(calls, list) or not calls:
        return None
    out = []
    for c in calls:
        fn = (c or {}).get("function") or {}
        name = fn.get("name") or (c or {}).get("name")
        if not name:
            continue
        args = fn.get("arguments") or (c or {}).get("arguments") or "{}"
        if not isinstance(args, str):
            args = json.dumps(args, ensure_ascii=False)
        out.append({"name": name, "arguments": args})
    return out or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.expanduser("~/.hermes/state.db"))
    ap.add_argument("--out", default=os.path.expanduser("~/turbofit/datasets/harness.jsonl"))
    ap.add_argument("--stats-only", action="store_true")
    ap.add_argument("--window", type=int, default=8, help="messages of context before the call")
    args = ap.parse_args()

    msgs = rows_as_dicts(args.db)
    print(f"rows: {len(msgs)}")
    print("roles:", dict(Counter(m["role"] for m in msgs)))

    sessions = {}
    for m in msgs:
        sessions.setdefault(m["session_id"] or "none", []).append(m)

    names = Counter()
    for m in msgs:
        for c in (normalise_tool_calls(m["tool_calls"]) or []):
            names[c["name"]] += 1
    tool_turns = sum(1 for m in msgs
                     if m["role"] == "assistant" and normalise_tool_calls(m["tool_calls"]))
    print(f"assistant turns carrying tool_calls: {tool_turns}")
    print(f"distinct tools exercised: {len(names)} -> {dict(names.most_common(8))}")

    out_rows = []
    for sess, s_msgs in sessions.items():
        for i, m in enumerate(s_msgs):
            if m["role"] != "assistant":
                continue
            calls = normalise_tool_calls(m["tool_calls"])
            if not calls:
                continue
            ctx = []
            # Always lead with the session's first system message: that is where the harness
            # protocol lives, and a sliding window in a long tool loop never reaches it.
            first_sys = next((x for x in s_msgs if x["role"] == "system"), None)
            if first_sys is not None and first_sys not in s_msgs[max(0, i - args.window):i]:
                ctx.append({"role": "system", "content": first_sys.get("content") or ""})
            for x in s_msgs[max(0, i - args.window):i]:
                if x["role"] in ("system", "user", "assistant", "tool"):
                    ctx.append({"role": x["role"], "content": x.get("content") or ""})
            if not ctx:
                continue
            target = {"role": "assistant",
                      "content": m.get("content") or "",
                      "tool_calls": [{"type": "function",
                                      "function": {"name": c["name"], "arguments": c["arguments"]}}
                                     for c in calls]}
            out_rows.append({"messages": ctx + [target]})

    seen, kept = set(), []
    for r in out_rows:
        key = json.dumps(r["messages"][-1]["tool_calls"], sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        kept.append(r)

    print(f"usable turns: {len(out_rows)}   unique by tool call: {len(kept)}")
    if kept:
        chars = sum(sum(len(str(m.get("content", ""))) for m in r["messages"]) for r in kept)
        print(f"avg messages/row: {sum(len(r['messages']) for r in kept)/len(kept):.1f}   chars: {chars}")
    print("NOTE: a harness LoRA needs thousands of distinct tool trajectories; this counts what is "
          "actually on disk, not what is needed.")

    if args.stats_only:
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(kept)} rows -> {args.out}")


if __name__ == "__main__":
    main()

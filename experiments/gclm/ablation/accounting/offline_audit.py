"""Check that the agents of an ablation run worked offline.

usage: python scripts/ablation/offline_audit.py <run_root> [<run_root> ...] [--json out.json]

Scans every Claude Code stream the driver kept under
<run_root>/*_workspaces/*/.claude-driver-transcripts/*.jsonl (session files,
stream files and the `-live` attempt files, so rollouts that hit the time cap
are covered too) and reports, per run:
  sessions        distinct session ids seen;
  tool_calls      tool_use blocks (deduplicated by tool_use id);
  web_tools       calls to WebSearch / WebFetch or any server-side tool;
  net_commands    Bash calls whose command looks like network access
                  (curl, wget, pip/uv/conda install, git clone/fetch/pull,
                  ssh/scp/rsync to a host, http(s):// URLs, python requests/urllib);
  denied          tool results that report a denied or blocked tool call.
Every hit is listed with its session file and the command text so it can be
read in context. A hit is not automatically a violation: e.g. a URL inside a
comment or a local `pip list` shows up and needs reading.
"""
import argparse
import glob
import json
import os
import re

NET = re.compile(
    r"\bcurl\b|\bwget\b|\b(?:pip3?|uv|conda|mamba)\s+(?:pip\s+)?install\b|\bgit\s+(?:clone|fetch|pull)\b"
    r"|\b(?:ssh|scp|rsync)\s+\S*@?[\w.-]+:|https?://|\brequests\.(?:get|post)\b|\burllib\b|\bsocket\.",
    re.I)
WEB_TOOLS = {"WebSearch", "WebFetch"}
DENY = re.compile(r"permission|not allowed|denied|disallowed|blocked", re.I)


def blocks(message):
    content = message.get("content") if isinstance(message, dict) else None
    return content if isinstance(content, list) else []


def reasons(denied):
    counts = {}
    for d in denied:
        m = re.search(r"Blocked: ([^;(.\n:]*)", d["result"])
        key = (m.group(1) if m else d["result"][:60]).strip()
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: -kv[1]))


def scan(root):
    files = sorted(glob.glob(os.path.join(root, "*_workspaces", "*", ".claude-driver-transcripts", "*.jsonl")))
    sessions, seen = set(), set()
    out = {"run_root": root, "files": len(files), "tool_calls": 0,
           "web_tools": [], "net_commands": [], "denied": []}
    for path in files:
        rel = os.path.relpath(path, root)
        for line in open(path, errors="replace"):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            if rec.get("session_id"):
                sessions.add(rec["session_id"])
            for b in blocks(rec.get("message")):
                if not isinstance(b, dict):
                    continue
                kind = b.get("type")
                if kind in ("tool_use", "server_tool_use"):
                    if b.get("id") in seen:
                        continue
                    seen.add(b.get("id"))
                    out["tool_calls"] += 1
                    name = b.get("name", "")
                    inp = b.get("input") or {}
                    hit = {"file": rel, "tool": name}
                    if kind == "server_tool_use" or name in WEB_TOOLS:
                        out["web_tools"].append({**hit, "input": json.dumps(inp)[:300]})
                    text = inp.get("command", "") if isinstance(inp, dict) else ""
                    if text and NET.search(text):
                        out["net_commands"].append({**hit, "command": text[:400]})
                elif kind == "tool_result" and b.get("is_error"):
                    content = b.get("content")
                    text = content if isinstance(content, str) else json.dumps(content)
                    if DENY.search(text or ""):
                        key = ("result", b.get("tool_use_id"))
                        if key not in seen:
                            seen.add(key)
                            out["denied"].append({"file": rel, "result": (text or "")[:300]})
    out["denied_by_reason"] = reasons(out["denied"])
    out["sessions"] = len(sessions)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("roots", nargs="+")
    parser.add_argument("--json")
    args = parser.parse_args()
    results = [scan(r) for r in args.roots]
    for r in results:
        print(f"{os.path.basename(r['run_root'])}: files {r['files']} sessions {r['sessions']} "
              f"tool_calls {r['tool_calls']} web_tools {len(r['web_tools'])} "
              f"net_commands {len(r['net_commands'])} denied {len(r['denied'])}")
        print("    denied by reason:", json.dumps(r["denied_by_reason"])[:400])
        for h in r["web_tools"] + r["net_commands"]:
            print("   ", h["file"][:70], h["tool"], (h.get("command") or h.get("input"))[:160].replace("\n", " "))
    if args.json:
        json.dump(results, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()

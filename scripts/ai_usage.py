#!/usr/bin/env python3
"""CPEN 411 -- collect AI session logs and count their tokens.

The Assignment 2, 3 and 4 handouts ask you to submit the logs of every AI session you used for
the assignment, in an ai-logs/ directory, and to report how many tokens those
sessions used. This script does the tedious part for the tools that keep
machine-readable logs, and gives an honest estimate for the ones that do not.

    # Claude Code: every session whose working directory was inside DIR
    python3 ai_usage.py claude-code [DIR] [--copy-to ai-logs/claude-code]

    # OpenAI Codex CLI: the same, from ~/.codex/sessions
    python3 ai_usage.py codex [DIR] [--copy-to ai-logs/codex]

    # Agent logs you have already copied into ai-logs/ -- Claude Code, Codex,
    # pi / oh-my-pi, Hermes: the exact counts they record
    python3 ai_usage.py exact ai-logs/*.jsonl

    # A saved chat that records no counts (claude.ai or ChatGPT JSON export,
    # Gemini, Cursor or Copilot chat): an estimate
    python3 ai_usage.py estimate ai-logs/claude-ai-solver.json ai-logs/gemini.html

    # Before you submit: flag any log that looks cut short or edited
    python3 ai_usage.py check ai-logs/*

DIR defaults to the current directory. Each command prints a Markdown table
you can paste into your README's AI-use section.

What the numbers mean
  input        tokens the model read that were not served from a cache
  cache write  tokens written to the prompt cache (Claude Code)
  cache read   tokens re-read from the prompt cache -- usually the biggest
               number by far, and the cheapest per token
  output       tokens the model wrote, including its hidden reasoning
Estimates use ~4 characters per token. For a chat's JSON export they replay
the conversation the way the model reads it -- the whole history again for
every reply, tool results and attachments included -- which is usually most of
the real usage. For a PDF, HTML or text copy they can only count each word
once, which is typically 10-100 times too low for a long session. Either way
they miss the tool's system prompt, so say "estimated" when you report them.
`estimate` refuses a log that records exact counts; use `exact` for those.

Only the Python 3 standard library is needed.
"""
import argparse
import glob
import html
import json
import os
import re
import shutil
import sys
from collections import OrderedDict


def _within(path, root):
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def _fmt(n):
    return "{:,}".format(int(n))


def _read_jsonl(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def _copy(files, dest, base):
    os.makedirs(dest, exist_ok=True)
    for f in files:
        rel = os.path.relpath(f, base)
        target = os.path.join(dest, rel.replace(os.sep, "__"))
        shutil.copy2(f, target)
    print("\ncopied {} log file(s) into {}/".format(len(files), dest))
    print("Read them before you submit: they contain everything the tool saw, "
          "including any file contents and paths it read.")


# --------------------------------------------------------------- Claude Code
def claude_code(args):
    base = os.path.expanduser(args.claude_dir)
    files = sorted(glob.glob(os.path.join(base, "**", "*.jsonl"), recursive=True))
    if not files:
        sys.exit("no Claude Code logs under {} -- is this the machine you "
                 "used it on?".format(base))

    sessions = OrderedDict()   # session id -> summary
    used_files = []
    for path in files:
        cwd = None
        per_msg = OrderedDict()   # message id -> (model, usage); last one wins
        first = last = None
        sid = None
        for d in _read_jsonl(path):
            if not isinstance(d, dict):
                continue
            cwd = cwd or d.get("cwd")
            sid = sid or d.get("sessionId")
            ts = d.get("timestamp")
            if ts:
                first = first or ts
                last = ts
            msg = d.get("message")
            if d.get("type") != "assistant" or not isinstance(msg, dict):
                continue
            usage = msg.get("usage")
            if not isinstance(usage, dict):
                continue
            # Claude Code writes one line per content block of a response, all
            # carrying the same message id; counting each would multiply the
            # totals, so keep one record per message.
            key = msg.get("id") or d.get("requestId") or d.get("uuid")
            per_msg[key] = (msg.get("model", "?"), usage)
        if cwd is None or not _within(cwd, args.dir):
            continue
        if args.since and (last or "") < args.since:
            continue
        used_files.append(path)
        s = sessions.setdefault(sid or path, {
            "start": first, "end": last, "models": set(), "turns": 0,
            "input": 0, "cache_write": 0, "cache_read": 0, "output": 0})
        s["start"] = min(filter(None, [s["start"], first]), default=None)
        s["end"] = max(filter(None, [s["end"], last]), default=None)
        for model, u in per_msg.values():
            if model and not model.startswith("<"):
                s["models"].add(model)
            s["turns"] += 1
            s["input"] += u.get("input_tokens", 0) or 0
            s["cache_write"] += u.get("cache_creation_input_tokens", 0) or 0
            s["cache_read"] += u.get("cache_read_input_tokens", 0) or 0
            s["output"] += u.get("output_tokens", 0) or 0

    if not sessions:
        sys.exit("no Claude Code session was run inside {}. Pass the directory "
                 "you ran `claude` in.".format(os.path.realpath(args.dir)))

    print("Claude Code sessions run inside {}\n".format(os.path.realpath(args.dir)))
    print("| session | started | model(s) | API calls | input | cache write "
          "| cache read | output |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    tot = {"turns": 0, "input": 0, "cache_write": 0, "cache_read": 0, "output": 0}
    for sid, s in sessions.items():
        print("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            str(sid)[:8], (s["start"] or "?")[:16].replace("T", " "),
            ", ".join(sorted(s["models"])) or "?", s["turns"],
            _fmt(s["input"]), _fmt(s["cache_write"]), _fmt(s["cache_read"]),
            _fmt(s["output"])))
        for k in tot:
            tot[k] += s[k]
    print("| **total** | | | {} | {} | {} | {} | {} |".format(
        tot["turns"], _fmt(tot["input"]), _fmt(tot["cache_write"]),
        _fmt(tot["cache_read"]), _fmt(tot["output"])))
    print("\nSubagent sessions are included. Claude Code deletes logs older "
          "than 30 days by default, so copy them into ai-logs/ now.")
    if args.copy_to:
        _copy(used_files, args.copy_to, base)


# ----------------------------------------------------------------- Codex CLI
def _find_key(obj, key):
    """Every value stored under `key` anywhere inside obj, in order."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == key:
                out.append(v)
            out.extend(_find_key(v, key))
    elif isinstance(obj, list):
        for v in obj:
            out.extend(_find_key(v, key))
    return out


def codex(args):
    base = os.path.expanduser(args.codex_dir)
    files = sorted(glob.glob(os.path.join(base, "**", "*.jsonl"), recursive=True))
    if not files:
        sys.exit("no Codex CLI logs under {}".format(base))
    rows, used = [], []
    for path in files:
        records = list(_read_jsonl(path))
        cwds = [c for c in _find_key(records, "cwd") if isinstance(c, str)]
        if not cwds or not _within(cwds[0], args.dir):
            continue
        totals = [t for t in _find_key(records, "total_token_usage")
                  if isinstance(t, dict)]
        models = {m for m in _find_key(records, "model") if isinstance(m, str)}
        stamps = [t for t in _find_key(records, "timestamp") if isinstance(t, str)]
        if args.since and (max(stamps) if stamps else "") < args.since:
            continue
        used.append(path)
        t = totals[-1] if totals else {}   # running total; the last is final
        rows.append((os.path.basename(path), min(stamps) if stamps else "?",
                     ", ".join(sorted(models)) or "?", t))
    if not rows:
        sys.exit("no Codex session was run inside {}".format(os.path.realpath(args.dir)))
    print("Codex CLI sessions run inside {}\n".format(os.path.realpath(args.dir)))
    print("| session | started | model(s) | input | cached input | output "
          "| reasoning | total |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    keys = ["input_tokens", "cached_input_tokens", "output_tokens",
            "reasoning_output_tokens", "total_tokens"]
    tot = dict.fromkeys(keys, 0)
    for name, start, models, t in rows:
        print("| {} | {} | {} | {} |".format(name[:40], start[:16].replace("T", " "),
                                             models, " | ".join(_fmt(t.get(k, 0) or 0)
                                                                for k in keys)))
        for k in keys:
            tot[k] += t.get(k, 0) or 0
    print("| **total** | | | {} |".format(" | ".join(_fmt(tot[k]) for k in keys)))
    print("\nIf every count is 0, this Codex version logs usage differently: "
          "report the numbers `/status` shows at the end of each session instead.")
    if args.copy_to:
        _copy(used, args.copy_to, base)


# ------------------------------------------------- exact counts from log files
def _load_records(path):
    """Every JSON record in a .jsonl or .json file ([] if it is neither)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return []
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except ValueError:
        pass
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def _dicts(obj):
    if isinstance(obj, dict):
        yield obj
        for v in obj.values():
            yield from _dicts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _dicts(v)


def recorded_usage(path):
    """(tool, {counts}) for a log that records exact usage, else None.

    Knows Claude Code and Codex session files, pi / oh-my-pi session files
    (~/.pi/agent/sessions, ~/.omp/agent/sessions) and Hermes exports.
    """
    recs = _load_records(path)
    if not recs:
        return None
    # Claude Code: one record per content block of a response, same message id.
    per_msg = OrderedDict()
    for d in recs:
        msg = d.get("message") if isinstance(d, dict) else None
        if (isinstance(d, dict) and d.get("type") == "assistant"
                and isinstance(msg, dict) and isinstance(msg.get("usage"), dict)
                and "cache_read_input_tokens" in msg["usage"]):
            per_msg[msg.get("id") or d.get("uuid")] = (msg.get("model", "?"), msg["usage"])
    if per_msg or any(isinstance(d, dict) and d.get("sessionId") for d in recs):
        # (a Claude Code session with no model calls, e.g. one only typed /exit
        # in, records no usage: that is an exact zero, not something to estimate)
        t = OrderedDict([("calls", len(per_msg)), ("input", 0), ("cache write", 0),
                         ("cache read", 0), ("output", 0)])
        models = set()
        for model, u in per_msg.values():
            models.add(model)
            t["input"] += u.get("input_tokens", 0) or 0
            t["cache write"] += u.get("cache_creation_input_tokens", 0) or 0
            t["cache read"] += u.get("cache_read_input_tokens", 0) or 0
            t["output"] += u.get("output_tokens", 0) or 0
        return "Claude Code", t, models
    # pi / oh-my-pi: message.usage = {input, output, cacheRead, cacheWrite,
    # totalTokens, cost: {... same key names, in dollars ...}}.
    pi = []
    models = set()
    for d in recs:
        msg = d.get("message") if isinstance(d, dict) else None
        if isinstance(msg, dict) and isinstance(msg.get("usage"), dict) \
                and "totalTokens" in msg["usage"]:
            pi.append(msg["usage"])
            if msg.get("model"):
                models.add(msg["model"])
    if pi:
        t = OrderedDict([("calls", 0), ("input", 0), ("cache write", 0),
                         ("cache read", 0), ("output", 0), ("cost $", 0.0)])
        for u in pi:
            if not u.get("totalTokens"):
                continue                     # an aborted call
            t["calls"] += 1
            t["input"] += u.get("input", 0) or 0
            t["cache write"] += u.get("cacheWrite", 0) or 0
            t["cache read"] += u.get("cacheRead", 0) or 0
            t["output"] += u.get("output", 0) or 0
            cost = u.get("cost")
            if isinstance(cost, dict):
                t["cost $"] += cost.get("total", 0) or 0
        t["cost $"] = round(t["cost $"], 2)
        return "pi / oh-my-pi", t, models
    # Codex: running totals; the last one is the session's.
    totals = [t for t in _find_key(recs, "total_token_usage") if isinstance(t, dict)]
    if totals:
        last = totals[-1]
        t = OrderedDict((k, last.get(k, 0) or 0) for k in
                        ("input_tokens", "cached_input_tokens", "output_tokens",
                         "reasoning_output_tokens"))
        return "Codex", t, {m for m in _find_key(recs, "model") if isinstance(m, str)}
    # Hermes: one session record with cumulative counters.
    hermes = [d for d in _dicts(recs) if "cache_read_tokens" in d and "input_tokens" in d]
    if hermes:
        last = hermes[-1]
        t = OrderedDict([("input", last.get("input_tokens", 0) or 0),
                         ("cache read", last.get("cache_read_tokens", 0) or 0),
                         ("output", last.get("output_tokens", 0) or 0),
                         ("reasoning", last.get("reasoning_tokens", 0) or 0)])
        return "Hermes", t, {m for m in _find_key(recs, "model") if isinstance(m, str)}
    return None


def exact(args):
    rows, missing = [], []
    for path in args.files:
        r = recorded_usage(path)
        if r:
            rows.append((path, r))
        else:
            missing.append(path)
    for tool in OrderedDict((r[0], None) for _, r in rows):
        mine = [(p, r) for p, r in rows if r[0] == tool]
        keys = list(mine[0][1][1].keys())
        print("\n{} (exact, recorded in the logs)\n".format(tool))
        print("| log | model(s) | " + " | ".join(keys) + " |")
        print("|---|---|" + "---:|" * len(keys))
        tot = OrderedDict((k, 0) for k in keys)
        for path, (_, t, models) in mine:
            print("| {} | {} | {} |".format(os.path.basename(path)[:48],
                                            ", ".join(sorted(models)) or "?",
                                            " | ".join(_fmt(t[k]) if k != "cost $"
                                                       else "{:.2f}".format(t[k])
                                                       for k in keys)))
            for k in keys:
                tot[k] += t[k]
        print("| **total** | | {} |".format(" | ".join(
            _fmt(tot[k]) if k != "cost $" else "{:.2f}".format(tot[k]) for k in keys)))
    if missing:
        print("\nNo recorded usage in: " + ", ".join(missing))
        print("For a saved chat, use `ai_usage.py estimate` on it instead.")


# ------------------------------------------------------------------ estimate
def _visible_text(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    ext = os.path.splitext(path)[1].lower()
    if ext in (".html", ".htm"):
        text = re.sub(r"(?is)<(script|style)\b.*?</\1>", " ", text)
        text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", text))
    elif ext == ".json":
        try:
            data = json.loads(text)
            parts = [p for p in _find_key(data, "parts") if isinstance(p, list)]
            texts = [s for p in parts for s in p if isinstance(s, str)]
            texts += [s for s in _find_key(data, "text") if isinstance(s, str)]
            if texts:
                text = "\n".join(texts)
        except ValueError:
            pass
    return re.sub(r"\s+", " ", text)


def _conversations(data):
    """[[(role, characters), ...] per conversation] from a chat export, or None.

    claude.ai: a conversation {"chat_messages": [...]} or conversations.json
    (a list of them). ChatGPT: conversations.json, each with a "mapping" of
    message nodes. Tool calls, tool results and attachments count: the model
    reads them too.
    """
    convs = []
    for d in _dicts(data):
        if isinstance(d.get("chat_messages"), list):
            msgs = []
            for m in d["chat_messages"]:
                n = len(json.dumps(m.get("content") or m.get("text") or ""))
                n += sum(len(a.get("extracted_content") or "") or (a.get("file_size") or 0)
                         for a in (m.get("attachments") or []) if isinstance(a, dict))
                calls = sum(1 for b in (m.get("content") or [])
                            if isinstance(b, dict) and b.get("type") == "tool_use")
                msgs.append(("assistant" if m.get("sender") == "assistant" else "user",
                             n, calls))
            convs.append(msgs)
        elif isinstance(d.get("mapping"), dict):
            nodes = [v.get("message") for v in d["mapping"].values()
                     if isinstance(v, dict) and isinstance(v.get("message"), dict)]
            nodes.sort(key=lambda m: m.get("create_time") or 0)
            msgs = []
            for m in nodes:
                role = (m.get("author") or {}).get("role", "user")
                n = len(json.dumps(m.get("content") or ""))
                msgs.append(("assistant" if role in ("assistant", "tool") else "user", n, 0))
            convs.append(msgs)
    return convs or None


def _replay(msgs):
    """(calls, characters read, characters written): every model call re-reads
    the whole conversation so far, which is where most of the real usage is."""
    ctx = read = written = calls = 0
    for role, n, tool_calls in msgs:
        if role == "assistant":
            for _ in range(1 + tool_calls):
                calls += 1
                read += ctx
            written += n
        ctx += n
    return calls, read, written


def estimate(args):
    refused = []
    rows = []
    for path in args.files:
        r = recorded_usage(path)
        if r:
            refused.append((path, r[0]))
            continue
        convs = None
        if path.lower().endswith(".json"):
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    convs = _conversations(json.load(f))
            except ValueError:
                convs = None
        if convs:
            calls = read = written = 0
            for msgs in convs:
                c, r_, w = _replay(msgs)
                calls, read, written = calls + c, read + r_, written + w
            rows.append((path, calls, read / 4, written / 4, "replayed"))
        else:
            n = len(_visible_text(path))
            rows.append((path, "?", n / 4, None, "visible text only"))
    if rows:
        print("| transcript | model calls | estimated input | estimated output | method |")
        print("|---|---:|---:|---:|---|")
        ti = to = 0
        for path, calls, i, o, how in rows:
            ti += i
            to += o or 0
            print("| {} | {} | ~{} | {} | {} |".format(
                os.path.basename(path)[:48], calls, _fmt(i),
                "~" + _fmt(o) if o is not None else "(in input)", how))
        print("| **total** | | ~{} | ~{} | |".format(_fmt(ti), _fmt(to)))
        print("\nEstimates at about 4 characters per token. 'replayed' counts the "
              "whole conversation again for every reply, as the model reads it; it "
              "still misses the tool's own system prompt, so it is a lower bound. "
              "'visible text only' counts each word once and is typically 10-100 "
              "times below the real usage of a long session; save the chat as the "
              "tool's JSON export instead if you can. Say 'estimated' when you "
              "report these.")
    for path, tool in refused:
        print("\n{} records exact {} usage; estimating it would undercount it "
              "badly. Run:\n    python3 ai_usage.py exact {}".format(path, tool, path))
    if refused:
        sys.exit(1)


# --------------------------------------------------------------------- split
def split(args):
    """One file per conversation from a claude.ai or ChatGPT conversations.json,
    so the HW ones can go into ai-logs/ whole and the rest stay private."""
    with open(args.export, encoding="utf-8") as f:
        data = json.load(f)
    convs = data if isinstance(data, list) else [data]
    os.makedirs(args.out, exist_ok=True)
    n = 0
    for c in convs:
        if not isinstance(c, dict) or not ("chat_messages" in c or "mapping" in c):
            continue
        title = c.get("name") or c.get("title") or "untitled"
        when = str(c.get("created_at") or c.get("create_time") or "")[:10]
        if when and when[0].isdigit() and "-" not in when:      # ChatGPT: epoch
            import datetime
            when = datetime.datetime.utcfromtimestamp(float(when)).strftime("%Y-%m-%d")
        if args.since and when and when < args.since:
            continue
        slug = re.sub(r"[^A-Za-z0-9]+", "-", title).strip("-")[:60] or "untitled"
        path = os.path.join(args.out, "{}-{}.json".format(when or "undated", slug))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(c, f, ensure_ascii=False, indent=1)
        n += 1
        print("   " + path)
    print("\nwrote {} conversation(s). Keep the ones for this assignment (whole, "
          "not trimmed) and delete the rest before you submit.".format(n))


# ---------------------------------------------------------------------- show
def _as_text(v):
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        return "\n".join(_as_text(x) for x in v)
    if isinstance(v, dict):
        for k in ("text", "content", "output", "result"):
            if k in v:
                return _as_text(v[k])
    return json.dumps(v, ensure_ascii=False, indent=1)


def _blocks(content):
    """[(kind, text)] from any tool's message content."""
    if isinstance(content, str):
        return [("text", content)] if content.strip() else []
    out = []
    for b in content if isinstance(content, list) else []:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t in ("text", "input_text", "output_text"):
            out.append(("text", b.get("text", "")))
        elif t in ("thinking", "reasoning"):
            out.append(("thinking", b.get("thinking") or _as_text(b.get("summary"))))
        elif t in ("tool_use", "toolCall", "function_call"):
            args = b.get("input") or b.get("arguments") or {}
            out.append(("tool call", "{}\n{}".format(
                b.get("name", "tool"), args if isinstance(args, str)
                else json.dumps(args, ensure_ascii=False, indent=1))))
        elif t in ("tool_result", "toolResult", "function_call_output"):
            out.append(("tool result", _as_text(b.get("content") or b.get("output"))))
        elif t == "image":
            out.append(("text", "[image]"))
    return out


def conversation(path):
    """[(role, timestamp, [(kind, text)])] for a log in any format ai_usage
    knows: Claude Code, Codex, pi / oh-my-pi, Hermes, claude.ai, ChatGPT."""
    recs = _load_records(path)
    turns = []
    for d in recs:
        if not isinstance(d, dict):
            continue
        if isinstance(d.get("chat_messages"), list):             # claude.ai
            for m in d["chat_messages"]:
                parts = _blocks(m.get("content")) or _blocks(m.get("text") or "")
                for a in m.get("attachments") or []:
                    parts.append(("attachment", a.get("extracted_content") or
                                  a.get("file_name") or "(attachment)"))
                turns.append(("user" if m.get("sender") == "human" else "assistant",
                              m.get("created_at", ""), parts))
            continue
        if isinstance(d.get("mapping"), dict):                    # ChatGPT
            nodes = [v.get("message") for v in d["mapping"].values()
                     if isinstance(v, dict) and isinstance(v.get("message"), dict)]
            for m in sorted(nodes, key=lambda m: m.get("create_time") or 0):
                c = m.get("content") or {}
                turns.append(((m.get("author") or {}).get("role", "?"),
                              str(m.get("create_time") or ""),
                              [("text", _as_text(c.get("parts") or c.get("text")))]))
            continue
        if isinstance(d.get("messages"), list) and "session_key" in d or \
                (isinstance(d.get("messages"), list) and "cache_read_tokens" in d):
            for m in d["messages"]:                                # Hermes
                parts = []
                if m.get("reasoning_content") or m.get("reasoning"):
                    parts.append(("thinking", _as_text(m.get("reasoning_content")
                                                       or m.get("reasoning"))))
                role = m.get("role", "?")
                if role == "tool":
                    parts.append(("tool result", _as_text(m.get("content"))))
                else:
                    parts += _blocks(m.get("content"))
                for tc in m.get("tool_calls") or []:
                    f = tc.get("function", tc) if isinstance(tc, dict) else {}
                    parts.append(("tool call", "{}\n{}".format(
                        f.get("name", "tool"), _as_text(f.get("arguments")))))
                turns.append((role, str(m.get("timestamp", "")), parts))
            continue
        msg = d.get("message") if isinstance(d.get("message"), dict) else None
        if msg is not None and d.get("isMeta"):
            continue
        if msg is not None:                                        # Claude Code, pi
            role = msg.get("role") or d.get("type", "?")
            if role in ("user", "assistant", "toolResult", "developer", "system"):
                parts = _blocks(msg.get("content"))
                if role == "toolResult":
                    parts = [("tool result", _as_text(msg.get("content")))]
                if parts:
                    turns.append((role, d.get("timestamp", ""), parts))
            continue
        p = d.get("payload") if isinstance(d.get("payload"), dict) else None
        if p and p.get("type") in ("message", "function_call", "function_call_output",
                                   "reasoning"):                   # Codex
            if p.get("type") == "message":
                parts = _blocks(p.get("content"))
            else:
                parts = _blocks([p])
            if parts:
                turns.append((p.get("role", "assistant"), d.get("timestamp", ""), parts))
    return turns


def _when(ts):
    """ISO text from an ISO string or an epoch number (Hermes, ChatGPT)."""
    try:
        f = float(ts)
    except (TypeError, ValueError):
        return str(ts or "")[:19].replace("T", " ")
    import datetime
    if f > 1e12:
        f /= 1000.0
    return datetime.datetime.fromtimestamp(f, datetime.timezone.utc).strftime(
        "%Y-%m-%d %H:%M:%S")


def _render_html(path, turns):
    esc = html.escape
    turns = [(r, t, [(k, x) for k, x in parts if (x or "").strip()])
             for r, t, parts in turns]
    turns = [t for t in turns if t[2]]
    out = ["<!doctype html><meta charset='utf-8'><title>{}</title>".format(
        esc(os.path.basename(path))),
        "<style>body{font:14px/1.45 -apple-system,Segoe UI,sans-serif;max-width:"
        "960px;margin:2em auto;padding:0 16px;background:#fcfcfb;color:#111}"
        ".t{border-left:4px solid #ccc;margin:1em 0;padding:.2em .8em}"
        ".user{border-color:#2a78d6;background:#eef4fc}.assistant{border-color:#888}"
        ".h{font-size:12px;color:#666}pre{white-space:pre-wrap;word-break:break-word;"
        "margin:.3em 0}details{margin:.3em 0}summary{cursor:pointer;color:#555;"
        "font-size:12px}</style>",
        "<h1>{}</h1><p class=h>{} turns. Thinking, tool calls and tool results are "
        "folded; click to open.</p>".format(esc(os.path.basename(path)), len(turns))]
    for role, ts, parts in turns:
        cls = "user" if role in ("user", "human") else "assistant" \
            if role == "assistant" else "other"
        out.append("<div class='t {}'><div class=h>{} {}</div>".format(
            cls, esc(role), esc(_when(ts))))
        for kind, text in parts:
            if kind == "text":
                out.append("<pre>{}</pre>".format(esc(text)))
            else:
                first = text.strip().splitlines()[0][:90] if text.strip() else ""
                out.append("<details><summary>{}: {}</summary><pre>{}</pre></details>"
                           .format(esc(kind), esc(first), esc(text)))
        out.append("</div>")
    return "\n".join(out)


def show(args):
    files = []
    for p in args.paths:
        if os.path.isdir(p):
            for dp, _, fn in os.walk(p):
                files += [os.path.join(dp, f) for f in sorted(fn)
                          if f.lower().endswith((".jsonl", ".json"))]
        else:
            files.append(p)
    os.makedirs(args.out, exist_ok=True)
    index = ["<!doctype html><meta charset='utf-8'><title>AI logs</title>"
             "<style>body{font:14px -apple-system,sans-serif;max-width:960px;"
             "margin:2em auto;padding:0 16px}</style><h1>AI logs</h1><ul>"]
    for i, p in enumerate(files, 1):
        turns = conversation(p)
        name = "{:03d}-{}.html".format(i, re.sub(r"[^A-Za-z0-9._-]+", "_",
                                                 os.path.basename(p))[-80:])
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write(_render_html(p, turns))
        index.append("<li><a href='{}'>{}</a> ({} turns)</li>".format(
            html.escape(name), html.escape(os.path.relpath(p)), len(turns)))
        print("   {}  ({} turns)".format(os.path.join(args.out, name), len(turns)))
    index.append("</ul>")
    with open(os.path.join(args.out, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(index))
    print("\nopen " + os.path.join(args.out, "index.html"))


# --------------------------------------------------------------------- check
CLAUDE_AI_ROOT = "00000000-0000-4000-8000-000000000000"


def check_log(path):
    """Problems that suggest a log is not the complete, unedited session."""
    probs = []
    recs = _load_records(path)
    convs = []
    for d in _dicts(recs):
        if isinstance(d.get("chat_messages"), list):
            convs.append(d["chat_messages"])
    for msgs in convs:
        if not msgs:
            probs.append("an empty conversation")
            continue
        first, last = msgs[0], msgs[-1]
        if first.get("sender") == "assistant":
            probs.append("starts with an assistant reply: the request that "
                         "started it has been cut")
        elif first.get("parent_message_uuid") not in (None, "", CLAUDE_AI_ROOT):
            probs.append("first message has a parent that is not in the file: "
                         "earlier messages have been cut")
        last_text = (last.get("text") or "").strip().lower()
        if last.get("sender") == "human":
            probs.append("ends on your message with no reply: later messages "
                         "may have been cut"
                         + (" (it ends on \"{}\")".format(last_text[:20])
                            if last_text else ""))
        empty = sum(1 for m in msgs
                    if not (m.get("text") or "").strip() and not m.get("content")
                    and not m.get("attachments") and not m.get("files"))
        if empty:
            probs.append("{} message(s) with no content".format(empty))
    if not convs:
        # Agent logs: each record points at its parent; the first one's parent
        # must not be missing, and the last prompt typed should have an answer.
        bad = _unparseable_lines(path)
        if bad:
            probs.append("{} line(s) are not valid JSON: edited by hand, or "
                         "damaged by a find-and-replace".format(bad))
        ids = {d.get("id") or d.get("uuid") for d in recs if isinstance(d, dict)}
        linked = [d for d in recs if isinstance(d, dict)
                  and (d.get("parentId") or d.get("parentUuid"))]
        orphans = [d for d in linked
                   if (d.get("parentId") or d.get("parentUuid")) not in ids]
        if not bad and (len(orphans) > 1 or (orphans and orphans[0] is not linked[0])):
            probs.append("{} record(s) point at a parent that is not in the "
                         "file: part of the session is missing".format(len(orphans)))
        last = None
        for d in recs:
            if not isinstance(d, dict) or d.get("isMeta"):
                continue
            msg = d.get("message") if isinstance(d.get("message"), dict) else {}
            role = msg.get("role") or d.get("type")
            if role == "assistant":
                last = "assistant"
            elif role == "user" and _is_typed_prompt(msg.get("content")):
                last = "user"
        if last == "user":
            probs.append("the last prompt has no reply after it: later messages "
                         "may have been cut")
    return probs


def _unparseable_lines(path):
    if not path.lower().endswith(".jsonl"):
        return 0
    n = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.strip():
                try:
                    json.loads(line)
                except ValueError:
                    n += 1
    return n


def _is_typed_prompt(content):
    """A message the person typed, not a tool result or a slash-command echo."""
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        if any(isinstance(b, dict) and b.get("type") in ("tool_result", "toolResult")
               for b in content):
            return False
        text = " ".join(b.get("text", "") for b in content
                        if isinstance(b, dict)).strip()
    else:
        return False
    return bool(text) and not text.startswith(("<command-", "<local-command",
                                               "<system-reminder", "Caveat:"))


def check(args):
    bad = 0
    for path in args.files:
        probs = check_log(path)
        if probs:
            bad += 1
            print("{}:".format(path))
            for p in probs:
                print("   - " + p)
        else:
            print("{}: looks complete".format(path))
    if bad:
        print("\nThe handout asks for complete, unedited logs. If one of these is "
              "flagged because the chat also covered other work, submit it whole "
              "and say in your README which messages are for this assignment.")
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="See AI-LOGS.md for tool-by-tool instructions.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("claude-code", help="Claude Code sessions (~/.claude/projects)")
    c.add_argument("dir", nargs="?", default=".",
                   help="count sessions whose working directory was inside this")
    c.add_argument("--copy-to", help="also copy the session logs here")
    c.add_argument("--since", help="only sessions active on or after this date "
                                   "(YYYY-MM-DD)")
    c.add_argument("--claude-dir", default="~/.claude/projects")
    c.set_defaults(fn=claude_code)

    x = sub.add_parser("codex", help="OpenAI Codex CLI sessions (~/.codex/sessions)")
    x.add_argument("dir", nargs="?", default=".")
    x.add_argument("--copy-to")
    x.add_argument("--since")
    x.add_argument("--codex-dir", default="~/.codex/sessions")
    x.set_defaults(fn=codex)

    g = sub.add_parser("exact", help="exact counts recorded in agent log files "
                                     "(Claude Code, Codex, pi / oh-my-pi, Hermes)")
    g.add_argument("files", nargs="+")
    g.set_defaults(fn=exact)

    e = sub.add_parser("estimate", help="estimate tokens in saved chats that "
                                        "record no counts (claude.ai, ChatGPT, ...)")
    e.add_argument("files", nargs="+")
    e.set_defaults(fn=estimate)

    sp = sub.add_parser("split", help="one file per chat from a claude.ai or "
                                      "ChatGPT conversations.json export")
    sp.add_argument("export")
    sp.add_argument("--out", default="ai-logs/chats")
    sp.add_argument("--since", help="only chats started on or after YYYY-MM-DD")
    sp.set_defaults(fn=split)

    sh = sub.add_parser("show", help="readable HTML of any log (files or "
                                     "folders), to read before submitting or marking")
    sh.add_argument("paths", nargs="+")
    sh.add_argument("--out", default="ai-logs-html")
    sh.set_defaults(fn=show)

    k = sub.add_parser("check", help="flag logs that look cut or edited; run it "
                                     "on ai-logs/* before you submit")
    k.add_argument("files", nargs="+")
    k.set_defaults(fn=check)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

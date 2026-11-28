"""Mode-switch prefix test: the same tools behind two modes' system prompts (zoocode's senior and code), each with
its own head pinned by strata_prefix {message:0, chars}. Usage: toolstest.py PORT TAG where TAG is S1, C1, S2, ...
(mode letter + question number); a TAG ending in "h" keeps the same chat history (a mode switch mid-chat)."""
import json
import random
import sys
import time
import urllib.request

WORDS = ("module function request cache buffer token layer kernel stream index branch commit "
         "parser schema router handler config record vector matrix thread socket packet driver "
         "service client server window panel widget theme storage journal manifest prefix").split()


def text(seed, n_words):
    r = random.Random(seed)
    out = []
    for i in range(n_words):
        out.append(r.choice(WORDS) + (str(r.randint(0, 999)) if r.random() < 0.3 else ""))
        if i % 14 == 13:
            out.append(".\n")
    return " ".join(out)


TOOLS = [{"type": "function", "function": {
    "name": f"tool_{k}", "description": text(100 + k, 180),
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": text(200 + k, 12)},
                                                    "content": {"type": "string"}},
                   "required": ["path"]}}} for k in range(15)]
HEADS = {"S": "You are the senior architect. Plan before you write.\n" + text(11, 2400),
         "C": "You are the code mode. Write the code.\n" + text(12, 1800),
         "A": "You are the ask mode. Answer the question.\n" + text(13, 2000)}
TAIL = "WORKSPACE (repo alpha):\n" + text(2, 1200)
HISTORY = [{"role": "user", "content": "Look at the parser module."},
           {"role": "assistant", "content": "The parser module reads the schema and builds the router table."}]

port, tag = sys.argv[1], sys.argv[2]
mode, q = tag[0], tag[1:]
msgs = [{"role": "system", "content": HEADS[mode] + TAIL}]
if q.endswith("h"):
    msgs += HISTORY
msgs.append({"role": "user", "content": f"Question {q} in mode {mode}: name one word from the rules."})
body = {
    "model": "x",
    "messages": msgs,
    "tools": TOOLS,
    "max_tokens": 8,
    "temperature": 0,
    "stream": False,
    "strata_prefix": {"message": 0, "chars": len(HEADS[mode])},
}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=1800) as r:
    resp = json.load(r)
print(f"{tag}: {time.time() - t0:.1f}s usage={resp.get('usage')}")

"""Two-workspace prefix test: a shared head pinned with strata_prefix {message:0, chars}, each
workspace's own system-prompt tail after it (Zoo-Code's deep layout). Usage: roottest.py PORT TAG
where TAG is A1, B1, A2, ... (workspace letter + question number)."""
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


HEAD = "You are a coding agent. Shared rules follow.\n" + text(1, 3200)
TAILS = {"A": "WORKSPACE A (repo alpha):\n" + text(2, 2200), "B": "WORKSPACE B (repo beta):\n" + text(3, 2200)}

port, tag = sys.argv[1], sys.argv[2]
ws, q = tag[0], tag[1:]
body = {
    "model": "x",
    "messages": [{"role": "system", "content": HEAD + TAILS[ws]},
                 {"role": "user", "content": f"Question {q} for workspace {ws}: name one word from the rules."}],
    "max_tokens": 8,
    "temperature": 0,
    "stream": False,
    "strata_prefix": {"message": 0, "chars": len(HEAD)},
}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.time()
with urllib.request.urlopen(req, timeout=1800) as r:
    resp = json.load(r)
print(f"{tag}: {time.time() - t0:.1f}s usage={resp.get('usage')}")

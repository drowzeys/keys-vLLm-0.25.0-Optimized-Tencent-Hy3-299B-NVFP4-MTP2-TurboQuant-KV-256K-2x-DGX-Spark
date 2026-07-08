import json, time, threading, urllib.request, random, string
URL = "http://10.100.10.1:8000/v1/chat/completions"
MET = "http://10.100.10.1:8000/metrics"

def req(msgs, max_tok=256, tools=None):
    b = {"model": "hy3-025", "messages": msgs, "max_tokens": max_tok, "temperature": 0.0}
    if tools: b["tools"] = tools
    r = urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"})
    t0 = time.time(); resp = json.load(urllib.request.urlopen(r, timeout=1800)); dt = time.time() - t0
    return dt, resp["usage"], resp["choices"][0]["message"]

def metrics():
    out = {}
    for line in urllib.request.urlopen(MET, timeout=10).read().decode().splitlines():
        for k in ("num_drafts_total", "num_draft_tokens_total", "num_accepted_tokens_total"):
            if k in line and not line.startswith("#"):
                out[k] = float(line.rsplit(" ", 1)[1])
        if "accepted_tokens_per_pos_total" in line and not line.startswith("#"):
            pos = line.split('position="')[1].split('"')[0]
            out[f"pos{pos}"] = float(line.rsplit(" ", 1)[1])
    return out

req([{"role": "user", "content": "Say OK."}], 16)  # warmup
d, u, m = req([{"role": "user", "content": "What is 847*293?"}], 256)
print("coherence:", (m.get("content") or "")[-40:].strip())

tools = [{"type": "function", "function": {"name": "route_task", "description": "Route a task",
          "parameters": {"type": "object", "properties": {"agent": {"type": "string"}, "task": {"type": "string"}},
                         "required": ["agent", "task"]}}}]
d, u, m = req([{"role": "user", "content": "Delegate: write a CSV parser."}], 1024, tools)
print("tool_call:", "OK" if m.get("tool_calls") else "FAIL")

m0 = metrics()
for i in range(3):
    d, u, _ = req([{"role": "user", "content": f"Write a detailed essay on subject {i}: the history of computing."}], 512)
    print(f"C1 r{i+1}: {u['completion_tokens']/d:.1f} tok/s ({u['completion_tokens']} tok, {d:.1f}s)")
m1 = metrics()
dd = m1.get("num_draft_tokens_total", 0) - m0.get("num_draft_tokens_total", 0)
da = m1.get("num_accepted_tokens_total", 0) - m0.get("num_accepted_tokens_total", 0)
dn = m1.get("num_drafts_total", 0) - m0.get("num_drafts_total", 0)
p0 = m1.get("pos0", 0) - m0.get("pos0", 0); p1 = m1.get("pos1", 0) - m0.get("pos1", 0)
if dd: print(f"MTP: accept {100*da/dd:.1f}% | mean accepted len {1+da/dn:.2f} | pos0 {p0/dn:.2f} pos1 {p1/dn:.2f}")

for c in (2, 4):
    res = []
    def w(i):
        t, uu, _ = req([{"role": "user", "content": f"Write a detailed plan for project #{i}."}], 512)
        res.append(uu["completion_tokens"])
    t0 = time.time(); ths = [threading.Thread(target=w, args=(i,)) for i in range(c)]
    [x.start() for x in ths]; [x.join() for x in ths]
    wall = time.time() - t0
    print(f"C{c}: {sum(res)/wall:.1f} tok/s agg ({sum(res)/wall/c:.1f}/req)")

def ttft(nrep):
    salt = "".join(random.choices(string.ascii_lowercase, k=10))
    d, u, _ = req([{"role": "user", "content": f"[{salt}] " + ("Systems design paragraph about consensus. " * nrep) + " Reply OK."}], 8)
    return d, u["prompt_tokens"]
for lbl, n in (("8K", 1000), ("24K", 3000)):
    d, pt = ttft(n); print(f"TTFT ~{lbl} ({pt} tok): {d:.2f}s")

sysp = "You are an orchestration router. " + ("Route tasks well. " * 600)
d1, _, _ = req([{"role": "system", "content": sysp}, {"role": "user", "content": "Task A: which agent? one word."}], 8)
d2, _, _ = req([{"role": "system", "content": sysp}, {"role": "user", "content": "Task B: which agent? one word."}], 8)
print(f"prefix cache: cold {d1:.2f}s -> warm {d2:.2f}s ({100*(1-d2/d1):.0f}% cut)")

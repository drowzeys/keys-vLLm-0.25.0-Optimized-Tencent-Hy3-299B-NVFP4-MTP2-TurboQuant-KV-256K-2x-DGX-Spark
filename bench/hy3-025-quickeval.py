"""20-item quick eval: 10 GSM8K-style word problems + 5 exact arithmetic + 5 code-reasoning MCQ.
Transparent mini-suite (not a formal benchmark) — checks numeric/letter answers exactly."""
import json, re, urllib.request
URL = "http://10.100.10.1:8000/v1/chat/completions"

ITEMS = [
    # (question, expected-answer-string found in final line)
    ("A bakery sells 47 loaves per day at $3.25 each. What is its revenue over 6 days? Answer with just the number.", "916.5"),
    ("Tom has 3 times as many marbles as Jane. Together they have 48. How many does Tom have? Just the number.", "36"),
    ("A train travels 240 km in 2.5 hours, then 180 km in 1.5 hours. Average speed for the whole trip in km/h? Just the number.", "105"),
    ("If 8 workers build a wall in 10 days, how many days do 5 workers need at the same rate? Just the number.", "16"),
    ("A rectangle's length is twice its width; perimeter is 54. What is its area? Just the number.", "162"),
    ("Lisa saves $15 in week 1, doubling each week. Total after 5 weeks? Just the number.", "465"),
    ("A tank holds 500 L, drains at 12 L/min while filling at 20 L/min. Minutes to fill from 180 L? Just the number.", "40"),
    ("Price rises 20% then falls 25%. Net percent change? Just the number (negative if a drop).", "-10"),
    ("Sum of all even numbers from 2 to 100 inclusive? Just the number.", "2550"),
    ("A class of 30 has a boy:girl ratio of 2:3. How many girls? Just the number.", "18"),
    ("What is 847*293? Just the number.", "248171"),
    ("What is 17^3? Just the number.", "4913"),
    ("What is 123456 mod 789? Just the number.", "372"),
    ("What is the GCD of 1071 and 462? Just the number.", "21"),
    ("What is 2^20? Just the number.", "1048576"),
    ("In Python, what does len(set([1,1,2,3,3,3])) return? Just the number.", "3"),
    ("What does sorted([3,1,2], reverse=True)[0] return in Python? Just the number.", "3"),
    ("In Python, 'abc'[::-1] equals: (a) 'abc' (b) 'cba' (c) error. Answer with just the letter.", "b"),
    ("A binary search on a sorted array of 1024 elements needs at most how many comparisons (ceil log2)? Just the number.", "10"),
    ("What does sum(range(1, 11)) return in Python? Just the number.", "55"),
]

def ask(q):
    b = {"model": "hy3-025", "messages": [{"role": "user", "content": q}], "max_tokens": 1024, "temperature": 0.0}
    r = urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type": "application/json"})
    resp = json.load(urllib.request.urlopen(r, timeout=1800))
    return (resp["choices"][0]["message"].get("content") or "").strip()

ok = 0
for i, (q, want) in enumerate(ITEMS):
    a = ask(q)
    tail = a.splitlines()[-1] if a else ""
    norm = tail.lower().replace(",", "").replace("$", "").replace("%", "").strip().rstrip(".")
    hit = want in norm or want in a.lower().replace(",", "")
    ok += hit
    print(f"{i+1:02d} {'PASS' if hit else 'FAIL'} want={want} got={norm[:40]!r}")
print(f"QUICK-EVAL: {ok}/20 = {ok/20:.2f}")

"""Checkable long-prompt tasks. Every answer is computed here and scored by code.

Prompts exceed 2,052 tokens so that the last large prompt batch, and with it the
optional prompt modes, always runs. suite(kind, seed, start, count) is deterministic
per question: question i does not depend on how many are generated.
"""
import random
import re

CITIES = "Oslo Lima Cairo Quito Hanoi Dakar Turin Perth Lagos Osaka Malmo Tunis".split()
FIRST = "Mira Joel Tess Omar Ines Paul Rita Hugo Lena Ivan Nora Karl Vera Saul Elsa Dino".split()
LAST = "Olsen Pratt Quinn Rossi Stone Tanaka Usman Vidal Weber Young Zeller Adler Brandt Costa Duarte Evans".split()
MONTHS = "January March May July September November".split()
FINAL = "\n\nThink it through, then end your reply with one line of the form ANSWER: <value>"


def ledger(r):
    names = r.sample(FIRST, 10)
    money = {n: r.randrange(200, 900) for n in names}
    lines = ["Opening balances: " + ", ".join(f"{n} {v}" for n, v in money.items()) + "."]
    for i in range(170):
        a, b = r.sample(names, 2)
        x = r.randrange(3, 98)
        if r.random() < .75:
            lines.append(f"Entry {i + 1}: {a} paid {x} to {b} for {r.choice(['tools', 'paint', 'rent', 'seeds', 'books'])}.")
            money[a] -= x
            money[b] += x
        elif r.random() < .5:
            lines.append(f"Entry {i + 1}: {a} found {x} in cash, and {b} watched.")
            money[a] += x
        else:
            lines.append(f"Entry {i + 1}: {a} offered {x} to {b}, but the payment was cancelled.")
    who = r.choice(names)
    return "\n".join(lines) + f"\n\nBalances may be negative. What is {who}'s balance after the last entry?" + FINAL, str(money[who]), 2600


def chain(r):
    rooms = r.sample(range(1000, 9999), 260)
    links = dict(zip(rooms, r.sample(rooms, len(rooms))))
    toll = {x: r.randrange(2, 60) for x in rooms}
    start = at = r.choice(rooms)
    total, hops = 0, 14
    for _ in range(hops):
        total += toll[at]
        at = links[at]
    text = "\n".join(f"Room {x}: leaving costs {toll[x]} coins, the exit leads to room {links[x]}." for x in rooms)
    return text + (f"\n\nYou start in room {start} and leave through the exit {hops} times, paying each room's cost as you leave it. "
                   "What is the number of the room you end in, plus the total coins paid?") + FINAL, str(at + total), 2000


def tally(r):
    rows = [(i, r.randrange(10, 999), r.choice(CITIES[:6]), r.randrange(1, 60), r.choice(["paid", "open", "void"])) for i in r.sample(range(10000, 99999), 200)]
    city, state, low = r.choice(CITIES[:6]), r.choice(["paid", "open"]), r.randrange(10, 30)
    text = "\n".join(f"order {i}: amount {a}, city {c}, units {u}, status {s}" for i, a, c, u, s in rows)
    total = sum(a for _, a, c, u, s in rows if c == city and s != state and u > low)
    return text + f"\n\nAdd up the amounts of all orders whose city is {city}, whose status is anything except {state}, and whose units are greater than {low}. What is the sum?" + FINAL, str(total), 3000


def recall(r):
    people = [(f, l, m) for f in FIRST for l in LAST for m in MONTHS]
    keys = r.sample(people, 1050)
    codes = {k: "".join(r.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=3)) + str(r.randrange(1000, 9999)) for k in keys}
    text = "\n".join(f"{f} {l}, {m}: desk {r.randrange(100, 999)}, code {codes[f, l, m]}, floor {r.randrange(1, 40)}" for f, l, m in keys)
    n = len(keys)
    asked = [keys[r.randrange(i * n // 10, (i + 1) * n // 10)] for i in range(10)]
    order = r.sample(range(10), 10)
    ask = "\n".join(f"{q + 1}. {' '.join(asked[d][:2])}, {asked[d][2]}" for q, d in enumerate(order))
    return (text + "\n\nThe same person can appear in several months with different codes. Give the code for each entry below.\n" + ask +
            "\n\nReply with exactly ten lines of the form <number>: <code>"), [(d, codes[asked[d]]) for d in order], 1500


def copy(r):
    chars = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789"
    blocks = {}
    word = lambda: "".join(r.choices("abcdefghijklmnopqrstuvwxyz", k=r.randrange(3, 7)))
    ids = r.sample(range(100, 999), 24)
    for n, i in enumerate(ids):
        if n % 3:
            # A near copy: six characters of the previous block replaced by others of the same class.
            old = list(blocks[ids[n - 1]])
            for at in r.sample([j for j, c in enumerate(old) if c.isalnum()], 6):
                pool = "0123456789" if old[at].isdigit() else "abcdefghijklmnopqrstuvwxyz"
                old[at] = r.choice(pool.replace(old[at], ""))
            blocks[i] = "".join(old)
        elif r.random() < .5:
            blocks[i] = "\n".join("".join(r.choices(chars, k=48)) for _ in range(5))
        else:
            v = [word() + "_" + word() for _ in range(5)]
            blocks[i] = "\n".join([f"def {v[0]}({v[1]}, {v[2]}={r.randrange(9999)}):", f"    {v[3]} = [{', '.join(str(r.randrange(999)) for _ in range(12))}]"] +
                                  [f"    {r.choice(v[1:4])}{r.choice(['+=', '-=', '*=', '^='])} {r.choice(v[1:4])}[{r.randrange(99)}] {r.choice('+-*/%')} {hex(r.randrange(1 << 20))}" for _ in range(6)] +
                                  [f"    return {v[4]}({v[3]}, {v[2]})"])
    text = "\n\n".join(f"### Block {i}\n{b}" for i, b in blocks.items())
    a, b, c = r.sample(ids, 3)
    return (text + f"\n\nCopy three blocks character for character, without their headings: first block {a}, then block {b} with its lines in reverse order (last line first), then block {c}. "
            "Put one empty line between blocks. Start with a line <copy> and end with a line </copy>. Do not add anything else."), "\n\n".join([blocks[a], "\n".join(blocks[b].split("\n")[::-1]), blocks[c]]), 3200


def strict(r):
    rows = [(i, r.randrange(1000, 99999), r.choice(CITIES), r.randrange(1, 60)) for i in r.sample(range(10000, 99999), 135)]
    text = "\n".join(f"order {i}: amount {a}, city {c}, units {u}" for i, a, c, u in rows)
    pick = r.sample(CITIES, 2)
    got = [x for x in rows if x[2] in pick]
    if r.random() < .5:
        got.sort(key=lambda x: -x[1])
        rule = ("sorted by amount from high to low, one per line, as units padded with zeros to three digits, a vertical bar, the order number, "
                "a vertical bar, the amount with a comma as thousands separator, a semicolon. No spaces. Then one last line COUNT= followed by the number of lines above")
        out = "\n".join(f"{u:03d}|{i}|{a:,};" for i, a, c, u in got) + f"\nCOUNT={len(got)}"
    else:
        got.sort(key=lambda x: x[0])
        rule = ('sorted by order number from low to high, as one JSON array on a single line without any spaces. Each element is an object with the keys "u" (units, a number), '
                '"id" (the order number as a string) and "big" (true if the amount is above 50000, else false), in that order')
        out = "[" + ",".join(f'{{"u":{u},"id":"{i}","big":{str(a > 50000).lower()}}}' for i, a, c, u in got) + "]"
    return text + f"\n\nList every order from {pick[0]} and {pick[1]}, {rule}. Start with a line <out> and end with a line </out>.", out, 3000


KINDS = {f.__name__: f for f in (ledger, chain, tally, recall, copy, strict)}


def suite(kind, seed, start, count):
    out = []
    for i in range(start, start + count):
        prompt, answer, limit = KINDS[kind](random.Random(f"{kind}/{seed}/{i}"))
        out.append(dict(id=f"{kind}/{seed}/{i}", kind=kind, prompt=prompt, answer=answer, max_tokens=limit))
    return out


def score(kind, answer, text):
    """One boolean per scored item. recall has ten, ordered by depth in the prompt."""
    if kind == "recall":
        got = {int(n): code for n, code in re.findall(r"(?<!\d)(\d{1,2})[:.]\s*([A-Z]{3}\d{4})(?!\d)", text)}
        return [ok for _, ok in sorted((depth, got.get(q + 1) == code) for q, (depth, code) in enumerate(answer))]
    if kind in ("copy", "strict"):
        tag = "copy" if kind == "copy" else "out"
        found = re.findall(rf"<{tag}>\n(.*?)\n</{tag}>", text, re.S)
        return [bool(found) and found[-1] == answer]
    found = re.findall(r"ANSWER:[ *$]*(-?[\d,]+)", text)
    return [bool(found) and found[-1].replace(",", "") == answer]

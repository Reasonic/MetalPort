"""Harder questions about long texts, to compare the answers of a rounding Muse build with those of llama.cpp.

Each text has about 3,500 tokens: a staff register, orders, swaps, rooms and small programs. The questions need a few steps,
but the answer is a single word or number, given at once. So one reading serves about 20 questions, and hundreds of answers take
minutes instead of hours. Questions and answers are computed here and every text is new, so none can be in the training data.
t_muse_questions.cpp judges the answers.

The plan is fixed before any measurement:
  pilot   PILOT texts with every kind at three levels, read by the exact build only. For each kind the level whose share of right
          answers is nearest to 65% is used. A kind that stays outside 20 to 95% is left out.
  main    TEXTS other texts, ASKS questions for each kind, read by the exact build and by the arms
  pass    the lost share of right answers is below LIMIT points with 95% confidence (one-sided, texts as the unit), for at least
          600 questions
  sense   museFlat1 rounds all inputs of a token with one scale and failed the perplexity limit. If the test does not give it a
          lower probability of the right answers either, a pass only excludes heavy damage.
"""
import json
import math
from pathlib import Path
import random
import statistics
import tempfile

from .t_quality_tasks import CITIES, FIRST, LAST, MONTHS

PILOT, TEXTS, ASKS, BLOCK, LIMIT = 8, 40, 3, 10, 3.0
EXACT = "museLong"
ITEMS = "lamp drum kite rope vase coin bell harp mask fork sled comb".split()


def text(seed, index):
    """The facts of one text, and the text itself."""
    r = random.Random(f"muse-questions/{seed}/{index}")
    people = r.sample([f"{a} {b}" for a in FIRST for b in LAST], 14)
    # Everybody appears in three months, so a name alone does not lead to the right line.
    keys = [(p, m) for p in people for m in r.sample(MONTHS, 3)]
    r.shuffle(keys)
    codes = ["".join(r.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=3)) + str(n) for n in r.sample(range(1000, 9999), len(keys))]
    staff = {k: dict(desk=d, code=c, floor=r.randrange(1, 40)) for k, c, d in zip(keys, codes, r.sample(range(100, 999), len(keys)))}
    cities = r.sample(CITIES, 6)
    where = [c for c, n in zip(cities, (3, 4, 6, 8, 11, 13)) for _ in range(n)]
    r.shuffle(where)
    orders = [dict(id=i, amount=a, city=c, units=r.randrange(2, 60), status=r.choice(["paid", "open", "void"]))
              for i, a, c in zip(r.sample(range(10000, 99999), 45), r.sample(range(100, 999), 45), where)]
    names = r.sample(FIRST, 12)
    start = dict(zip(names, r.sample(ITEMS, 12)))
    swaps = [r.sample(names, 2) for _ in range(30)]
    rooms = r.sample(range(1000, 9999), 32)
    exits = dict(zip(rooms, rooms[1:] + rooms[:1]))
    programs = {}
    for name in r.sample(range(100, 999), 12):
        steps = []
        for _ in range(len(programs)%3 + 2):
            steps.append(r.choice([f"x = x + {r.randrange(3, 30)}", f"x = x * {r.randrange(2, 6)}", "x = x + y", f"x = x - {r.randrange(3, 20)}", "y = y + x",
                                   f"if x > {r.randrange(10, 60)}: x = x - {r.randrange(5, 30)}", f"if y < {r.randrange(5, 40)}: x = x + {r.randrange(2, 20)}"]))
        programs[f"f{name}"] = steps
    parts = ["Staff register", *(f"{p}, {m}: desk {v['desk']}, code {v['code']}, floor {v['floor']}" for (p, m), v in staff.items()),
             "", "Orders", *(f"order {o['id']}: amount {o['amount']}, city {o['city']}, units {o['units']}, status {o['status']}" for o in orders),
             "", "Swaps", "At the start " + ", ".join(f"{n} holds the {i}" for n, i in start.items()) + ".",
             *(f"Step {i}: {a} and {b} swap what they hold." for i, (a, b) in enumerate(swaps, 1)),
             "", "Rooms", *(f"The exit of room {a} leads to room {exits[a]}." for a in r.sample(rooms, len(rooms))),
             "", "Programs", *(line for name, steps in programs.items() for line in (f"def {name}(x, y):", *("    " + s for s in steps), "    return x", ""))]
    return dict(staff=staff, orders=orders, start=start, swaps=swaps, exits=exits, programs=programs), "\n".join(parts)


def register(f, r, level):
    person, month = r.choice(list(f["staff"]))
    me = f["staff"][person, month]
    if level == 1:
        return f"What is the code of {person} in {month}?", me["code"]
    if level == 2:
        return f"On which floor is the person with the code {me['code']}?", me["floor"]
    other = r.choice([m for p, m in f["staff"] if p == person and m != month])
    return f"Which desk does the person with the code {me['code']} have in {other}?", f["staff"][person, other]["desk"]


def of_city(f, r, level):
    """Three or four orders of one city, six or eight, eleven or thirteen."""
    count = {c: [o for o in f["orders"] if o["city"] == c] for c in sorted({o["city"] for o in f["orders"]})}
    sizes = {1: (3, 4), 2: (6, 8), 3: (11, 13)}[level]
    return r.choice([(c, v) for c, v in count.items() if len(v) in sizes])


def largest(f, r, level):
    city, orders = of_city(f, r, level)
    what, most = r.choice([("largest", True), ("smallest", False)])
    best = sorted(orders, key=lambda o: o["amount"], reverse=most)[0]
    return f"What is the number of the order from {city} with the {what} amount?", best["id"]


def count(f, r, level):
    city, orders = of_city(f, r, level)
    status = r.choice(["paid", "open", "void"])
    return f"How many orders from {city} have the status {status}?", sum(o["status"] == status for o in orders)


def total(f, r, level):
    some = r.sample(f["orders"], level + 1)
    ids = [str(o["id"]) for o in some]
    return f"How many units do the orders {', '.join(ids[:-1])} and {ids[-1]} have together?", sum(o["units"] for o in some)


def swap(f, r, level):
    """The thing somebody holds after a step, if it reached them through as many swaps as the level says."""
    found = []
    for person in f["start"]:
        for step in range(1, len(f["swaps"]) + 1):
            at, moves = person, 0
            for a, b in reversed(f["swaps"][:step]):
                if at in (a, b):
                    at, moves = b if at == a else a, moves + 1
            if moves == level:
                found.append((person, step, f["start"][at]))
    person, step, item = r.choice(found)
    return f"What does {person} hold after step {step}?", item


def rooms(f, r, level):
    at = first = r.choice(list(f["exits"]))
    for _ in range(level):
        at = f["exits"][at]
    way = {1: "once", 2: "twice", 3: "three times"}[level]
    return f"You are in room {first} and go through the exit {way}. In which room are you then?", at


def program(f, r, level):
    name, steps = r.choice([(n, s) for n, s in f["programs"].items() if len(s) == level + 1])
    x, y = r.randrange(2, 20), r.randrange(2, 20)
    values = dict(x=x, y=y)
    for s in steps:
        exec(s, {}, values)
    return f"What does {name}({x}, {y}) return?", values["x"]


KINDS = {f.__name__: f for f in (register, largest, count, total, swap, rooms, program)}


def case(seed, index, levels, asks):
    """One text with its questions. levels: a list of levels for each kind. An example of each kind shows the form of an answer."""
    facts, body = text(seed, index)
    used, examples, questions = set(), [], []

    def make(kind, level, number):
        for turn in range(1000):
            q, a = KINDS[kind](facts, random.Random(f"muse-questions/{seed}/{index}/{kind}/{level}/{number}/{turn}"), level)
            if q not in used:
                used.add(q)
                return q, str(a)
        raise ValueError(f"no new question: {kind} {level}")

    for kind in KINDS:
        examples.append("Q: {}\nA: {}\n".format(*make(kind, 1, "example")))
    for kind, some in levels.items():
        for level in some:
            for n in range(asks):
                q, a = make(kind, level, n)
                questions.append(dict(kind=kind, level=level, question=f"Q: {q}\nA:", answer=f" {a}\n"))
    head = body + "\n\nQuestions about the lists above. Each answer is a single word or number.\n\n" + "".join(examples)
    return dict(id=f"{seed}/{index}", text=head, questions=questions)


def write(cases, path):
    with open(path, "wb") as f:
        for c in cases:
            body = c["text"].encode()
            f.write(b"text %d\n" % len(body) + body + b"\n")
            for q in c["questions"]:
                a, b = q["question"].encode(), q["answer"].encode()
                f.write(b"ask %d %d\n" % (len(a), len(b)) + a + b + b"\n")


def read(lines, cases):
    """The tool's output as one row for each question."""
    rows = []
    for line in lines:
        t, q, tokens, right, logprob, margin, digest, wrong = line.split(" ")
        c = cases[int(t)]
        rows.append(dict(text=c["id"], kind=c["questions"][int(q)]["kind"], level=c["questions"][int(q)]["level"], number=int(q), tokens=int(tokens),
                         right=right == "1", logprob=float(logprob), margin=float(margin), digest=digest, wrong="" if wrong == "-" else bytes.fromhex(wrong).decode(errors="replace")))
    if len(rows) != sum(len(c["questions"]) for c in cases):
        raise ValueError(f"{len(rows)} answers for {sum(len(c['questions']) for c in cases)} questions")
    return rows


def choose(rows):
    """The level of each kind whose share of right answers is nearest to 65%, and all shares."""
    shares = {}
    for kind in KINDS:
        for level in (1, 2, 3):
            mine = [r["right"] for r in rows if r["kind"] == kind and r["level"] == level]
            shares.setdefault(kind, {})[level] = sum(mine)/len(mine)
    best = {k: min(v, key=lambda n: (round(abs(v[n] - .65), 9), -n)) for k, v in shares.items()}
    return {k: [n] for k, n in best.items() if .2 <= shares[k][n] <= .95}, shares


def compare(exact, arm):
    """The change of an arm against the exact build. Texts are the unit, because questions on one text are not independent."""
    key = lambda r: (r["text"], r["number"], r["kind"], r["level"])
    if [key(r) for r in exact] != [key(r) for r in arm]:
        raise ValueError("the two builds did not get the same questions")
    texts = list(dict.fromkeys(r["text"] for r in exact))
    pairs = list(zip(exact, arm))

    def change(value):
        """Mean change for each question, and its standard error."""
        sums = [[value(b) - value(a) for a, b in pairs if a["text"] == t] for t in texts]
        mean = sum(map(sum, sums))/len(pairs)
        return mean, math.sqrt(len(sums)/(len(sums) - 1)*sum((sum(s) - mean*len(s))**2 for s in sums))/len(pairs)

    points, error = (100*v for v in change(lambda r: float(r["right"])))
    chance, chance_error = change(lambda r: r["logprob"])
    low = points - 1.69*error        # one-sided 95% for 40 texts
    return dict(questions=len(pairs), texts=len(texts), exact_right=sum(a["right"] for a, _ in pairs), arm_right=sum(b["right"] for _, b in pairs),
                lost=sum(a["right"] and not b["right"] for a, b in pairs), won=sum(b["right"] and not a["right"] for a, b in pairs),
                points=round(points, 2), points_error=round(error, 2), worst_points=round(low, 2), logprob=round(chance, 4), logprob_error=round(chance_error, 4),
                same_scores=sum(a["digest"] == b["digest"] for a, b in pairs), passed=len(pairs) >= 600 and low > -LIMIT,
                kinds={k: [sum(a["right"] for a, _ in pairs if a["kind"] == k), sum(b["right"] for a, b in pairs if a["kind"] == k), sum(a["kind"] == k for a, _ in pairs)]
                       for k in dict.fromkeys(a["kind"] for a, _ in pairs)})


def ask(source, out, model, arm, cases, how="shared"):
    from .t_muse_steps import run_tool

    with tempfile.TemporaryDirectory() as t:
        write(cases, Path(t) / "cases")
        return read(run_tool("t_muse_questions.cpp", source, out, arm, model, Path(t) / "cases", how), cases)


def answers(source, out, model, arm, seed, levels, asks, count):
    """All answers of one arm. Every block of BLOCK texts is kept, so a stopped run goes on where it was."""
    folder = out / "questions"
    folder.mkdir(exist_ok=True)
    rows = []
    for first in range(0, count, BLOCK):
        file = folder / f"{seed}-{arm}-{first}.json"
        cases = [case(seed, i, levels, asks) for i in range(first, min(first + BLOCK, count))]
        if file.exists():
            saved = json.loads(file.read_text())
            if saved["levels"] != levels or saved["asks"] != asks:
                raise ValueError(f"{file} belongs to other questions")
        else:
            saved = dict(levels=levels, asks=asks, rows=ask(source, out, model, arm, cases))
            part = file.with_suffix(".part")
            part.write_text(json.dumps(saved))
            part.rename(file)
        rows += saved["rows"]
        print(f"{arm} {seed}: {len(rows)} answers, {sum(r['right'] for r in rows)} right", flush=True)
    return rows


def step(name, source, out, model):
    """pilot; same: does the exact build give llama.cpp's scores here too; main-ARMS, for example main-museApartOnce+museFlat1"""
    what, _, arms = name.partition("-")
    pilot = lambda: answers(source, out, model, EXACT, "pilot", {k: [1, 2, 3] for k in KINDS}, 2, PILOT)
    if what == "same":
        cases = [case("same", 0, {k: [1, 2, 3] for k in KINDS}, 1)]
        got = {arm: ask(source, out, model, arm, cases) for arm in ("stock", EXACT)}
        equal = sum(a["digest"] == b["digest"] for a, b in zip(got["stock"], got[EXACT]))
        if equal != len(got["stock"]):
            raise SystemExit(f"{EXACT} gives llama.cpp's scores for {equal} of {len(got['stock'])} answers only, so it cannot stand in for it here")
        return dict(questions=equal, equal=True)
    levels, shares = choose(pilot())
    if what == "pilot":
        return dict(levels=levels, shares=shares)
    if what != "main" or not arms:
        raise ValueError(name)
    if len(levels)*ASKS*TEXTS < 600:
        raise SystemExit(f"only {len(levels)} kinds are left, too few questions: {shares}")
    exact = answers(source, out, model, EXACT, "main", levels, ASKS, TEXTS)
    return dict(levels=levels, **{arm: compare(exact, answers(source, out, model, arm, "main", levels, ASKS, TEXTS)) for arm in arms.split("+")})

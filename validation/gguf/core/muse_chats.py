"""muse_chats.py questions LIST FOLDER OUT | result OURS,OURS... TODAY,TODAY...

questions: muse_chats.txt (NAME|KIND|OFFSET|question|question ...) and FOLDER/KIND.txt become the file for `muse_chats write`: the text begins with the first new paragraph behind OFFSET.
result: the distances from stock that t_muse_chats and `muse_chats far` wrote, by the rule in core/muse-int8-rule.md. One number for each chat and error over the chats, as they share no text.
a: whole answers, which the rule is about. s: their first 16 tokens, u: the user's words, d: the text in the first question, these three only to look at."""
import math, sys
from collections import defaultdict
from pathlib import Path

GROUPS = {"a": "answers", "s": "first 16 of each answer", "u": "the user's words", "d": "text in the first question"}

TODAY = "today's"


def questions(listed, folder, out):
    lines = []
    for line in Path(listed).read_text().splitlines():
        name, kind, offset, *asked = line.split("|")
        text = (Path(folder)/f"{kind}.txt").read_text()
        at = text.index("\n\n", int(offset)) + 2
        lines.append("\t".join(s.replace("\\", "\\\\").replace("\t", "    ").replace("\n", "\\n") for s in (name, text[at:at + 8000], *asked)))
    Path(out).write_text("\n".join(lines) + "\n")


def read(names):
    """{(way, group): {chat: [(nats, KL, other best token)]}}"""
    found = defaultdict(lambda: defaultdict(list))
    for name in names.split(","):
        for line in Path(name).read_text().splitlines():
            chat, way, group, turn, inside, place, nats, kl, behind, same = line.split("\t")
            one = float(nats), float(kl), 1 - int(same)
            if not all_numbers(one):
                raise SystemExit(f"{name}: {chat} has a place without a number")
            found[way, group][chat].append(one)
            if group == "a" and int(inside) < 16:
                found[way, "s"][chat].append(one)
    return found


def all_numbers(values):
    return all(math.isfinite(v) for v in values)


def over_chats(means):
    """Mean and standard error over the chats."""
    n = len(means); mean = math.fsum(means)/n
    return mean, math.sqrt(math.fsum((m - mean)**2 for m in means)/(n - 1)/n) if n > 1 else math.inf


def means(places, which):
    return {chat: math.fsum(p[which] for p in rows)/len(rows) for chat, rows in places.items()}


def percent(nats):
    return (math.exp(nats) - 1)*100


def judge(ours, today):
    """Lines to print, and if the rule is met: {way: (ours below 1%, not worse than today's)}"""
    lines, met = [], {}
    for way in ("go", "turns"):
        for group, title in GROUPS.items():
            got = {"ours": ours[way, group], TODAY: today[way, group]}
            if {c: len(r) for c, r in got["ours"].items()} != {c: len(r) for c, r in got[TODAY].items()} or not got["ours"]:
                raise SystemExit(f"{way}, {group}: the two engines have other chats or places")
            places = sum(map(len, got["ours"].values()))
            lines.append(f"{'in one go' if way == 'go' else 'turn by turn'}, {title}: {len(got['ours'])} chats, {places} places")
            top = {}
            for who, rows in got.items():
                (nats, off), (kl, kl_off), (other, other_off) = (over_chats(list(means(rows, i).values())) for i in range(3))
                top[who] = percent(nats + 2*off)
                lines.append(f"  {who:8s} perplexity {percent(nats):+.3f}%, with 2 errors {top[who]:+.3f}%   nats {nats:+.5f} +- {off:.5f}   KL {kl:.2e} +- {kl_off:.1e}   other best token {100*other:.2f}% +- {100*other_off:.2f}")
            worse = []
            for i, name in enumerate(("nats", "KL", "other best token")):
                a, b = means(got["ours"], i), means(got[TODAY], i)
                mean, off = over_chats([a[c] - b[c] for c in a])
                worse.append(mean - 2*off > 0)
                lines.append(f"  ours minus today's, {name}: {mean:+.2e} +- {off:.1e}{'  WORSE' if worse[-1] else ''}")
            if group == "a":
                met[way] = top["ours"] < 1, not any(worse)
                lines.append(f"  THE RULE: ours {'below' if met[way][0] else 'NOT below'} 1%, {'not worse' if met[way][1] else 'WORSE'} than today's; today's {'below' if top[TODAY] < 1 else 'NOT below'} 1%")
    return lines, met


if __name__ == "__main__":
    if sys.argv[1:2] == ["questions"] and len(sys.argv) == 5:
        questions(*sys.argv[2:])
    elif sys.argv[1:2] == ["result"] and len(sys.argv) == 4:
        lines, met = judge(read(sys.argv[2]), read(sys.argv[3]))
        print("\n".join(lines))
        sys.exit(not all(all(m) for m in met.values()))
    else:
        sys.exit(__doc__)

"""Record a direct greedy continuation and prompt for a local b13044 probe."""

import argparse
import json
import re
from pathlib import Path

from metalport.gguf import backend, orders


def prompt_batches(log, length):
    starts = [
        int(v) for v in re.findall(r"cached n_tokens = (\d+), memory_seq_rm", log)
    ]
    ends = starts[1:] + [length]
    if (
        not starts
        or starts[0] != 0
        or any(not 0 < b - a <= 4096 for a, b in zip(starts, ends, strict=True))
    ):
        raise ValueError("Missing or ambiguous server prompt boundaries")
    return ends


def tickets_prompt(request, length):
    """A separate multilingual workload for probing vocabulary coverage."""
    marker = "TICKET_LIST_HERE"
    task = (
        "ต่อไปนี้เป็นตัวอย่างข้อความจากลูกค้าที่ติดต่อศูนย์บริการ\n"
        + marker
        + "\nสรุปปัญหาหลักทั้งภาษาไทย ญี่ปุ่น และจีนเป็นภาษาไทย "
        "อธิบายวิธีจัดลำดับความเร่งด่วน พร้อมยกตัวอย่างหมายเลขที่เกี่ยวข้อง "
        "แล้วร่างคำตอบให้ลูกค้าอย่างละเอียดอย่างน้อยหกกรณีในภาษาของลูกค้า"
    )
    template = request(
        "apply-template", dict(messages=[dict(role="user", content=task)])
    )["prompt"]
    left, right = template.split(marker)

    def encode(text):
        return request(
            "tokenize", dict(content=text, parse_special=True, add_special=False)
        )["tokens"]

    messages = (
        "เปลี่ยนที่อยู่จัดส่งแล้วทำไมของยังไปที่บ้านเดิม",
        "返金されたはずですが、まだ明細に反映されません。",
        "付款后订单显示已取消，请问如何处理？",
        "ขอใบเสร็จสำหรับบริษัท ต้องทำอย่างไรบ้าง",
        "アプリを更新した後、通知が届かなくなりました。",
        "我想把配送日期推迟到下周一，可以吗？",
        "ได้รับพัสดุแล้วแต่สินค้าไม่ครบ ช่วยตรวจสอบให้ด้วยค่ะ",
        "予約した商品が予定日を過ぎても届きません。",
        "我收到的颜色不对，怎么申请换货？",
    )
    prefix, suffix = encode(left), encode(right)
    rows = encode(
        "".join(
            f"#{i} {messages[(7 * i + i // 13) % len(messages)]}\n"
            for i in range(length // 4)
        )
    )
    capacity = length - len(prefix) - len(suffix)
    if not 0 < capacity <= len(rows):
        raise ValueError("Cannot fit ticket prompt")
    return prefix + rows[:capacity] + suffix


def record(root, model, out, length, count, variant, source=None, tickets=False):
    if source and tickets:
        raise ValueError("Choose one fixture")
    binary = backend.check_binary(root / variant, stock=variant == "stock")
    args = argparse.Namespace(
        server=binary, model=model, cpu_ple=True, context=length + 2048
    )
    weights = backend.model_hashes(model)
    out.mkdir(parents=True)
    with (
        (out / "server.log").open("x") as log,
        orders.server(args, backend.PROFILE, log) as (request, _),
    ):
        if tickets:
            prompt = tickets_prompt(request, length)
        elif source:
            prompt = orders.source_prompt(request, source.read_text(), length)
        else:
            prompt = orders.order_prompt(request, length)
        generated = []

        def capture(route, body, *, read_stream):
            response = request(route, body, read_stream=read_stream)
            generated.extend(response[-1])
            return response

        sample = orders.measure(capture, prompt, count)
        if len(prompt) != length or orders.digest(generated) != sample["tokens_sha256"]:
            raise ValueError("Prompt or token stream mismatch")
        # Keep the IDs local. Only the hashes and timings go in published evidence.
        ends = prompt_batches((out / "server.log").read_text(errors="replace"), length)
        (out / "ids.txt").write_text(
            " ".join(map(str, [length, count, *prompt, *generated])) + "\n"
        )
        (out / "ids.txt.ends").write_text(" ".join(map(str, ends)) + "\n")
        summary = dict(
            model_sha256=weights,
            input_sha256=orders.digest(prompt),
            server_sha256=backend.sha(binary),
            metal_sha256=backend.sha(binary.parent / "libggml-metal.1.dylib"),
            profile=backend.PROFILE,
            context=args.context,
            prompt_ends=ends,
            variant=variant,
            sample=sample,
        )
        (out / "control.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "model", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--count", type=int, default=192)
    parser.add_argument("--variant", choices=("packed", "stock"), default="packed")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--tickets", action="store_true")
    record(**vars(parser.parse_args()))

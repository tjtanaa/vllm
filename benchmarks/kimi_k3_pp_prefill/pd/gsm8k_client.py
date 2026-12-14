#!/usr/bin/env python3
"""GSM8K accuracy client for Tier-1 P/D checks.

Frozen protocol: test[:500], 5-shot from train[:5], lm-eval "Question/Answer"
format, temperature 0, max_tokens 256, completions endpoint. Reports
strict-match (#### N) and flexible-extract (last number) accuracy and writes
one JSON line per question.
"""

import argparse
import asyncio
import json
import re
import time

import aiohttp

STRICT = re.compile(r"#### (\-?[0-9\.\,]+)")
FLEX = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")


def norm(s):
    return s.replace(",", "").replace("$", "").rstrip(".").strip() if s else s


def extract(text):
    m = STRICT.search(text)
    strict = norm(m.group(1)) if m else None
    nums = [a or b for a, b in FLEX.findall(text)]
    flex = norm(nums[-1]) if nums else None
    return strict, flex


async def one(session, url, model, prompt, sem, max_tokens):
    async with sem:
        payload = dict(model=model, prompt=prompt, max_tokens=max_tokens,
                       temperature=0.0, stop=["Question:", "</s>", "<|im_end|>", "\n\n\n"])
        for attempt in range(3):
            try:
                async with session.post(url, json=payload) as r:
                    body = await r.json(content_type=None)
                    if r.status != 200:
                        return None, f"HTTP {r.status}: {str(body)[:200]}"
                    return body["choices"][0]["text"], None
            except Exception as e:  # noqa: BLE001
                err = f"{type(e).__name__}: {e}"
                await asyncio.sleep(1 + attempt)
        return None, err


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="/t1/gsm8k_frozen.json")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=1800)
    a = ap.parse_args()

    ds = json.load(open(a.data))  # frozen export: train[:5], test[:500]
    shots = "".join(f"Question: {x['question']}\nAnswer: {x['answer']}\n\n" for x in ds["train"][:5])
    test = ds["test"][: a.limit]
    sem = asyncio.Semaphore(a.concurrency)
    url = a.base_url.rstrip("/") + "/v1/completions"
    t0 = time.time()
    timeout = aiohttp.ClientTimeout(total=a.timeout)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        outs = await asyncio.gather(*[
            one(s, url, a.model, shots + f"Question: {x['question']}\nAnswer:", sem, a.max_tokens)
            for x in test
        ])
    strict_ok = flex_ok = errors = 0
    with open(a.out + ".jsonl", "w") as f:
        for i, (x, (text, err)) in enumerate(zip(test, outs)):
            gold = norm(x["answer"].split("####")[-1])
            s, fl = extract(text or "")
            strict_ok += s == gold
            flex_ok += fl == gold
            errors += err is not None
            f.write(json.dumps(dict(i=i, gold=gold, strict=s, flex=fl, error=err, text=text)) + "\n")
    n = len(test)
    res = dict(n=n, strict=strict_ok / n, flexible=flex_ok / n, errors=errors, seconds=round(time.time() - t0, 1))
    json.dump(res, open(a.out + ".json", "w"))
    print(json.dumps(res))


if __name__ == "__main__":
    asyncio.run(main())

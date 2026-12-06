#!/usr/bin/env python3
"""Write a Strata serve config from a base config plus flag edits.

    python3 mkcfg.py --base strata-1m-q4kxl-opt.json --out /tmp/c.json \
        --arg --max-context=262144 --arg --kv-resident=262144 \
        --flag --batch-mtp --arg --batch=4 --model-name qwen4-batch4

--arg  sets/replaces a flag's value (creating it when absent, unless it takes none)
--flag adds a valueless flag once
Values are always written as strings except batch/slots (ints, as the engine expects).
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arg", action="append", default=[], help="--flag=value")
    ap.add_argument("--flag", action="append", default=[])
    ap.add_argument("--model-name")
    ap.add_argument("--log")
    ap.add_argument("--port", type=int)
    a = ap.parse_args()

    d = json.load(open(a.base, encoding="utf-8"))
    args = d["args"]

    def set_arg(flag, value):
        if flag in args:
            args[args.index(flag) + 1] = value
        else:
            args.extend([flag, value])

    for spec in a.arg:
        flag, _, value = spec.partition("=")
        set_arg(flag, value)
    for flag in a.flag:
        if flag not in args:
            args.append(flag)
    if a.model_name:
        d["model_name"] = a.model_name
    if a.log:
        d["log"] = a.log
    if a.port:
        d["port"] = a.port

    json.dump(d, open(a.out, "w", encoding="utf-8"), indent=1)
    print("wrote", a.out, "| args:", " ".join(args[:6]), "...", len(args), "items")


if __name__ == "__main__":
    main()

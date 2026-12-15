"""Run from the repository root after make. Requires the packed weights."""
import argparse
import re
import statistics
import subprocess


def run(mode, prompt, length):
    cmd = ["./build/qwen4_m5", "--no-think", "-t", "0", "--spec", mode,
           "-n", str(length), "-p", prompt]
    result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE)
    _, output, metrics = result.stdout.split(b"-" * 72 + b"\n", 2)
    count, rate = re.search(rb"Decode:\s+(\d+) tok .*?\(([\d.]+) tok/s", metrics).groups()
    if int(count) != length - 1:
        raise ValueError(f"{mode} stopped after {int(count) + 1} tokens")
    print(f"{mode:6} {float(rate):7.2f} tok/s   {metrics.splitlines()[2].decode()}", flush=True)
    return output, float(rate)


def compare(edit, repeats):
    records = "\n".join(f"record {i}: apple, orange, mango, banana" for i in range(1, 56))
    instruction = "Copy the following records verbatim."
    if edit:
        instruction += " In record 10 only, replace mango with pear."
    prompt = f"{instruction} Output exactly these lines, without code fences or commentary.\n\n{records}"
    rates = {"hybrid": [], "copy": []}
    for i in range(repeats):
        outputs = {}
        for mode in (list(rates) if i % 2 == 0 else list(reversed(rates))):
            outputs[mode], speed = run(mode, prompt, 256 if edit else 512)
            rates[mode].append(speed)
        if outputs["hybrid"] != outputs["copy"]:
            raise ValueError("Greedy outputs differ")
        if edit and b"record 10: apple, orange, pear, banana" not in outputs["copy"]:
            raise ValueError("Model did not apply the requested edit")
        if not edit and not records.encode().startswith(outputs["copy"].rstrip()):
            raise ValueError("Model did not reproduce the input")
    gain = statistics.median(rates["copy"]) / statistics.median(rates["hybrid"])
    print(f"Median decode speedup {gain:.2f}x, identical output bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edit", action="store_true", help="force a mid-block correction")
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    compare(args.edit, args.repeats)

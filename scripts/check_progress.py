"""Print live progress across all JSONL run logs in results/runs/."""

import glob
import json
import os


def main() -> None:
    paths = sorted(glob.glob("results/runs/*.jsonl"))
    if not paths:
        print("No run logs found yet.")
        return
    total_tok = 0
    done = 0
    for p in paths:
        with open(p, encoding="utf-8") as f:
            recs = [json.loads(line) for line in f if line.strip()]
        if not recs:
            continue
        last = recs[-1]
        tok = int(last["cumulative_tokens"])
        total_tok += tok
        valid = sum(1 for r in recs if r["valid"])
        best = last["best_so_far_rel_bf"]
        status = "DONE" if tok >= 500_000 else "RUN "
        if tok >= 500_000:
            done += 1
        print(
            f"[{status}] {os.path.basename(p):<24} steps={len(recs):>4} "
            f"tok={tok:>7}/500000 ({100*tok/500000:5.1f}%) "
            f"valid={valid:>3}/{len(recs):<3} best_vs_BF={best:+.3f}%"
        )
    print(f"\nCompleted: {done}/15 runs | Total tokens so far: {total_tok:,}/7,500,000 ({100*total_tok/7_500_000:.1f}%)")


if __name__ == "__main__":
    main()

from __future__ import annotations

import sys


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("usage: python -m deadair {prepare,train,evaluate} [args]")
        raise SystemExit(2)
    cmd, rest = sys.argv[1], sys.argv[2:]
    if cmd == "prepare":
        from deadair.prepare import main as m
    elif cmd == "train":
        from deadair.train import main as m
    elif cmd == "evaluate":
        from deadair.evaluate import main as m
    else:
        print(f"unknown command: {cmd}")
        raise SystemExit(2)
    m(rest)


if __name__ == "__main__":
    main()

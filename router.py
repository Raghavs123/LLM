"""The project brief asks for router.py: this file runs the whole comparison.

    python router.py                         # small-only, big-only, router-v1
    python router.py --strategies router-v2  # one more row

The parts live in the package so they can be tested on their own:
  src/llmrouter/routing.py     the router (small model classifies EASY / HARD)
  src/llmrouter/judge.py       the judge (big model: CORRECT / INCORRECT vs the reference)
  src/llmrouter/experiment.py  the comparison (strategies, latency, saved results)
"""

import sys

from llmrouter.cli import main

if __name__ == "__main__":
    sys.exit(main(["run", *sys.argv[1:]]))

"""Run the frozen LongDS repair driver with an explicit per-turn decision budget."""
import argparse
import sys

from prototypes import longds_repair_live as live
from prototypes import repair_live_engine as engine


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Other options are forwarded to 'prototypes.longds_repair_live run'. "
        "Use a separate --directory when changing the budget."))
    parser.add_argument("--decisions-per-turn", type=int, required=True,
                        help="Total model decisions, including the final answer decision.")
    args, run_options = parser.parse_known_args(argv)
    if args.decisions_per_turn < 2:
        parser.error("Allow at least one Python action and one final answer.")
    # The v1 driver reads this same module setting when freezing its plan, forming
    # requests, taking checkpoints, and enforcing budgets in every continuation.
    # Keep archived v1 modules byte-identical for resuming existing studies.
    old_limit = engine.CALLS
    try:
        engine.CALLS = args.decisions_per_turn
        return live.main(["run", *run_options])
    finally:
        engine.CALLS = old_limit


if __name__ == "__main__":
    main(sys.argv[1:])

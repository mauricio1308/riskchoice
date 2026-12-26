"""``riskchoice ahp model.json -o report.html``"""

import argparse

from .ahp import Model


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="riskchoice", description="Decision analysis from the command line.")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("ahp", help="interactive report for a saved AHP model")
    p.add_argument("model", help="JSON file written by Model.save")
    p.add_argument("-o", "--output", default="report.html")
    p.add_argument("--lang", choices=["en", "es"], default="en")
    p.add_argument("--factor", type=float, default=1.5, help="uncertainty factor for exact judgments")
    p.add_argument("--samples", type=int, default=5000)
    a = parser.parse_args(argv)
    print(Model.load(a.model).report(a.output, lang=a.lang, factor=a.factor, samples=a.samples))


if __name__ == "__main__":
    main()

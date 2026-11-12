"""Command line entry point: ``bedloop run | charts | app``."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import charts, pipeline
from .config import ASSET_DIR, OUTPUT_DIR


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bedloop", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="run the full study and write outputs/")
    run.add_argument("--out", type=Path, default=OUTPUT_DIR)
    run.add_argument("--bootstrap", type=int, default=300, help="patient-cluster resamples")
    run.add_argument("--sample", type=int, default=None, help="use a random subset (smoke runs)")
    ch = sub.add_parser("charts", help="redraw the figures from outputs/")
    ch.add_argument("--out", type=Path, default=OUTPUT_DIR)
    ch.add_argument("--assets", type=Path, default=ASSET_DIR)
    app = sub.add_parser("app", help="launch the Gradio demo")
    app.add_argument("--model", type=Path, default=OUTPUT_DIR / "model.joblib")
    args = parser.parse_args(argv)

    if args.cmd == "run":
        result = pipeline.run(args.out, sample=args.sample, n_boot=args.bootstrap)
        print(f"shipped model: {result['shipped']}")
        t = result["test"][result["shipped"]]
        print(f"test AUC {t['auc']:.4f}, log loss {t['log_loss']:.4f}, ECE {t['ece']:.4f}")
    elif args.cmd == "charts":
        for path in charts.make_all(args.out, args.assets):
            print(path)
    else:
        from .app import build

        build(args.model).launch()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI エントリポイント。

使い方:
    python -m research_agent run "研究テーマの自由記述" [--cycles N]
    python -m research_agent resume runs/20260710-120000
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from .config import PROJECT_ROOT, Config
from .orchestrator import Orchestrator


def _setup_logging(run_dir: Path, verbose: bool) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    # Windows コンソール (cp932) での UnicodeEncodeError を防止
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fmt = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(run_dir / "run.log", encoding="utf-8"),
    ]
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format=fmt,
        handlers=handlers,
    )
    logging.getLogger("google_genai").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="research-agent",
        description="工学領域の革新的研究アイディアを論文イントロ形式で創出する"
        " Quality-Diversity LLM エージェント",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="新規テーマで探索を開始")
    p_run.add_argument("theme", help="研究テーマ・課題の自由記述")
    p_run.add_argument("--config", default=None, help="config.yaml のパス")
    p_run.add_argument(
        "--cycles", type=int, default=None, help="最大サイクル数の上書き"
    )
    p_run.add_argument("--verbose", action="store_true")

    p_resume = sub.add_parser("resume", help="中断した実行を再開")
    p_resume.add_argument("run_dir", help="再開する run ディレクトリ")
    p_resume.add_argument("--config", default=None)
    p_resume.add_argument("--cycles", type=int, default=None)
    p_resume.add_argument("--verbose", action="store_true")

    p_fb = sub.add_parser(
        "feedback",
        help="レポートへのフィードバックを反映(例: \"2番のセンサ部を非接触型に"
        "するとよい\")",
    )
    p_fb.add_argument("run_dir", help="対象の run ディレクトリ")
    p_fb.add_argument("text", help="フィードバック本文(レポートの番号で参照可)")
    p_fb.add_argument(
        "--cycles", type=int, default=0,
        help="フィードバック反映後に追加で回す探索サイクル数(既定 0)",
    )
    p_fb.add_argument("--config", default=None)
    p_fb.add_argument("--verbose", action="store_true")

    p_seed = sub.add_parser(
        "seed",
        help="ユーザの原案アイディアをベースラインとして投入・採点する",
    )
    p_seed.add_argument("run_dir", help="対象の run ディレクトリ")
    p_seed.add_argument("ideas", nargs="+", help="原案アイディア(複数可)")
    p_seed.add_argument("--config", default=None)
    p_seed.add_argument("--verbose", action="store_true")

    args = parser.parse_args(argv)
    config = Config.load(args.config)

    if args.command == "run":
        runs_dir = PROJECT_ROOT / config.get("output", "runs_dir", default="runs")
        run_dir = runs_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
        _setup_logging(run_dir, args.verbose)
        logging.info("run ディレクトリ: %s", run_dir)
        orch = Orchestrator(config, run_dir)
        orch.setup(args.theme)
    else:
        run_dir = Path(args.run_dir)
        if not (run_dir / "state.json").exists():
            print(f"state.json が見つかりません: {run_dir}", file=sys.stderr)
            return 1
        _setup_logging(run_dir, args.verbose)
        orch = Orchestrator(config, run_dir)
        orch.resume()

    try:
        if args.command == "feedback":
            orch.apply_feedback(args.text)
            if args.cycles > 0:
                orch.run(
                    max_cycles_override=orch.state["cycle"] + args.cycles
                )
            else:
                orch.finalize()
        elif args.command == "seed":
            orch.seed_ideas(args.ideas)
            orch.finalize()
        else:
            orch.run(max_cycles_override=args.cycles)
    except KeyboardInterrupt:
        logging.info(
            "中断されました。`python -m research_agent resume %s` で再開できます",
            run_dir,
        )
        orch.save_state()
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

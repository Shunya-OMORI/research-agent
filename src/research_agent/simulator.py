"""シミュレーション実行器。

生成されたスクリプトをサブプロセスで実行し、SIM_RESULT 行を解析して
成否を機械的に判定する。テキスト分布の外にある情報(=計算結果)を
評価ループへ注入することが目的。

注意: LLM が生成したコードを実行するため、タイムアウトと作業
ディレクトリ隔離を行っている。より強い隔離が必要な場合はコンテナ内で
実行すること(README 参照)。
"""
from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("research_agent.simulator")

SIM_RESULT_RE = re.compile(r"SIM_RESULT:\s*(\{.*\})")


@dataclass
class SimOutcome:
    ran: bool
    success: bool
    summary: str
    stdout_tail: str = ""


def run_script(
    script: str,
    workdir: Path,
    idea_id: str,
    timeout_sec: int = 180,
    python_executable: str = "python",
) -> SimOutcome:
    # cwd=workdir で実行するため、スクリプトのパスは絶対化しておく。
    # (相対パスのまま渡すと cwd と二重に結合されファイルが開けない)
    workdir = workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    script_path = workdir / f"sim_{idea_id}.py"
    script_path.write_text(script, encoding="utf-8")

    try:
        proc = subprocess.run(
            [python_executable, "-I", str(script_path)],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            cwd=str(workdir),
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return SimOutcome(
            ran=False, success=False,
            summary=f"タイムアウト({timeout_sec}秒)により打ち切り",
        )
    except OSError as e:
        return SimOutcome(ran=False, success=False, summary=f"実行失敗: {e}")

    stdout_tail = (proc.stdout or "")[-3000:]
    (workdir / f"sim_{idea_id}.log").write_text(
        f"# exit={proc.returncode}\n# --- stdout ---\n{proc.stdout}\n"
        f"# --- stderr ---\n{proc.stderr}",
        encoding="utf-8",
    )

    if proc.returncode != 0:
        return SimOutcome(
            ran=False, success=False,
            summary="実行時エラー",
            stdout_tail=(proc.stderr or "")[-3000:],
        )

    m = SIM_RESULT_RE.search(proc.stdout or "")
    if not m:
        return SimOutcome(
            ran=True, success=False,
            summary="SIM_RESULT 行が出力されず、成否を判定できない",
            stdout_tail=stdout_tail,
        )
    try:
        result = json.loads(m.group(1))
    except json.JSONDecodeError:
        return SimOutcome(
            ran=True, success=False,
            summary="SIM_RESULT の JSON が不正",
            stdout_tail=stdout_tail,
        )

    success = bool(result.get("success"))
    metrics = {k: v for k, v in result.items() if k != "success"}
    summary = (
        f"{'成功' if success else '不成立'}: "
        f"{json.dumps(metrics, ensure_ascii=False)}"
    )
    log.info("シミュレーション %s — %s", idea_id, summary)
    return SimOutcome(ran=True, success=success, summary=summary,
                      stdout_tail=stdout_tail)

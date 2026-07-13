"""Gemini API クライアント。

全サブエージェントの呼び出しが単一の共有レートリミッタを通ることで、
時間当たりのリクエスト制限(RPM)を厳守する。429 等の一時エラーは
指数バックオフで再試行する。
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Any

import numpy as np
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from .config import Config

log = logging.getLogger("research_agent.llm")


class RateLimiter:
    """スレッドセーフな最小間隔レートリミッタ。

    requests_per_minute から最小呼び出し間隔を算出し、直前の呼び出しから
    その間隔が経過するまでブロックする。
    """

    def __init__(self, requests_per_minute: float):
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        self.min_interval = 60.0 / requests_per_minute
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> float:
        """必要なら待機し、実際に待った秒数を返す。"""
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            wait_for = max(0.0, self.min_interval - elapsed)
            if wait_for > 0:
                time.sleep(wait_for)
            self._last_call = time.monotonic()
            return wait_for


class OutputTruncatedError(RuntimeError):
    """出力が max_output_tokens で打ち切られた。

    同じプロンプトを投げ直しても同じ結果になるため、指数バックオフでの
    再試行は無意味であり、待ち時間を浪費するだけである(実測で 10 分の
    ハングを起こした)。呼び出し側で速やかに諦めさせる。
    """


def _extract_json(text: str) -> Any:
    """LLM 出力から JSON を頑健に抽出する。"""
    text = text.strip()
    # ```json ... ``` フェンスを除去
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    # strict=False: 文字列値の中の生の改行・タブ等の制御文字を許容する
    # (LLM がコード片を含む JSON を返す際に頻出)
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        # 最初の { or [ から最後の } or ] までを試す
        for open_c, close_c in (("{", "}"), ("[", "]")):
            start, end = text.find(open_c), text.rfind(close_c)
            if start != -1 and end > start:
                try:
                    return json.loads(text[start : end + 1], strict=False)
                except json.JSONDecodeError:
                    continue
    raise ValueError(f"JSON を抽出できませんでした: {text[:300]}")


class LLMClient:
    def __init__(self, config: Config):
        self.cfg = config
        self.client = genai.Client(api_key=config.api_key)
        self.model = config.get("llm", "model", default="gemini-3.5-flash")
        # 敵対的審査・物理検査は別モデルで行い、自己採点バイアスを断つ
        self.adversary_model = config.get(
            "llm", "adversary_model", default="gemini-2.5-flash"
        )
        self.embedding_model = config.get(
            "llm", "embedding_model", default="gemini-embedding-001"
        )
        self.limiter = RateLimiter(
            config.get("llm", "requests_per_minute", default=8)
        )
        self.max_retries = config.get("llm", "max_retries", default=5)
        self.retry_base_wait = config.get("llm", "retry_base_wait_sec", default=20)
        # 深化ループの応答は項目が多く長い。既定の上限だと JSON が途中で
        # 切れてサイクルごと落ちるため、明示的に大きく取る。
        self.max_output_tokens = config.get(
            "llm", "max_output_tokens", default=16384
        )
        self.call_count = 0

    # ------------------------------------------------------------------
    def _with_retry(self, fn, what: str):
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            waited = self.limiter.wait()
            if waited > 0.5:
                log.debug("rate limiter waited %.1fs before %s", waited, what)
            try:
                self.call_count += 1
                return fn()
            except genai_errors.APIError as e:
                last_err = e
                code = getattr(e, "code", None)
                if code in (429, 500, 502, 503):
                    wait = self.retry_base_wait * (2**attempt)
                    log.warning(
                        "%s: API error %s — %.0fs 待機して再試行 (%d/%d)",
                        what, code, wait, attempt + 1, self.max_retries,
                    )
                    time.sleep(wait)
                    continue
                raise
            except OutputTruncatedError:
                # 投げ直しても同じ結果。待たずに即座に諦める。
                log.warning("%s: 出力が長すぎて打ち切られました — 中止", what)
                raise
            except Exception as e:  # ネットワーク断など
                last_err = e
                wait = self.retry_base_wait * (2**attempt)
                log.warning(
                    "%s: %s — %.0fs 待機して再試行 (%d/%d)",
                    what, e, wait, attempt + 1, self.max_retries,
                )
                time.sleep(wait)
        raise RuntimeError(f"{what}: 再試行上限に達しました") from last_err

    # ------------------------------------------------------------------
    def generate(
        self,
        prompt: str,
        *,
        system: str | None = None,
        temperature: float = 0.7,
        json_mode: bool = False,
        what: str = "generate",
        model: str | None = None,
    ) -> str:
        """model を指定すると既定の生成モデル以外(例: 敵対審査用)を使う。"""
        target_model = model or self.model

        def _call() -> str:
            cfg = genai_types.GenerateContentConfig(
                temperature=temperature,
                system_instruction=system,
                response_mime_type="application/json" if json_mode else None,
                max_output_tokens=self.max_output_tokens,
            )
            resp = self.client.models.generate_content(
                model=target_model, contents=prompt, config=cfg
            )
            # 出力上限で打ち切られると JSON が途中で切れてパースに失敗する。
            # 黙って壊れた JSON を返さず、明示的に失敗させて再試行させる。
            for cand in resp.candidates or []:
                if str(getattr(cand, "finish_reason", "")).endswith("MAX_TOKENS"):
                    raise OutputTruncatedError(
                        "出力が max_output_tokens で打ち切られました"
                        f"({self.max_output_tokens})"
                    )
            if not resp.text:
                raise RuntimeError("空の応答が返されました")
            return resp.text

        return self._with_retry(_call, what)

    def generate_json(self, prompt: str, **kwargs) -> Any:
        """JSON 応答を要求し、パースして返す。パース失敗時は1回だけ再生成。"""
        kwargs.setdefault("json_mode", True)
        text = self.generate(prompt, **kwargs)
        try:
            return _extract_json(text)
        except ValueError:
            log.warning("JSON パース失敗 — 再生成します (%s)", kwargs.get("what"))
            text = self.generate(prompt, **kwargs)
            return _extract_json(text)

    # ------------------------------------------------------------------
    def embed(self, texts: list[str]) -> np.ndarray:
        """テキスト群を埋め込みベクトル行列 (n, d) にする。"""
        def _call():
            return self.client.models.embed_content(
                model=self.embedding_model, contents=texts
            )

        resp = self._with_retry(_call, "embed")
        vecs = np.array([e.values for e in resp.embeddings], dtype=np.float64)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vecs / norms

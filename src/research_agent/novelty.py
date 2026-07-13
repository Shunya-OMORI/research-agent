"""埋め込みベースの新規性評価。

「LLM は学習分布の中心から出られない」問題への対策の中核。
偵察エージェントが列挙した『そのテーマで最も典型的な既知アプローチ』
(= 学習分布の中心のサンプル)、シードコーパス(トップ誌論文・
米国特許の要約)、および過去の実行で採択された全アイディアを
ローカルベクトル DB に蓄積し、生成アイディアの埋め込みがこの参照集合
から遠いほど高い新規性スコアを与える。

これによりモデルには「知っていること・既に出したこと」から離れる
明示的な勾配が掛かる。DB は実行横断で成長し続ける(知識の蓄積)。
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .llm import LLMClient
from .vectorstore import VectorStore

log = logging.getLogger("research_agent.novelty")


class NoveltyIndex:
    def __init__(self, llm: LLMClient, store: VectorStore):
        self.llm = llm
        self.store = store

    # ------------------------------------------------------------------
    def ensure_texts(self, texts: list[str], kind: str, source: str) -> int:
        """未格納のテキストだけ埋め込み、DB に追加する。追加件数を返す。"""
        texts = [t for t in texts if t.strip()]
        new_texts = self.store.missing(texts)
        added = 0
        # 埋め込み API のバッチ上限を考慮して分割
        for i in range(0, len(new_texts), 32):
            chunk = new_texts[i : i + 32]
            vecs = self.llm.embed(chunk)
            added += self.store.add(chunk, vecs, kind=kind, source=source)
        return added

    def load_corpus(self, corpus_path: Path) -> None:
        """シードコーパス (JSONL: {title, summary, ...}) を DB に取り込む。"""
        if not corpus_path.exists():
            log.warning("シードコーパスが見つかりません: %s", corpus_path)
            return
        texts = []
        with open(corpus_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                d = json.loads(line)
                texts.append(f"{d.get('title', '')}: {d.get('summary', '')}")
        self.ensure_texts(texts, kind="corpus", source=str(corpus_path.name))

    # ------------------------------------------------------------------
    def score(
        self, texts: list[str], exclude_source: str | None = None
    ) -> list[float]:
        """各テキストの新規性 (0-1)。参照集合との最大コサイン類似度の余事象。

        max-similarity(最近傍)を使うのは、「どれか一つの既知アプローチに
        酷似している」ことを平均で薄めないため。

        exclude_source: そのアイディア自身のために検索した先行技術を除外する。
        検索クエリはアイディア本文から作るので、得られた文献は必ずアイディアと
        意味的に近い。これを参照集合に含めたまま自身を測ると新規性は常に 0 に
        なり(実測で全案 novelty=0.00 になった)、指標が識別力を失う。
        """
        if not texts:
            return []
        if self.store.count == 0:
            return [0.5] * len(texts)
        q = self.llm.embed(texts)
        max_sim = self.store.max_similarity(q, exclude_source=exclude_source)
        return [float(np.clip(1.0 - s, 0.0, 1.0)) for s in max_sim]

    def filter_relevant(
        self,
        query_text: str,
        candidates: list[str],
        top_k: int,
        min_similarity: float = 0.35,
    ) -> list[int]:
        """候補のうちクエリと関連するものの添字を、関連度順に返す。

        特許検索は再現率を優先して広く引くため、同綴の別概念(例: "pet" が
        PET 樹脂の特許を拾う)が混入する。無関係な文献を批評エージェントへ
        渡すと §102/§103 の判断を誤らせるので、埋め込み類似度で足切りする。
        """
        if not candidates:
            return []
        vecs = self.llm.embed([query_text] + candidates)
        sims = vecs[1:] @ vecs[0]
        ranked = sorted(range(len(candidates)), key=lambda i: -sims[i])
        return [i for i in ranked if sims[i] >= min_similarity][:top_k]

    @property
    def size(self) -> int:
        return self.store.count

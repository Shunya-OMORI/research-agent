"""Quality-Diversity アーカイブ(MAP-Elites)。

品質(複合スコア)の一軸最適化は同質なアイディアへの収束(モード崩壊)
を招く。そこで (技術領域 × 新規性ビン) の2次元グリッドにアイディアを
配置し、各セルで最良の個体のみ保持する。親サンプリングはセル一様なので、
探索は常に多様な系譜から出発し、ループに陥らない。
"""
from __future__ import annotations

import json
import logging
import random
from pathlib import Path

from .schema import Idea

log = logging.getLogger("research_agent.archive")

# 技術領域の行動記述子(知能情報システム工学の主要領域)
DOMAIN_BUCKETS = [
    "llm_agents",        # LLM・エージェント・NLP
    "ml_systems",        # 機械学習システム・計算基盤
    "circuits_devices",  # 電気電子回路・半導体デバイス
    "photonics_quantum", # フォトニクス・量子技術
    "robotics_control",  # ロボティクス・制御
    "comms_networks",    # 通信・ネットワーク
    "bio_neuro",         # バイオ・ニューロモルフィック
    "energy_power",      # エネルギー・パワーエレクトロニクス
]


class MapElitesArchive:
    def __init__(self, novelty_bins: int = 5):
        self.novelty_bins = novelty_bins
        # cell key: (domain_bucket, novelty_bin) -> Idea
        self.cells: dict[tuple[str, int], Idea] = {}

    # ------------------------------------------------------------------
    def _cell_key(self, idea: Idea, domain_bucket: str) -> tuple[str, int]:
        b = min(
            int(idea.embedding_novelty * self.novelty_bins), self.novelty_bins - 1
        )
        return (domain_bucket, b)

    def try_insert(self, idea: Idea, domain_bucket: str) -> bool:
        """セルが空か、既存個体よりスコアが高ければ置き換える。"""
        if domain_bucket not in DOMAIN_BUCKETS:
            domain_bucket = "llm_agents"
        key = self._cell_key(idea, domain_bucket)
        incumbent = self.cells.get(key)
        if incumbent is None or idea.composite > incumbent.composite:
            self.cells[key] = idea
            log.info(
                "アーカイブ更新 cell=%s score=%.3f 「%s」",
                key, idea.composite, idea.title,
            )
            return True
        return False

    # ------------------------------------------------------------------
    def sample_parents(self, k: int, rng: random.Random | None = None) -> list[Idea]:
        """セル一様サンプリング(占有セルから重複なしで最大 k 個)。"""
        rng = rng or random
        occupied = list(self.cells.values())
        if not occupied:
            return []
        rng.shuffle(occupied)
        return occupied[:k]

    def best(self, n: int = 5) -> list[Idea]:
        return sorted(
            self.cells.values(), key=lambda i: i.composite, reverse=True
        )[:n]

    @property
    def best_score(self) -> float:
        return max((i.composite for i in self.cells.values()), default=0.0)

    @property
    def coverage(self) -> float:
        total = len(DOMAIN_BUCKETS) * self.novelty_bins
        return len(self.cells) / total

    # ------------------------------------------------------------------
    def save(self, path: Path) -> None:
        data = {
            f"{d}|{b}": idea.to_dict() for (d, b), idea in self.cells.items()
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path, novelty_bins: int = 5) -> "MapElitesArchive":
        archive = cls(novelty_bins=novelty_bins)
        if not path.exists():
            return archive
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for key, d in data.items():
            domain, b = key.rsplit("|", 1)
            archive.cells[(domain, int(b))] = Idea.from_dict(d)
        return archive

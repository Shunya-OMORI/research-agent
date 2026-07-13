"""ローカル永続ベクトル DB(SQLite + numpy)。

コーパス・既知アプローチ・採択アイディアの埋め込みを実行横断で蓄積する
知識基盤。テキストの SHA-256 で重複排除するため、同じテキストを何度
登録しても埋め込み API は再呼び出しされない。

数万件・3072次元程度なら numpy の総当たりコサイン検索で十分高速なため、
外部の ANN ライブラリには依存しない。
"""
from __future__ import annotations

import hashlib
import logging
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np

log = logging.getLogger("research_agent.vectorstore")


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class VectorStore:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS entries (
                id INTEGER PRIMARY KEY,
                hash TEXT UNIQUE NOT NULL,
                text TEXT NOT NULL,
                kind TEXT NOT NULL,
                source TEXT NOT NULL,
                created TEXT NOT NULL,
                dim INTEGER NOT NULL,
                vec BLOB NOT NULL
            )
            """
        )
        self.conn.commit()
        self._matrix: np.ndarray | None = None  # メモリキャッシュ (n, d)
        self._sources: list[str] = []           # 各行の source(除外フィルタ用)

    # ------------------------------------------------------------------
    def missing(self, texts: list[str]) -> list[str]:
        """まだ格納されていないテキストのみ返す(埋め込み節約用)。"""
        result = []
        seen: set[str] = set()
        for t in texts:
            h = _hash(t)
            if h in seen:
                continue
            seen.add(h)
            row = self.conn.execute(
                "SELECT 1 FROM entries WHERE hash = ?", (h,)
            ).fetchone()
            if row is None:
                result.append(t)
        return result

    def add(
        self, texts: list[str], vectors: np.ndarray, kind: str, source: str
    ) -> int:
        """正規化済みベクトルとともに登録。重複はスキップ。追加件数を返す。"""
        assert len(texts) == len(vectors)
        added = 0
        now = datetime.now().isoformat(timespec="seconds")
        for t, v in zip(texts, vectors):
            try:
                self.conn.execute(
                    "INSERT INTO entries (hash, text, kind, source, created, dim, vec)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        _hash(t), t, kind, source, now,
                        len(v), np.asarray(v, dtype=np.float32).tobytes(),
                    ),
                )
                added += 1
            except sqlite3.IntegrityError:
                continue  # 既存
        self.conn.commit()
        if added:
            self._matrix = None  # キャッシュ無効化
            log.info(
                "ベクトルDB: %d 件追加 (kind=%s, 計 %d 件)", added, kind, self.count
            )
        return added

    # ------------------------------------------------------------------
    @property
    def count(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]

    def _load_matrix(self) -> tuple[np.ndarray, list[str]] | None:
        if self._matrix is None:
            rows = self.conn.execute(
                "SELECT dim, vec, source FROM entries"
            ).fetchall()
            if not rows:
                return None
            dim = rows[0][0]
            vecs, sources = [], []
            for d, blob, source in rows:
                # 埋め込みモデル変更などで次元が異なる行は除外
                if d != dim:
                    continue
                vecs.append(np.frombuffer(blob, dtype=np.float32))
                sources.append(source)
            if not vecs:
                return None
            self._matrix = np.vstack(vecs).astype(np.float64)
            self._sources = sources
        return self._matrix, self._sources

    def max_similarity(
        self, query_vecs: np.ndarray, exclude_source: str | None = None
    ) -> np.ndarray:
        """各クエリベクトルと格納ベクトルとの最大コサイン類似度。

        exclude_source: この source で登録されたエントリを比較対象から外す。
        あるアイディアのために検索した先行技術は、そのアイディア自身と必ず
        意味的に近いため、含めたままだと新規性が常に 0 になる(検索が上手い
        ほど新規性が消える、という自己破壊的な構造になる)。自身の検索由来の
        文献だけを外すことで、この選択バイアスを取り除く。
        """
        loaded = self._load_matrix()
        if loaded is None:
            return np.full(len(query_vecs), 0.5)
        matrix, sources = loaded
        if exclude_source is not None:
            mask = np.array([s != exclude_source for s in sources])
            matrix = matrix[mask]
            if matrix.shape[0] == 0:
                return np.full(len(query_vecs), 0.5)
        return (query_vecs @ matrix.T).max(axis=1)

    def close(self) -> None:
        self.conn.close()

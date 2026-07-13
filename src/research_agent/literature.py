"""外部文献グラウンディング。

「LLM が記憶している既知アプローチ」ではなく、実在の論文・特許を新規性の
参照集合に据えるためのモジュール。これがないと新規性判定は閉じた系の中の
自己申告に留まり、特許性(§102 先行技術)の判断が原理的に不可能になる。

利用 API(いずれも本文取得はせず、タイトル+要約のみを使う):
- OpenAlex : 論文メタデータ。キー不要。polite pool のため UA に連絡先を入れる。
- arXiv    : プレプリント。キー不要。遅く 429 を返しやすいので間隔を広めに取る。
- EPO OPS  : 特許。**日本(JP)を含む100以上の特許庁**をカバーする本命の経路。
             .env の EPO_OPS_KEY / EPO_OPS_SECRET が必要。
- USPTO ODP: 米国特許出願。.env の USPTO_API_KEY が必要(任意)。

特許検索の経路について:

【推奨】EPO OPS (Open Patent Services)
  欧州特許庁が提供する公式 REST API。日本(JPO)・米国(USPTO)・中国・韓国・WIPO
  など 100 以上の特許庁のデータを CQL でキーワード検索できる。
  https://developers.epo.org/user/register で無料登録し(本人確認は不要)、
  OAuth2 の Consumer Key / Secret を発行して .env に設定する:
      EPO_OPS_KEY=...
      EPO_OPS_SECRET=...
  無料枠は月 4GB。日本の特許を先行技術に含めたい場合はこの経路を使う。

【任意】USPTO ODP
  旧 PatentsView API の統合先。米国のみ。キー発行には USPTO.gov アカウントの
  ID.me 本人確認が必要で(2026-06-18 以降必須)、ハードルが高い。
  収録は 2001-01-01 以降の出願に限られる。EPO OPS が米国もカバーするため、
  必須ではない。

いずれのキーも無い場合、特許検索は自動的にスキップされ、論文(OpenAlex/arXiv)
のみで新規性を判定する。

なお、日本特許庁の「特許情報取得API」は出願番号等を指定した手続情報の取得が
主眼でキーワード全文検索に向かず、利用申請も要するため採用していない。

重要な限界: ここでの特許検索はあくまで有望案を絞り込む篩であり、特許性の
最終判断はできない。出願を狙う段階では弁理士による正式な先行技術調査を
別途行うこと。
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass

log = logging.getLogger("research_agent.literature")

USER_AGENT = "research-agent/0.1 (mailto:{email})"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}


USPTO_SEARCH_URL = "https://api.uspto.gov/api/v1/patent/applications/search"
EPO_TOKEN_URL = "https://ops.epo.org/3.2/auth/accesstoken"
EPO_SEARCH_URL = "https://ops.epo.org/3.2/rest-services/published-data/search/biblio"
# RobotDetected を食らった後、EPO への問い合わせを止める秒数
EPO_COOLDOWN_SEC = 120


@dataclass
class PriorArt:
    source: str  # openalex / arxiv / uspto
    ident: str
    title: str
    abstract: str
    year: int | None = None
    url: str = ""

    def as_text(self) -> str:
        """埋め込み・プロンプト用の1行表現。"""
        abstract = re.sub(r"\s+", " ", self.abstract).strip()
        return f"{self.title}: {abstract[:600]}"

    def citation(self) -> str:
        year = self.year or "n.d."
        return f"[{self.source}:{self.ident}] ({year}) {self.title}"


def _parse_odp_response(data: dict) -> list[PriorArt]:
    """USPTO ODP のレスポンスを PriorArt へ変換する。

    ODP の応答は `patentFileWrapperDataBag` に出願を並べ、書誌は
    `applicationMetaData` に入る。ただし要約(abstract)の格納位置は
    エンドポイントにより揺れるため、複数の候補を順に探す。
    構造が想定と異なる場合は空リストを返し、論文のみで判定を続行する。

    注: 開発者は ODP の API キーを保有していないため、この経路は実 API では
    未検証である(パース経路のみユニットテストで担保)。キー取得後に
    実レスポンスで検証すること。
    """
    out: list[PriorArt] = []
    for p in data.get("patentFileWrapperDataBag", []) or []:
        meta = p.get("applicationMetaData", {}) or {}
        title = meta.get("inventionTitle") or p.get("inventionTitle") or ""
        if not title:
            continue
        appnum = str(
            p.get("applicationNumberText")
            or meta.get("applicationNumberText")
            or ""
        )
        abstract = ""
        for holder in (meta, p):
            for key in ("abstractText", "abstract"):
                value = holder.get(key)
                if isinstance(value, list):
                    value = " ".join(str(v) for v in value)
                if value:
                    abstract = str(value)
                    break
            if abstract:
                break
        date = str(meta.get("filingDate") or meta.get("grantDate") or "")
        out.append(
            PriorArt(
                source="uspto",
                ident=appnum,
                title=str(title),
                abstract=abstract,
                year=int(date[:4]) if date[:4].isdigit() else None,
                url=f"https://patentcenter.uspto.gov/applications/{appnum}",
            )
        )
    return out


# CQL の語 AND 結合で足切りされないよう、内容語だけを残す
_EPO_STOPWORDS = frozenset(
    """a an and or of for the to in on with by using based via from at as
    system systems method methods device devices apparatus""".split()
)
def _epo_terms(query: str) -> list[str]:
    """検索語から CQL 用の内容語を抽出する(順序は元のクエリ順)。"""
    terms: list[str] = []
    for w in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", query.lower()):
        if w in _EPO_STOPWORDS or w in terms:
            continue
        terms.append(w)
    return terms


def _build_epo_cql(query: str, max_terms: int = 3) -> str:
    """検索語から EPO の CQL を組み立てる。

    `ta="a b c"` はフレーズ完全一致と解釈され、まずヒットしない
    (実 API で 404 SERVER.EntityNotFound を確認)。そこで内容語に分解し
    `ta="word1" and ta="word2"` の AND 結合にする。

    語を増やすほど AND で絞られ、4 語では 0 件になることも実測した。
    呼び出し側は max_terms を減らしながら再試行する(search_epo 参照)。

    2 語へ落とすときは先頭 2 語ではなく「最初の語 + 最後の内容語」を採る。
    英語の技術クエリは「対象 … 手法」の語順で両端の情報量が大きいのに対し、
    中間の語を拾うと意味がずれる。実際 "pet separation anxiety monitoring"
    の先頭 2 語は "pet and separation" となり、PET 樹脂の分離膜特許を
    引いてしまった(実 API で確認)。両端なら "pet and monitoring" となる。
    """
    terms = _epo_terms(query)
    if not terms:
        return ""
    if max_terms >= len(terms):
        chosen = terms
    elif max_terms == 2:
        chosen = [terms[0], terms[-1]]
    else:
        chosen = terms[:max_terms]
    return " and ".join(f'ta="{t}"' for t in chosen)


def _as_list(value) -> list:
    """EPO の JSON は要素が1件だと配列を畳んで dict にするため、常に list 化する。"""
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def _epo_text(node) -> str:
    """EPO の {"$": "text"} 形式(または文字列/リスト)からテキストを取り出す。"""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    if isinstance(node, dict):
        return str(node.get("$", ""))
    if isinstance(node, list):
        return " ".join(_epo_text(v) for v in node if v)
    return str(node)


def _parse_epo_response(data: dict) -> list[PriorArt]:
    """EPO OPS の biblio 検索レスポンスを PriorArt へ変換する。

    OPS の JSON は XML 由来で入れ子が深く、要素数によって dict と list が
    入れ替わる。想定と異なる構造でも落ちずに空リストを返す。
    """
    try:
        root = data["ops:world-patent-data"]["ops:biblio-search"]
        docs = root["ops:search-result"]["exchange-documents"]
    except (KeyError, TypeError):
        return []

    out: list[PriorArt] = []
    for wrapper in _as_list(docs):
        for doc in _as_list(wrapper.get("exchange-document")):
            if not isinstance(doc, dict):
                continue
            country = str(doc.get("@country", ""))
            number = str(doc.get("@doc-number", ""))
            kind = str(doc.get("@kind", ""))
            ident = f"{country}{number}{kind}"

            biblio = doc.get("bibliographic-data", {}) or {}
            # 発明の名称は言語ごとに複数入りうる。英語を優先しつつ何かは拾う。
            titles = _as_list(biblio.get("invention-title"))
            title = ""
            for t in titles:
                text = _epo_text(t)
                if not text:
                    continue
                if isinstance(t, dict) and t.get("@lang") == "en":
                    title = text
                    break
                title = title or text
            if not title:
                continue

            abstract = ""
            for ab in _as_list(doc.get("abstract")):
                text = _epo_text(ab.get("p") if isinstance(ab, dict) else ab)
                if text:
                    abstract = text
                    break

            year = None
            for pub in _as_list(
                (biblio.get("publication-reference", {}) or {}).get("document-id")
            ):
                date = _epo_text(
                    pub.get("date") if isinstance(pub, dict) else None
                )
                if date[:4].isdigit():
                    year = int(date[:4])
                    break

            out.append(
                PriorArt(
                    source="epo",
                    ident=ident,
                    title=title,
                    abstract=abstract,
                    year=year,
                    url=f"https://worldwide.espacenet.com/patent/search?q={ident}",
                )
            )
    return out


class _PoliteLimiter:
    """API ごとの最小間隔を守るリミッタ(Gemini のリミッタとは独立)。"""

    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self._lock = threading.Lock()
        self._last = 0.0

    def wait(self) -> None:
        with self._lock:
            delta = time.monotonic() - self._last
            if delta < self.min_interval:
                time.sleep(self.min_interval - delta)
            self._last = time.monotonic()


def _fetch(url: str, email: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT.format(email=email)}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _invert_abstract(inverted: dict | None) -> str:
    """OpenAlex の abstract_inverted_index を平文へ復元する。"""
    if not inverted:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return " ".join(w for _, w in positions)


class LiteratureSearch:
    def __init__(
        self,
        email: str = "research-agent@example.com",
        max_results: int = 8,
        enable_patents: bool = True,
        priority_countries: list[str] | None = None,
    ):
        self.email = email
        self.max_results = max_results
        self.enable_patents = enable_patents
        # 全世界検索だけでは出願件数の多い国に埋もれるため、必ず国別にも引く国
        self.priority_countries = [
            c for c in (priority_countries or ["JP"]) if re.fullmatch(r"[A-Z]{2}", c)
        ]
        # 旧 PATENTSVIEW_API_KEY も後方互換で受け付ける
        self.patents_key = os.environ.get("USPTO_API_KEY", "") or os.environ.get(
            "PATENTSVIEW_API_KEY", ""
        )
        self.epo_key = os.environ.get("EPO_OPS_KEY", "")
        self.epo_secret = os.environ.get("EPO_OPS_SECRET", "")
        self._epo_token = ""
        self._epo_token_expiry = 0.0

        self._openalex = _PoliteLimiter(0.2)
        # arXiv は遅く 429 を返しやすい。間隔を広めに取り、タイムアウトは
        # 短くして失敗を早める(OpenAlex 側の結果があるので続行できる)。
        self._arxiv = _PoliteLimiter(5.0)
        self._patents = _PoliteLimiter(1.0)
        # EPO は連続アクセスを CLIENT.RobotDetected (403) で弾く。実測で
        # 1 秒間隔だと検索の途中から全滅したため、間隔を広く取る。
        self._epo = _PoliteLimiter(3.0)
        self._epo_cooldown_until = 0.0

        if enable_patents and not (self.epo_key and self.epo_secret):
            if self.patents_key:
                log.info("特許検索: USPTO ODP のみ有効(米国のみ)")
            else:
                log.warning(
                    "特許検索が無効です(論文のみで新規性を判定します)。"
                    "日本を含む各国特許を先行技術に含めるには、"
                    "https://developers.epo.org/user/register で無料登録し、"
                    ".env に EPO_OPS_KEY と EPO_OPS_SECRET を設定してください。"
                )

    # ------------------------------------------------------------------
    def search_openalex(self, query: str) -> list[PriorArt]:
        self._openalex.wait()
        url = (
            "https://api.openalex.org/works?search="
            + urllib.parse.quote(query)
            + f"&per-page={self.max_results}"
            "&select=id,title,publication_year,abstract_inverted_index"
        )
        try:
            data = json.loads(_fetch(url, self.email))
        except Exception as e:
            log.warning("OpenAlex 検索失敗 (%s): %s", query[:50], e)
            return []
        out = []
        for w in data.get("results", []):
            title = w.get("title") or ""
            abstract = _invert_abstract(w.get("abstract_inverted_index"))
            if not title:
                continue
            out.append(
                PriorArt(
                    source="openalex",
                    ident=str(w.get("id", "")).rsplit("/", 1)[-1],
                    title=title,
                    abstract=abstract,
                    year=w.get("publication_year"),
                    url=str(w.get("id", "")),
                )
            )
        return out

    # ------------------------------------------------------------------
    def search_arxiv(self, query: str) -> list[PriorArt]:
        self._arxiv.wait()
        url = (
            "http://export.arxiv.org/api/query?search_query=all:"
            + urllib.parse.quote(f'"{query}"')
            + f"&max_results={self.max_results}"
        )
        try:
            root = ET.fromstring(_fetch(url, self.email, timeout=12))
        except Exception as e:
            log.warning("arXiv 検索失敗 (%s): %s", query[:50], e)
            return []
        out = []
        for entry in root.findall("atom:entry", ARXIV_NS):
            title = (entry.findtext("atom:title", "", ARXIV_NS) or "").strip()
            summary = (entry.findtext("atom:summary", "", ARXIV_NS) or "").strip()
            ident = (entry.findtext("atom:id", "", ARXIV_NS) or "").strip()
            published = entry.findtext("atom:published", "", ARXIV_NS) or ""
            if not title:
                continue
            year = int(published[:4]) if published[:4].isdigit() else None
            out.append(
                PriorArt(
                    source="arxiv",
                    ident=ident.rsplit("/", 1)[-1],
                    title=title,
                    abstract=summary,
                    year=year,
                    url=ident,
                )
            )
        return out

    # ------------------------------------------------------------------
    def _epo_access_token(self) -> str:
        """OAuth2 client_credentials でアクセストークンを取得(20分有効)。"""
        if self._epo_token and time.time() < self._epo_token_expiry:
            return self._epo_token
        credentials = base64.b64encode(
            f"{self.epo_key}:{self.epo_secret}".encode()
        ).decode()
        req = urllib.request.Request(
            EPO_TOKEN_URL,
            data=b"grant_type=client_credentials",
            headers={
                "Authorization": f"Basic {credentials}",
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read())
        self._epo_token = str(data.get("access_token", ""))
        # 実際の有効期限より少し早めに失効させ、境界での 401 を避ける
        expires_in = float(data.get("expires_in", 1200))
        self._epo_token_expiry = time.time() + max(expires_in - 60, 60)
        return self._epo_token

    def search_epo(self, query: str) -> list[PriorArt]:
        """EPO OPS による特許検索(日本 JP を含む 100 以上の特許庁を横断)。

        国を指定しない検索は出願件数の多い国(実測では中国が 15 件中 14 件)に
        押し流され、日本の先行技術が埋もれる。そこで「全世界」に加えて
        priority_countries を国別に必ず引き、結果をマージする。
        """
        if not (self.enable_patents and self.epo_key and self.epo_secret):
            return []

        results: list[PriorArt] = []
        seen: set[str] = set()
        # 全世界検索と優先国検索は「独立に」フォールバックさせる。
        # 全世界がヒットした時点で打ち切ると、日本の先行技術が 0 件のまま
        # 見落とされる(実測でそうなった)。
        for country in [None, *self.priority_countries]:
            for art in self._search_epo_scope(query, country):
                if art.ident in seen:
                    continue
                seen.add(art.ident)
                results.append(art)
        return results

    def _search_epo_scope(
        self, query: str, country: str | None
    ) -> list[PriorArt]:
        """単一スコープ(全世界 or 特定国)の検索。語数を減らしながら再試行する。

        語を AND で結ぶため、語数が多いと 0 件になる(4 語で 0 件を実測)。
        ヒットするまで語数を落とす。ただし 1 語まで落とすと同綴の別概念に
        汚染されるため(例: "pet" が PET 樹脂の特許を拾う)、下限は 2 語。
        取得結果の関連度フィルタは呼び出し側(orchestrator)が埋め込みで行う。
        """
        for max_terms in (3, 2):
            cql = _build_epo_cql(query, max_terms)
            if not cql:
                return []
            if country:
                cql = f"{cql} and pn={country}"
            found = self._epo_query(cql)
            if found:
                return found
        return []

    def _epo_query(self, cql: str) -> list[PriorArt]:
        # RobotDetected を食らった直後は叩き続けても弾かれるだけなので休む
        if time.time() < self._epo_cooldown_until:
            return []
        self._epo.wait()
        url = (
            f"{EPO_SEARCH_URL}?q={urllib.parse.quote(cql)}"
            f"&Range=1-{min(self.max_results, 25)}"
        )
        try:
            token = self._epo_access_token()
            req = urllib.request.Request(
                url,
                headers={
                    "Authorization": f"Bearer {token}",
                    "Accept": "application/json",
                    "User-Agent": USER_AGENT.format(email=self.email),
                },
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read()[:200].decode("utf-8", "replace")
            # 401 はトークン失効の可能性があるため次回再取得させる
            if e.code == 401:
                self._epo_token = ""
            # ヒット0件は 404 SERVER.EntityNotFound で返る。異常ではない。
            if e.code == 404 and "EntityNotFound" in body:
                log.info("EPO OPS: 該当特許なし (%s)", cql)
                return []
            # 連続アクセスを検知されたら一定時間 EPO を休ませる。
            # 叩き続けると以後の検索が全滅する(実測)。
            if e.code == 403 and "RobotDetected" in body:
                self._epo_cooldown_until = time.time() + EPO_COOLDOWN_SEC
                log.warning(
                    "EPO OPS: アクセス過多を検知されたため %d 秒休止します",
                    EPO_COOLDOWN_SEC,
                )
                return []
            log.warning(
                "EPO OPS 検索失敗 (%s): HTTP %s %s", cql[:60], e.code, body
            )
            return []
        except Exception as e:
            log.warning("EPO OPS 検索失敗 (%s): %s", cql[:60], e)
            return []
        return _parse_epo_response(data)

    # ------------------------------------------------------------------
    def search_patents(self, query: str) -> list[PriorArt]:
        """米国特許出願検索(USPTO Open Data Portal)。

        キーがなければ空リストを返す(論文のみで新規性を判定する)。
        ODP は検索構文としてフィールド指定クエリを受け付けるため、
        発明の名称と要約の両方を対象に検索する。
        """
        if not (self.enable_patents and self.patents_key):
            return []
        self._patents.wait()
        # ODP の簡易クエリ構文。名称と要約の双方を対象にする。
        safe = re.sub(r'[":()\[\]{}]', " ", query).strip()
        q = f"inventionTitle:({safe}) OR abstractText:({safe})"
        url = (
            f"{USPTO_SEARCH_URL}?q={urllib.parse.quote(q)}"
            f"&limit={self.max_results}"
        )
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT.format(email=self.email),
                "X-API-Key": self.patents_key,
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            body = e.read()[:200].decode("utf-8", "replace")
            log.warning(
                "USPTO ODP 検索失敗 (%s): HTTP %s %s", query[:40], e.code, body
            )
            return []
        except Exception as e:
            log.warning("USPTO ODP 検索失敗 (%s): %s", query[:40], e)
            return []

        return _parse_odp_response(data)

    # ------------------------------------------------------------------
    def search_all(self, queries: list[str]) -> list[PriorArt]:
        """複数クエリを全ソースへ投げ、重複を除いて返す。"""
        seen: set[str] = set()
        results: list[PriorArt] = []
        for q in queries:
            for finder in (
                self.search_openalex,
                self.search_arxiv,
                self.search_epo,      # 日本を含む各国特許(本命)
                self.search_patents,  # 米国特許(キーがあれば補完)
            ):
                for art in finder(q):
                    key = art.title.lower().strip()
                    if key in seen:
                        continue
                    seen.add(key)
                    results.append(art)
        log.info(
            "先行技術検索: クエリ %d 件 → 実文献 %d 件を取得",
            len(queries), len(results),
        )
        return results

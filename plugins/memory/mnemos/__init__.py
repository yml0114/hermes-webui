"""
Mnemos memory plugin — MemoryProvider interface (v2.1, four-tier).

Local SQLite memory with:
  - Tiered decay (impression → context → core → belief)
  - Hybrid search (FTS5 + LIKE + tag + entity + decay + tier bonus)
  - Auto-promotion on hit thresholds
  - Stager-based progressive context injection
  - Mem0-style dedup + conflict resolution
  - MLP-style LLM-triggered memory writes
  - Per-session prefetch with quality-sensitive sync_turn

Config (config.yaml):
    memory:
      provider: mnemos
"""

from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import uuid
import hashlib
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional

from agent.memory_provider import MemoryProvider
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

# ── Search weights ────────────────────────────────────────────────────
_W_FTS = 0.40
_W_LIKE = 0.10
_W_TAG = 0.15
_W_ENTITY = 0.20
_W_TIER = 0.10  # tier bonus weight
_W_FRESHNESS = 0.05  # P2: boost for recently-used memories

# ── Tier constants ────────────────────────────────────────────────────
_TIER_ORDER = {"impression": 0, "context": 1, "core": 2, "belief": 3}
_TIER_BONUS = {"impression": 0.0, "context": 0.15, "core": 0.30, "belief": 0.50}
_TIER_PROMOTE_HITS = {"context": 5, "core": 20}   # auto-promote at these hit counts
_TIER_MAX_ARCHIVE = 10
_TIER_PREFETCH_MAX = 8    # max entries per prefetch
# ── P1: Ebbinghaus forgetting curve parameters ────────────────────────
_TIER_HALF_LIFE_DAYS = {
    "impression": 3,      # impression fades fast
    "context": 14,        # context lasts ~2 weeks
    "core": 90,           # core lasts ~3 months
    "belief": 3650,       # belief lasts ~10 years
}
_MIN_STABILITY_DAYS = 0.5
_SPACED_REP_BOOST = 1.3
_MAX_STABILITY_DAYS = 3650

def _compute_retention(touch_at: str, stability_days: float, now=None) -> float:
    """Ebbinghaus: R = e^(-dt / S). Returns retention in [0, 1]."""
    if now is None:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
    try:
        t_touch = datetime.fromisoformat(touch_at.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return 0.5
    dt_days = max(0.0, (now - t_touch).total_seconds() / 86400.0)
    s = max(_MIN_STABILITY_DAYS, stability_days)
    return math.exp(-dt_days / s)


def _initial_stability(tier: str) -> float:
    """Initial stability (days) for a new memory based on tier."""
    return _TIER_HALF_LIFE_DAYS.get(tier, 3)


def _boost_stability(current: float, hits: int) -> float:
    """Spaced repetition: boost stability on each hit."""
    new = current * _SPACED_REP_BOOST
    return min(new, _MAX_STABILITY_DAYS)
_TIER_CHAR_LIMIT = {
    "impression": 600,   # truncated for context efficiency
    "context": 1500,
    "core": 3000,
    "belief": 500,
}

# ── Dedup / quality ───────────────────────────────────────────────────
_DEDUP_THRESHOLD = 0.25       # merge when score > this (_act_remember)
_DEDUP_SYNC_THRESHOLD = 0.3  # skip sync_turn write when score > this (was 0.7 — hybrid_search rarely exceeds 0.4)

# ── Quality filters (sync_turn) ───────────────────────────────────────
_SKIP_GREETINGS = {
    "好", "好的", "嗯", "继续", "继续吧", "ok", "okay",
    "知道了", "明白", "收到", "谢谢", "感谢", "行", "可以",
    "对", "是的", "没问题", "好吧", "算了",
}


# ══════════════════════════════════════════════════════════════════════
#  DB helpers
# ══════════════════════════════════════════════════════════════════════

def _db_path(hermes_home: str = "") -> Path:
    home = Path(hermes_home).expanduser() if hermes_home else Path(get_hermes_home())
    return home / "mnemos.db"


def _db_exists(hermes_home: str = "") -> bool:
    p = _db_path(hermes_home)
    return p.exists() and p.stat().st_size > 0


def _connect(hermes_home: str = "") -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path(hermes_home)), timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def _query(
    sql: str,
    params: tuple = (),
    hermes_home: str = "",
    fetch: str = "all",
) -> Any:
    """Generic DB query: fetch='all', 'one', 'scalar', or 'exec'.

    Returns lastrowid when fetch='exec', rows otherwise.
    """
    conn = _connect(hermes_home)
    try:
        cur = conn.execute(sql, params)
        if fetch == "exec":
            conn.commit()
            return cur.lastrowid
        elif fetch == "one":
            row = cur.fetchone()
            return dict(row) if row else None
        elif fetch == "scalar":
            row = cur.fetchone()
            return row[0] if row else None
        else:
            return [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()


def _ensure_db(hermes_home: str = "") -> None:
    """Create DB + tables if they don't exist."""
    p = _db_path(hermes_home)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = _connect(hermes_home)
    try:
        # Drop stale FTS triggers first (schema changed from content-sync to standalone)
        for trig in ("fts_ins", "fts_del", "fts_upd"):
            conn.execute(f"DROP TRIGGER IF EXISTS {trig}")
        
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS impressions (
                rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_id TEXT UNIQUE,
                title TEXT DEFAULT '',
                content TEXT,
                scope_type TEXT DEFAULT 'tenant',
                scope_id TEXT DEFAULT '',
                tags_json TEXT DEFAULT '[]',
                parent_id TEXT DEFAULT '',
                related_json TEXT DEFAULT '[]',
                anchors_json TEXT DEFAULT '[]',
                entities_json TEXT DEFAULT '[]',
                beliefs_json TEXT DEFAULT '[]',
                embedding_model TEXT DEFAULT '',
                decay REAL DEFAULT 0.0,
                hits INTEGER DEFAULT 1,
                created_at TEXT,
                touched_at TEXT,
                memory_type TEXT DEFAULT 'timeless',
                state_key TEXT DEFAULT '',
                event_start TEXT,
                event_end TEXT,
                is_active INTEGER DEFAULT 1,
                temporal_precision TEXT DEFAULT '',
                tier TEXT DEFAULT 'impression',
                belief_score REAL DEFAULT 0.0,
                valid_from TEXT,
                valid_until TEXT,
                compression_parent TEXT,
                extra_json TEXT DEFAULT '{}'
            );

            CREATE TABLE IF NOT EXISTS entity_index (
                entity_id TEXT PRIMARY KEY,
                label TEXT,
                etype TEXT,
                memory_id TEXT,
                tier TEXT DEFAULT 'impression',
                created_at TEXT
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS impression_fts USING fts5(
                content, title,
                tokenize='unicode61 remove_diacritics 2'
            );

            CREATE INDEX IF NOT EXISTS idx_impressions_tier ON impressions(tier);
            CREATE INDEX IF NOT EXISTS idx_impressions_decay ON impressions(decay);
            CREATE INDEX IF NOT EXISTS idx_impressions_created ON impressions(created_at);

            -- P0.1 Knowledge Graph edges

            -- P0.3 Embedding persistence
            CREATE TABLE IF NOT EXISTS embeddings (
                entry_id TEXT PRIMARY KEY,
                model TEXT DEFAULT '',
                vector_json TEXT,
                dim INTEGER DEFAULT 0,
                created_at TEXT
            );

            CREATE TABLE IF NOT EXISTS patterns (
                entry_id    TEXT PRIMARY KEY,
                title       TEXT NOT NULL DEFAULT '',
                content     TEXT NOT NULL,
                scope_type  TEXT NOT NULL DEFAULT 'tenant',
                scope_id    TEXT NOT NULL DEFAULT '',
                tags_json   TEXT NOT NULL DEFAULT '[]',
                entities_json TEXT NOT NULL DEFAULT '[]',
                beliefs_json TEXT NOT NULL DEFAULT '[]',
                source_json TEXT NOT NULL DEFAULT '[]',
                confidence  TEXT NOT NULL DEFAULT 'tentative',
                decay       REAL NOT NULL DEFAULT 1.0,
                hits        INTEGER NOT NULL DEFAULT 0,
                created_at  TEXT NOT NULL,
                touched_at  TEXT NOT NULL,
                memory_type TEXT NOT NULL DEFAULT 'timeless',
                state_key   TEXT NOT NULL DEFAULT '',
                event_start TEXT,
                event_end   TEXT,
                is_active   INTEGER NOT NULL DEFAULT 1,
                temporal_precision TEXT NOT NULL DEFAULT 'day'
            );
            CREATE INDEX IF NOT EXISTS idx_pat_scope ON patterns(scope_type, scope_id);
            CREATE INDEX IF NOT EXISTS idx_pat_decay ON patterns(decay);

            CREATE TABLE IF NOT EXISTS principles (
                entry_id    TEXT PRIMARY KEY,
                title       TEXT NOT NULL DEFAULT '',
                content     TEXT NOT NULL,
                scope_type  TEXT NOT NULL DEFAULT 'universe',
                scope_id    TEXT NOT NULL DEFAULT '',
                tags_json   TEXT NOT NULL DEFAULT '[]',
                entities_json TEXT NOT NULL DEFAULT '[]',
                source_json TEXT NOT NULL DEFAULT '[]',
                confidence  TEXT NOT NULL DEFAULT 'bedrock',
                decay       REAL NOT NULL DEFAULT 1.0,
                hits        INTEGER NOT NULL DEFAULT 0,
                created_at  TEXT NOT NULL,
                touched_at  TEXT NOT NULL,
                memory_type TEXT NOT NULL DEFAULT 'timeless',
                state_key   TEXT NOT NULL DEFAULT '',
                event_start TEXT,
                event_end   TEXT,
                is_active   INTEGER NOT NULL DEFAULT 1,
                temporal_precision TEXT NOT NULL DEFAULT 'day'
            );
            CREATE INDEX IF NOT EXISTS idx_pri_scope ON principles(scope_type, scope_id);
            CREATE INDEX IF NOT EXISTS idx_pri_decay ON principles(decay);

            CREATE TABLE IF NOT EXISTS entity_cooccur (
                a           TEXT NOT NULL,
                b           TEXT NOT NULL,
                weight      INTEGER NOT NULL DEFAULT 1,
                last_seen   TEXT NOT NULL,
                PRIMARY KEY (a, b)
            );

            CREATE TABLE IF NOT EXISTS entity_edges (
                from_id     TEXT NOT NULL,
                to_id       TEXT NOT NULL,
                relation    TEXT NOT NULL DEFAULT 'related',
                weight      REAL NOT NULL DEFAULT 1.0,
                metadata    TEXT NOT NULL DEFAULT '{}',
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL,
                PRIMARY KEY (from_id, to_id, relation)
            );
            CREATE INDEX IF NOT EXISTS idx_edge_from ON entity_edges(from_id);
            CREATE INDEX IF NOT EXISTS idx_edge_to   ON entity_edges(to_id);
            CREATE INDEX IF NOT EXISTS idx_edge_rel  ON entity_edges(relation);

            CREATE TABLE IF NOT EXISTS belief_log (
                belief_id   TEXT PRIMARY KEY,
                memory_id   TEXT NOT NULL,
                content     TEXT NOT NULL,
                confidence  TEXT NOT NULL,
                source      TEXT,
                adopted_at  TEXT NOT NULL,
                superseded  TEXT,
                superseded_at TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_bel_mem ON belief_log(memory_id);

            -- P2: Retrieval feedback tracking
            CREATE TABLE IF NOT EXISTS retrieval_feedback (
                feedback_id TEXT PRIMARY KEY,
                entry_id TEXT NOT NULL,
                verdict TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_rf_entry ON retrieval_feedback(entry_id);

            -- P3: Deprecated memory support (add column if missing)
            -- ALTER TABLE is run separately below

            -- P4: Entity alias resolution
            CREATE TABLE IF NOT EXISTS entity_aliases (
                alias TEXT NOT NULL,
                canonical_entity_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (alias, canonical_entity_id)
            );

            -- P5: Temporal state machine
            CREATE TABLE IF NOT EXISTS temporal_states (
                state_key TEXT PRIMARY KEY,
                value TEXT,
                set_at TEXT,
                expires_at TEXT,
                source TEXT
            );

            -- P6: Evolution log
            CREATE TABLE IF NOT EXISTS evolution_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                evolver TEXT NOT NULL,
                action TEXT NOT NULL,
                entry_id TEXT,
                detail TEXT DEFAULT '{}',
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_evol_evolver ON evolution_log(evolver);
            CREATE INDEX IF NOT EXISTS idx_evol_time ON evolution_log(created_at);

            -- P7: Evolution state (persistent counters, params)
            CREATE TABLE IF NOT EXISTS evolution_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
        """)
        conn.commit()
    finally:
        conn.close()

    # P3: Add deprecated_at column if missing (ALTER TABLE IF NOT exists workaround)
    try:
        conn2 = _connect(hermes_home)
        try:
            conn2.execute("ALTER TABLE impressions ADD COLUMN deprecated_at TEXT")
            conn2.commit()
        except Exception:
            pass  # column already exists
        conn2.close()
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════
#  Text helpers
# ══════════════════════════════════════════════════════════════════════

_NON_WORD = re.compile(r"[^\w\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")


def _preprocess_for_fts5(text: str) -> str:
    """Separate CJK chars with spaces so unicode61 tokenizer can index each as a token."""
    if not text:
        return ""
    result = []
    for ch in text:
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0xF900 <= cp <= 0xFAFF:
            result.extend((" ", ch, " "))
        else:
            result.append(ch)
    return "".join(result)

_ENTITY_PATTERN = re.compile(
    r'[\u4e00-\u9fff]{2,8}|'
    r'\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*\b|'
    r'"([^"]+)"'
)

# ── Entity whitelist & stopwords ────────────────────────────────────────
_KNOWN_PEOPLE = {
    "梁", "梁哥", "陈策", "赵构", "李工", "小明", "前端小明",
    "小鱼", "小安", "老赵", "老王", "Alice", "Bob", "Charlie",
    "Dave", "Eve",
}
_KNOWN_PROJECTS = {
    "太一", "太一平台", "TaiYi", "Taiyi",
    "AI平行世界", "不尬",
    "english-learner", "bailongma", "CodeGraph",
}
_KNOWN_TECH = {
    "Python", "JavaScript", "TypeScript", "Vue", "React", "Next.js",
    "Hermes", "hermes", "Mnemos", "mnemos", "Hermes Agent",
    "FastAPI", "Django", "Flask", "SQLite", "PostgreSQL", "Redis",
    "Docker", "Kubernetes", "Linux", "Git", "Node", "MiMo", "DeepSeek",
    "OpenAI", "shadcn", "Tailwind", "FSD5", "CocoaPods", "Xcode",
    "React 19", "Next.js 16",
}
_ENTITY_STOPWORDS = {
    "的", "了", "是", "在", "我", "有", "和", "就", "不", "人",
    "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去",
    "你", "会", "着", "没有", "看", "好", "自己", "这", "他", "她",
    "它", "们", "什么", "那", "这个", "那个", "可以", "做", "用",
    "为", "等", "对", "把", "让", "被", "从", "以", "与", "但",
    "如果", "因为", "所以", "虽然", "而", "或", "以及", "关于",
    "来", "去", "过", "下", "中", "后", "前", "已", "再", "能",
    "需要", "应该", "如何", "怎么", "已经", "进行", "通过", "实现",
    "使用", "请", "让", "给", "帮", "讨论", "分析", "设计", "负责",
    "以下内容已截断", "以下", "内容", "截断", "已截断",
    # ── Transcript template labels (from [User]/[Assistant] prefixes) ──
    "User", "Assistant", "System", "Session", "Earlier", "This", "Your",
    "Let", "Note", "Reference", "Summary", "Context", "Turn",
}


def _tokenize(text: str) -> list[str]:
    tokens = _NON_WORD.sub(" ", text.lower()).split()
    seen = set()
    result = []
    for t in tokens:
        if not t or t in seen:
            continue
        # Keep single CJK chars (e.g. "梁", "王") — drop single ASCII letters
        is_single_cjk = len(t) == 1 and 0x4E00 <= ord(t) <= 0x9FFF
        if len(t) > 1 or is_single_cjk:
            seen.add(t)
            result.append(t)
    return result


def _classify_entity_type(name: str) -> str:
    """Classify entity into type: person, project, location, technology, concept, other."""
    if name in _KNOWN_PEOPLE:
        return "person"
    if name in _KNOWN_PROJECTS:
        return "project"
    if name in _KNOWN_TECH:
        return "technology"
    # Location
    cities = {"北京", "上海", "深圳", "广州", "杭州", "成都", "东京", "纽约", "伦敦", "香港"}
    if name in cities:
        return "location"
    # Project/tech indicators (regex fallback)
    if re.search(r'(?i)(-ai|-agent|agent|framework|lib|app|cli|sdk|api)', name):
        return "project"
    # All caps → project
    if name.isupper() and len(name) > 1:
        return "project"
    return "concept"


def _extract_entities(text: str, hermes_home: str = "") -> list[str]:
    """Extract entities using jieba segmentation + whitelist + English pattern matching."""
    entities = []
    seen = set()

    def _add(name: str):
        name = name.strip().strip('"').strip("'")
        if not name or name in seen or name in _ENTITY_STOPWORDS:
            return
        # Whitelist entries (esp. single-char names like 梁) bypass length check
        if len(name) < 2 and name not in _KNOWN_PEOPLE:
            return
        seen.add(name)
        entities.append(name)

    # 1. Whitelist hits first (highest confidence)
    for name in _KNOWN_PEOPLE | _KNOWN_PROJECTS | _KNOWN_TECH:
        if name in text:
            _add(name)

    # 2. jieba segmentation for Chinese text (POS filtering)
    try:
        import jieba.posseg as pseg
        for word, flag in pseg.cut(text):
            # Keep: n=名词, nr=人名, ns=地名, nt=机构, nz=其他专名, v=动词(仅已知词)
            if flag in ('nr', 'ns', 'nt', 'nz') and len(word) >= 2:
                _add(word)
            elif flag.startswith('n') and len(word) >= 3 and word not in _ENTITY_STOPWORDS:
                # General nouns: need >=3 chars to avoid noise
                _add(word)
    except ImportError:
        # Fallback: old regex approach if jieba unavailable
        for m in _ENTITY_PATTERN.finditer(text):
            word = m.group(1) or m.group(0)
            if word and len(word) >= 2:
                _add(word)

    # 3. English proper nouns / tech names (use lookahead instead of \b to handle CJK adjacency)
    for m in re.finditer(r'(?<![A-Za-z])[A-Z][a-z]+(?:[A-Z][a-z]+)*(?![A-Za-z])', text):
        word = m.group(0)
        if len(word) >= 3 and word not in _ENTITY_STOPWORDS:
            _add(word)

    # 4. Quoted strings (high-confidence entities)
    for m in re.finditer(r'"([^"]+)"', text):
        word = m.group(1).strip()
        if len(word) >= 2:
            _add(word)

    # P4: Resolve aliases → canonical entity names
    if hermes_home and entities:
        try:
            alias_map = _query(
                "SELECT alias, canonical_entity_id FROM entity_aliases",
                hermes_home=hermes_home,
            )
            if alias_map:
                # Build alias → canonical_label lookup
                canonical_ids = {r["canonical_entity_id"] for r in alias_map}
                if canonical_ids:
                    placeholders = ",".join("?" for _ in canonical_ids)
                    canonical_rows = _query(
                        f"SELECT entity_id, label FROM entity_index "
                        f"WHERE entity_id IN ({placeholders})",
                        tuple(canonical_ids), hermes_home=hermes_home,
                    )
                    id_to_label = {r["entity_id"]: r["label"] for r in canonical_rows}
                    alias_to_canonical = {
                        r["alias"]: id_to_label.get(r["canonical_entity_id"], "")
                        for r in alias_map
                    }
                    resolved = []
                    for ent in entities:
                        canonical = alias_to_canonical.get(ent, "")
                        if canonical and canonical != ent and canonical not in seen:
                            resolved.append(canonical)
                            seen.add(canonical)
                    entities.extend(resolved)
        except Exception:
            pass

    return entities[:15]  # Cap at 15 entities per memory


def _fts5_query(text: str, max_terms: int = 8) -> str:
    """Build FTS5 MATCH query from user search text.
    Handles mixed CJK+Latin tokens by splitting them.
    CJK: OR-joined individual chars for broad recall.
    English: quoted phrase.
    """
    terms = _tokenize(text)[:max_terms]
    if not terms:
        return ""

    def _split_mixed_cjk(token: str) -> list[str]:
        """Split a token into CJK and non-CJK segments."""
        segments = re.split(r'([一-鿿\u3040-\u30ff\uac00-\ud7af]+)', token)
        return [s for s in segments if s.strip()]

    def _build_cjk_query(cjk_str: str) -> str:
        """Build FTS5 query for CJK text."""
        processed = _preprocess_for_fts5(cjk_str).strip()
        if not processed:
            return ""
        chars = [c for c in processed.split() if c.strip()]
        if len(chars) <= 1:
            return f'"{chars[0]}"' if chars else ""
        return " OR ".join(chars)

    parts = []
    for t in terms:
        if not t:
            continue
        cjk_count = sum(1 for c in t if 0x4E00 <= ord(c) <= 0x9FFF)
        non_cjk_count = len(t) - cjk_count

        if cjk_count == 0:
            # Pure English: quoted phrase
            parts.append(f'"{t}"')
        elif non_cjk_count == 0:
            # Pure CJK: OR-join chars
            q = _build_cjk_query(t)
            if q:
                parts.append(q)
        else:
            # Mixed CJK+Latin: split and handle each segment
            segments = _split_mixed_cjk(t)
            for seg in segments:
                seg_cjk = sum(1 for c in seg if 0x4E00 <= ord(c) <= 0x9FFF)
                if seg_cjk > len(seg) * 0.5:
                    q = _build_cjk_query(seg)
                    if q:
                        parts.append(q)
                else:
                    parts.append(f'"{seg}"')

    parts = [p for p in parts if p]
    if not parts:
        return ""
    return " OR ".join(parts)


def _fts5_query_cjk_tokens(text: str) -> list[str]:
    """Return CJK-preprocessed tokens for BM25/TAG search compatibility.
    For CJK terms: split into individual chars so LIKE/FTS5 can match.
    For English terms: keep as-is.
    """
    tokens = _tokenize(text)
    result = []
    for t in tokens:
        if not t:
            continue
        cjk_count = sum(1 for c in t if 0x4E00 <= ord(c) <= 0x9FFF)
        if cjk_count > len(t) * 0.5:
            # CJK: expand to individual chars
            for ch in t:
                if 0x4E00 <= ord(ch) <= 0x9FFF:
                    result.append(ch)
        else:
            result.append(t)
    return result


def _chars_truncate(text: str, limit: int) -> str:
    """Truncate text to char limit, preserving whole sentences when possible."""
    if len(text) <= limit:
        return text
    truncated = text[:limit]
    last_period = truncated.rfind("。")
    if last_period > limit // 2:
        return text[: last_period + 1] + "…"
    last_dot = truncated.rfind(". ")
    if last_dot > limit // 2:
        return text[: last_dot + 1] + "…"
    return truncated + "…"


# ══════════════════════════════════════════════════════════════════════
#  Search functions
# ══════════════════════════════════════════════════════════════════════

def _fts_search(query: str, hermes_home: str = "", top_k: int = 10) -> list[dict]:
    fts_q = _fts5_query(query)
    if not fts_q:
        return []
    sql = """
        SELECT i.entry_id, i.title, i.content, i.tags_json, i.hits, i.decay,
               i.created_at, i.memory_type, i.entities_json, i.tier,
               bm25(impression_fts) as fts_score
        FROM impression_fts fts
        JOIN impressions i ON i.rowid = fts.rowid
        WHERE impression_fts MATCH ?
        ORDER BY bm25(impression_fts)
        LIMIT ?
    """
    return _query(sql, (fts_q, top_k), hermes_home=hermes_home)


def _keyword_search(query: str, hermes_home: str = "", top_k: int = 10) -> list[dict]:
    words = _tokenize(query)
    if not words:
        return []
    conditions = []
    params = []
    for w in words:
        if len(w) >= 2:
            conditions.append("content LIKE ?")
            params.append(f"%{w}%")
    if not conditions:
        return []
    sql = (
        "SELECT entry_id, title, content, tags_json, hits, decay, "
        "created_at, memory_type, entities_json, tier FROM impressions "
        "WHERE " + " OR ".join(conditions) +
        " ORDER BY hits DESC, decay ASC LIMIT ?"
    )
    params.append(top_k)
    return _query(sql, tuple(params), hermes_home=hermes_home)


def _tag_search(query: str, hermes_home: str = "", top_k: int = 10) -> list[dict]:
    tokens = _tokenize(query)
    if not tokens:
        return []
    conditions = " OR ".join(["tags_json LIKE ?" for _ in tokens])
    params = tuple(f"%{t}%" for t in tokens)
    sql = (
        "SELECT entry_id, title, content, tags_json, hits, decay, "
        "created_at, memory_type, entities_json, tier FROM impressions "
        f"WHERE ({conditions}) "
        "ORDER BY hits DESC, decay ASC LIMIT ?"
    )
    return _query(sql, params + (top_k,), hermes_home=hermes_home)


def _entity_search(query: str, hermes_home: str = "", top_k: int = 10) -> list[dict]:
    tokens = _tokenize(query)
    search_tokens = tokens if tokens else [query.strip().lower()]
    if not search_tokens:
        return []
    conditions = " OR ".join(["entities_json LIKE ?" for _ in search_tokens])
    params = tuple(f"%{t}%" for t in search_tokens)
    sql = (
        "SELECT entry_id, title, content, tags_json, hits, decay, "
        "created_at, memory_type, entities_json, tier FROM impressions "
        f"WHERE ({conditions}) "
        "ORDER BY hits DESC, decay ASC LIMIT ?"
    )
    results = _query(sql, params + (top_k,), hermes_home=hermes_home)
    # Strategy 2: If few results, also search via entity_index (handles single-char like 梁)
    if len(results) < 3 and search_tokens:
        try:
            conn = _connect(hermes_home)
            ei_conditions = " OR ".join(["label LIKE ?" for _ in search_tokens])
            ei_params = tuple(f"%{t}%" for t in search_tokens)
            ei_sql = (
                "SELECT DISTINCT e.memory_id FROM entity_index e "
                f"WHERE ({ei_conditions}) "
                "ORDER BY e.created_at DESC LIMIT ?"
            )
            ei_rows = conn.execute(ei_sql, ei_params + (top_k * 2,)).fetchall()
            seen_ids = {r["entry_id"] for r in results}
            for row in ei_rows:
                mid = row[0]
                if mid and mid not in seen_ids:
                    imp = conn.execute(
                        "SELECT entry_id, title, content, tags_json, hits, decay, "
                        "created_at, memory_type, entities_json, tier FROM impressions "
                        "WHERE entry_id = ?", (mid,)
                    ).fetchone()
                    if imp:
                        results.append(dict(imp))
                        seen_ids.add(mid)
            conn.close()
        except Exception:
            pass
    return results[:top_k]


# ══════════════════════════════════════════════════════════════════════
#  P0: Query Intent Understanding
# ══════════════════════════════════════════════════════════════════════

_NEG_PATTERNS = [
    (re.compile(r"(?:不要|不需要|别|排除|去掉|除了|除了?以外?|不要关于|无关)\s*(.{2,20})"), "exclude"),
    (re.compile(r"(?:不要|不需要|别|排除|去掉)\s*(.{2,10})"), "exclude"),
]


def _temporal_range(expr: str, now: "datetime") -> "tuple[str,str]|None":
    """Parse Chinese temporal expression → (start_date, end_date) ISO."""
    import datetime as _dt
    today = now.date()
    if "今天" in expr or "今日" in expr:
        return (today.isoformat(), today.isoformat())
    if "昨天" in expr or "昨日" in expr:
        d = today - _dt.timedelta(days=1)
        return (d.isoformat(), d.isoformat())
    if "前天" in expr or "前日" in expr:
        d = today - _dt.timedelta(days=2)
        return (d.isoformat(), d.isoformat())
    # 本周 / 上周 [+ 一二三四五六日]
    m = re.match(r"(?:上|本|这)(?:个)?周(.?)", expr)
    if m:
        suffix = m.group(1) or ""
        wd_map = {"一": 0, "二": 1, "三": 2, "四": 3, "五": 4, "六": 5, "日": 6, "天": 6}
        if suffix in wd_map:
            target_wd = wd_map[suffix]
            if "上" in expr:
                days_back = (today.weekday() - target_wd) % 7 + 7
                d = today - _dt.timedelta(days=days_back)
                return (d.isoformat(), d.isoformat())
            else:
                days_back = (today.weekday() - target_wd) % 7
                d = today - _dt.timedelta(days=days_back)
                return (d.isoformat(), d.isoformat())
        else:
            if "上" in expr:
                start = today - _dt.timedelta(days=today.weekday() + 7)
            else:
                start = today - _dt.timedelta(days=today.weekday())
            end = start + _dt.timedelta(days=6)
            return (start.isoformat(), end.isoformat())
    # 本月 / 上月
    m = re.match(r"(?:上|本|这)(?:个)?月", expr)
    if m:
        if "上" in expr:
            first_this = today.replace(day=1)
            last_end = first_this - _dt.timedelta(days=1)
            last_start = last_end.replace(day=1)
            return (last_start.isoformat(), last_end.isoformat())
        else:
            first = today.replace(day=1)
            if today.month == 12:
                last = today.replace(year=today.year + 1, month=1, day=1) - _dt.timedelta(days=1)
            else:
                last = today.replace(month=today.month + 1, day=1) - _dt.timedelta(days=1)
            return (first.isoformat(), last.isoformat())
    # 最近N天/周
    m = re.match(r"最近(\d+)(天|小时|周)", expr)
    if m:
        n = int(m.group(1))
        unit = m.group(2)
        if unit == "天":
            start = today - _dt.timedelta(days=n)
        elif unit == "周":
            start = today - _dt.timedelta(weeks=n)
        else:
            start = today
        return (start.isoformat(), today.isoformat())
    return None


class QueryIntent:
    """Parsed query intent: entities, temporal range, negations, type."""
    __slots__ = ("entities", "exclude_tokens", "temporal_start", "temporal_end",
                 "intent_type", "boost_entities", "raw_query")

    def __init__(self, raw_query: str):
        self.raw_query = raw_query
        self.entities: list[str] = []
        self.exclude_tokens: list[str] = []
        self.temporal_start: str = ""
        self.temporal_end: str = ""
        self.intent_type: str = "retrieve"
        self.boost_entities: list[str] = []


def _parse_query_intent(query: str) -> QueryIntent:
    """Parse user query → structured intent (zero-latency, pure rules)."""
    intent = QueryIntent(query)

    # 1. Negation extraction: grab phrase, then extract entities as keywords
    for pat, _ in _NEG_PATTERNS:
        for m in pat.finditer(query):
            phrase = m.group(1).strip()
            if not phrase:
                continue
            # Extract entity keywords from the negation phrase
            kw_entities = _extract_entities(phrase)
            if kw_entities:
                intent.exclude_tokens.extend(kw_entities)
            else:
                # Fallback: use the whole phrase as exclusion token
                if len(phrase) >= 2:
                    intent.exclude_tokens.append(phrase)
        if intent.exclude_tokens:
            intent.exclude_tokens = list(dict.fromkeys(intent.exclude_tokens))  # dedup preserving order
            intent.intent_type = "exclude"

    # 2. Temporal range
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for pat in [r"前天", r"昨天", r"今天",
                r"[上本这](?:个)?周[一二三四五六日天]?",
                r"[上本这](?:个)?月",
                r"最近\d+(?:天|小时|周)"]:
        m = re.search(pat, query)
        if m:
            tr = _temporal_range(m.group(0), now)
            if tr:
                intent.temporal_start, intent.temporal_end = tr
                if intent.intent_type == "retrieve":
                    intent.intent_type = "temporal"
                break

    # 3. Entities
    intent.entities = _extract_entities(query)
    intent.boost_entities = intent.entities[:5]

    # 4. Intent classification
    if re.match(r"^(?:谁|哪个人|什么人)", query):
        intent.intent_type = "entity_lookup"
    elif re.match(r"^(?:什么时候|几号|哪天|何时)", query):
        if not intent.temporal_start:
            intent.intent_type = "temporal"

    return intent


def _apply_intent_filters(results: list[dict], intent: QueryIntent) -> list[dict]:
    """Apply intent: hard-exclude negated tokens, soft-demote out-of-range temporal."""
    if not intent.exclude_tokens and not intent.temporal_start:
        return results
    filtered = []
    for r in results:
        content = (r.get("content", "") + " " + r.get("title", "")).lower()
        # Negation: hard exclude
        if intent.exclude_tokens:
            if any(tok.lower() in content for tok in intent.exclude_tokens):
                continue
        # Temporal: soft demotion
        if intent.temporal_start and intent.temporal_end:
            created = r.get("created_at", "")
            if created:
                try:
                    cd = created[:10]
                    if cd < intent.temporal_start or cd > intent.temporal_end:
                        r["score"] = r.get("score", 0) * 0.3
                except (ValueError, TypeError):
                    pass
        filtered.append(r)
    return filtered


def _hybrid_search(
    query: str,
    hermes_home: str = "",
    top_k: int = 8,
    scope_type: str | None = None,
    scope_id: str | None = None,
) -> list[dict]:
    """8-signal hybrid search with P0 intent understanding."""
    query_tokens = set(_tokenize(query))

    # P0: parse intent
    intent = _parse_query_intent(query)

    # Collect results from all signals
    fts_results = _fts_search(query, hermes_home, top_k=top_k * 3)
    like_results = _keyword_search(query, hermes_home, top_k=top_k * 2)
    tag_results = _tag_search(query, hermes_home, top_k=top_k)
    entity_results = _entity_search(query, hermes_home, top_k=top_k)
    bm25_results = _bm25_search(query, hermes_home, top_k=top_k * 2)

    # Load adaptive weights from DB (P1.5)
    w = _load_signal_weights(hermes_home)

    # Fuse: group by entry_id, compute weighted score
    fused: dict[str, dict] = {}

    def _norm_rank(results: list[dict]) -> dict[str, float]:
        """Map entry_id → normalized rank (1 = best)."""
        if not results:
            return {}
        max_r = len(results)
        return {r["entry_id"]: (max_r - i) / max_r for i, r in enumerate(results)}

    fts_ranks = _norm_rank(fts_results)
    like_ranks = _norm_rank(like_results)
    tag_ranks = _norm_rank(tag_results)
    entity_ranks = _norm_rank(entity_results)
    bm25_ranks = _norm_rank(bm25_results)

    all_eids = set(fts_ranks) | set(like_ranks) | set(tag_ranks) | set(entity_ranks) | set(bm25_ranks)

    # Pre-fetch all rows for details
    if all_eids:
        placeholders = ",".join("?" for _ in all_eids)
        rows = _query(
            f"SELECT entry_id, title, content, tags_json, hits, decay, "
            f"created_at, memory_type, entities_json, tier, touched_at, deprecated_at "
            f"FROM impressions WHERE entry_id IN ({placeholders})",
            tuple(all_eids), hermes_home=hermes_home,
        )
        row_map = {r["entry_id"]: r for r in rows}
    else:
        row_map = {}

    for eid in all_eids:
        # P1.1 BM25 signal + P1.5 adaptive weights
        w_fts = w.get("fts", _W_FTS)
        w_like = w.get("like", _W_LIKE)
        w_tag = w.get("tag", _W_TAG)
        w_entity = w.get("entity", _W_ENTITY)
        w_tier = w.get("tier", _W_TIER)
        score = (
            fts_ranks.get(eid, 0) * w_fts +
            like_ranks.get(eid, 0) * w_like +
            tag_ranks.get(eid, 0) * w_tag +
            entity_ranks.get(eid, 0) * w_entity +
            bm25_ranks.get(eid, 0) * 0.10  # BM25 signal weight
        )
        row = row_map.get(eid, {})
        tier = row.get("tier", "impression")
        tier_bonus = _TIER_BONUS.get(tier, 0)
        score = score * (1 - w_tier) + tier_bonus * w_tier

        # P1: Ebbinghaus retention scoring (replaces linear decay penalty)
        decay = row.get("decay", 0.0)
        touched = row.get("touched_at", "")
        hits = row.get("hits", 1)
        if touched:
            base_s = _TIER_HALF_LIFE_DAYS.get(tier, 3)
            stability = base_s * (1.0 + math.log2(max(1, hits)) * 0.3)
            # Apply current decay level to reduce stability
            stability *= max(0.2, 1.0 - decay * 0.8)
            retention = _compute_retention(touched, stability)
            score *= max(0.3, retention)
        else:
            score *= max(0.6, 1.0 - decay * 0.5)

        # Chronos: recency bonus (additive, not multiplicative)
        created = row.get("created_at", "")
        if created:
            try:
                from datetime import datetime as _dt, timezone as _tz
                created_dt = _dt.fromisoformat(created.replace("Z", "+00:00"))
                now = _dt.now(_tz.utc)
                age_hours = max(0.1, (now - created_dt).total_seconds() / 3600)
                # Additive: 0-6h → +0.08, 6-24h → +0.05, 24-72h → +0.02, >72h → 0
                if age_hours <= 6:
                    recency = 0.08
                elif age_hours <= 24:
                    recency = 0.05
                elif age_hours <= 72:
                    recency = 0.02
                else:
                    recency = 0.0
                score += recency
            except (ValueError, TypeError):
                pass
        # P2: Freshness boost — recently-used memories get a score bump
        touched_at = row.get("touched_at", "")
        if touched_at:
            try:
                from datetime import datetime as _dt, timezone as _tz
                touched_dt = _dt.fromisoformat(touched_at.replace("Z", "+00:00"))
                now_fresh = _dt.now(_tz.utc)
                hours_since_touch = max(0.0, (now_fresh - touched_dt).total_seconds() / 3600)
                # Within 1h → +0.05, within 6h → +0.03, within 24h → +0.01
                if hours_since_touch <= 1:
                    score += _W_FRESHNESS
                elif hours_since_touch <= 6:
                    score += _W_FRESHNESS * 0.6
                elif hours_since_touch <= 24:
                    score += _W_FRESHNESS * 0.2
            except (ValueError, TypeError):
                pass
        # Scope boost: prefer entries matching current session
        if scope_type and scope_id:
            if row.get("scope_type") == scope_type and row.get("scope_id") == scope_id:
                score += 0.3
        # Signal coverage boost: entries found by multiple signals are more relevant
        signal_count = sum(1 for r in [fts_ranks, like_ranks, tag_ranks, entity_ranks, bm25_ranks] if eid in r)
        if signal_count >= 3:
            score += 0.15  # 3+ signals: high confidence
        elif signal_count >= 2:
            score += 0.08  # 2 signals: moderate confidence

        # P0: Entity boost
        if intent.boost_entities:
            content_lower = (row.get("content", "") + " " + row.get("title", "")).lower()
            entity_hits = sum(1 for e in intent.boost_entities if e.lower() in content_lower)
            if entity_hits >= 3:
                score += 0.12
            elif entity_hits >= 1:
                score += 0.06

        fused[eid] = dict(row)
        fused[eid]["score"] = round(score, 4)

    # Sort by score descending, tier bonus for ties
    results = sorted(fused.values(), key=lambda r: (
        r.get("score", 0),
        _TIER_ORDER.get(r.get("tier", "impression"), 0),
    ), reverse=True)

    # Apply char limits per tier
    for r in results:
        tier = r.get("tier", "impression")
        limit = _TIER_CHAR_LIMIT.get(tier, 600)
        r["content"] = _chars_truncate(r["content"], limit)

    # P0: Apply intent filters
    results = _apply_intent_filters(results, intent)

    # P3: Exclude deprecated memories by default
    results = [r for r in results if not r.get("deprecated_at")]

    return results[:top_k]


def _auto_promote(hermes_home: str = "") -> dict:
    """Promote entries based on hit thresholds. Returns promotion stats."""
    stats = {"promoted_to_context": 0, "promoted_to_core": 0, "errors": 0}
    try:
        # impression → context
        ctx_candidates = _query(
            "SELECT entry_id, tier, hits FROM impressions "
            "WHERE tier='impression' AND hits >= ?",
            (_TIER_PROMOTE_HITS["context"],),
            hermes_home=hermes_home,
        )
        for row in ctx_candidates:
            _query(
                "UPDATE impressions SET tier='context', decay=0.3 WHERE entry_id=?",
                (row["entry_id"],),
                hermes_home=hermes_home, fetch="exec",
            )
        stats["promoted_to_context"] = len(ctx_candidates)

        # context → core
        core_candidates = _query(
            "SELECT entry_id, tier, hits FROM impressions "
            "WHERE tier='context' AND hits >= ?",
            (_TIER_PROMOTE_HITS["core"],),
            hermes_home=hermes_home,
        )
        for row in core_candidates:
            _query(
                "UPDATE impressions SET tier='core', decay=0.1 WHERE entry_id=?",
                (row["entry_id"],),
                hermes_home=hermes_home, fetch="exec",
            )
        stats["promoted_to_core"] = len(core_candidates)

        # Update entity_index tiers
        for tier_name in ("context", "core"):
            eids = _query(
                "SELECT entry_id FROM impressions WHERE tier=?",
                (tier_name,), hermes_home=hermes_home,
            )
            for row in eids:
                _query(
                    "UPDATE entity_index SET tier=? WHERE memory_id=?",
                    (tier_name, row["entry_id"]),
                    hermes_home=hermes_home, fetch="exec",
                )

        # Phase 3: Auto-cleanup — archive high-decay impression/context entries
        # Only touch entries with decay > 0.9 and tier < core
        cleanup = _query(
            "SELECT COUNT(*) FROM impressions "
            "WHERE decay > 0.9 AND tier IN ('impression', 'context') "
            "AND memory_type != 'timeless'",
            hermes_home=hermes_home, fetch="scalar",
        )
        if cleanup and cleanup > 20:
            # Soft-delete: mark as inactive, don't hard-delete
            _query(
                "UPDATE impressions SET is_active = 0 "
                "WHERE decay > 0.9 AND tier IN ('impression', 'context') "
                "AND memory_type != 'timeless' "
                "AND rowid NOT IN ("
                "  SELECT rowid FROM impressions "
                "  WHERE decay > 0.9 AND tier IN ('impression', 'context') "
                "  AND memory_type != 'timeless' "
                "  ORDER BY hits DESC LIMIT 5"
                ")",
                hermes_home=hermes_home, fetch="exec",
            )
            stats["cleaned"] = cleanup - 5  # keep top 5 by hits
            logger.info("Mnemos auto_cleanup: archived %d stale entries", stats["cleaned"])

        return stats
    except Exception as e:
        logger.warning("Mnemos auto_promote failed: %s", e)
        return {"promoted_to_context": 0, "promoted_to_core": 0, "errors": 1}


def _stage_context(
    query: str,
    hermes_home: str = "",
    core_max: int = 3,
    context_max: int = 5,
    scope_type: str | None = None,
    scope_id: str | None = None,
) -> dict:
    """Progressive context injection — tier-weighted staging."""
    all_results = _hybrid_search(query, hermes_home, top_k=20,
                                 scope_type=scope_type, scope_id=scope_id)
    if not all_results:
        return {"core": [], "context": [], "archive": [], "total": 0}

    max_score = max(r.get("score", 0) for r in all_results) or 1.0
    core_threshold = max_score * 0.7
    context_threshold = max_score * 0.35

    core: list[dict] = []
    context: list[dict] = []
    archive: list[dict] = []

    for r in all_results:
        tier = r.get("tier", "impression")
        score = r.get("score", 0)

        if score >= core_threshold and len(core) < core_max:
            r["_layer"] = "core"
            core.append(r)
        elif score >= context_threshold and len(context) < context_max:
            r["_layer"] = "context"
            context.append(r)
        elif len(archive) < _TIER_MAX_ARCHIVE:
            r["_layer"] = "archive"
            archive.append(r)

    return {
        "core": core,
        "context": context,
        "archive": archive,
        "total": len(core) + len(context) + len(archive),
    }


# ══════════════════════════════════════════════════════════════════════
#  P1.1 BM25 search
# ══════════════════════════════════════════════════════════════════════

def _bm25_search(
    query: str,
    hermes_home: str = "",
    top_k: int = 10,
) -> list[dict]:
    """BM25 search using FTS5 native ranking."""
    query_tokens = _fts5_query_cjk_tokens(query)
    if not query_tokens:
        return []
    # Use FTS5 match with BM25 ranking
    fts_query = " OR ".join(query_tokens)
    try:
        rows = _query(
            "SELECT i.rowid, i.entry_id, i.title, i.content, i.tags_json, "
            "i.hits, i.decay, i.created_at, i.memory_type, i.entities_json, i.tier, "
            "rank FROM impression_fts f "
            "JOIN impressions i ON i.rowid = f.rowid "
            "WHERE impression_fts MATCH ? "
            "ORDER BY rank LIMIT ?",
            (fts_query, top_k), hermes_home=hermes_home,
        )
        # Normalize BM25 scores (rank is negative, more negative = better)
        if not rows:
            return []
        min_rank = min(r.get("rank", 0) for r in rows)
        max_rank = max(r.get("rank", 0) for r in rows)
        rank_range = max_rank - min_rank or 1.0
        for r in rows:
            r["score"] = 1.0 - (r.get("rank", 0) - min_rank) / rank_range
            r.pop("rank", None)
        return rows
    except Exception:
        return []


# ══════════════════════════════════════════════════════════════════════
#  P1.2 Auto title generation
# ══════════════════════════════════════════════════════════════════════

def _generate_title(content: str) -> str:
    """Generate a short title from content — extractive, no LLM needed."""
    content = content.strip()
    if not content:
        return ""
    # Strip markdown / role prefixes
    clean = re.sub(r"^\[?(User|Assistant|Human|AI)\]?[:\s]*", "", content)
    clean = re.sub(r"^\[?User\]?\s*", "", clean)
    # Take first meaningful sentence
    sentences = re.split(r"[。！？.!?\n]", clean)
    title = ""
    for s in sentences:
        s = s.strip()
        if len(s) >= 4:
            title = s
            break
    if not title:
        title = clean[:40]
    # Truncate
    if len(title) > 60:
        title = title[:57] + "..."
    return title


# ══════════════════════════════════════════════════════════════════════
#  P1.4 Summary compression — compact older turns
# ══════════════════════════════════════════════════════════════════════

def _compress_old_impressions(
    hermes_home: str = "",
    keep_recent: int = 50,
    max_content_len: int = 300,
) -> dict:
    """Compress old impression content to save space."""
    # Find old impressions with long content
    rows = _query(
        "SELECT entry_id, content, LENGTH(content) as clen "
        "FROM impressions "
        "WHERE LENGTH(content) > ? "
        "ORDER BY created_at ASC LIMIT 200",
        (max_content_len * 2,), hermes_home=hermes_home,
    )
    compressed = 0
    for row in rows:
        entry_id = row["entry_id"]
        content = row["content"]
        if len(content) <= max_content_len:
            continue
        # Keep first 60% + last 40% with separator
        keep_head = int(max_content_len * 0.6)
        keep_tail = max_content_len - keep_head - 10
        compressed_content = content[:keep_head] + " ...\n" + content[-keep_tail:]
        _query(
            "UPDATE impressions SET content = ? WHERE entry_id = ?",
            (compressed_content, entry_id),
            hermes_home=hermes_home, fetch="exec",
        )
        compressed += 1
    return {"compressed": compressed, "checked": len(rows)}


# ══════════════════════════════════════════════════════════════════════
#  P1.5 Adaptive signal weights — learn from feedback
# ══════════════════════════════════════════════════════════════════════

def _load_signal_weights(hermes_home: str = "") -> dict[str, float]:
    """Load persisted adaptive weights from DB."""
    import json as _json
    weights = {"fts": _W_FTS, "like": _W_LIKE, "tag": _W_TAG,
               "entity": _W_ENTITY, "tier": _W_TIER}
    try:
        row = _query(
            "SELECT extra_json FROM impressions WHERE entry_id = ?",
            ("__signal_weights__",), hermes_home=hermes_home, fetch="one",
        )
        if row and row.get("extra_json"):
            saved = _json.loads(row["extra_json"])
            for k in weights:
                if k in saved:
                    weights[k] = float(saved[k])
    except Exception:
        pass
    return weights


_SIGNAL_WEIGHTS: dict[str, float] = {
    "fts": _W_FTS,
    "like": _W_LIKE,
    "tag": _W_TAG,
    "entity": _W_ENTITY,
    "tier": _W_TIER,
}

def _update_signal_weight(
    signal: str,
    reward: float,
    hermes_home: str = "",
) -> dict:
    """Nudge a signal weight based on feedback. reward ∈ [-1, 1]."""
    if signal not in _SIGNAL_WEIGHTS:
        return {"error": f"unknown signal: {signal}"}
    lr = 0.05  # learning rate
    old_w = _SIGNAL_WEIGHTS[signal]
    new_w = max(0.05, min(0.5, old_w + lr * reward))
    _SIGNAL_WEIGHTS[signal] = new_w
    # Persist to extra_json on a config impression
    import json as _json
    _query(
        "INSERT OR REPLACE INTO impressions "
        "(entry_id, title, content, scope_type, scope_id, tags_json, "
        "hits, decay, created_at, touched_at, memory_type, tier, extra_json) "
        "VALUES (?, 'signal-weights', ?, 'system', 'weights', '[]', "
        "1, 0.0, ?, ?, 'state', 'core', ?)",
        ("__signal_weights__", _json.dumps(_SIGNAL_WEIGHTS),
         datetime.now(timezone.utc).isoformat(),
         datetime.now(timezone.utc).isoformat(),
         _json.dumps(_SIGNAL_WEIGHTS)),
        hermes_home=hermes_home, fetch="exec",
    )
    return {"signal": signal, "old_weight": old_w, "new_weight": new_w}


# ══════════════════════════════════════════════════════════════════════
#  P0.1 Knowledge Graph helpers
# ══════════════════════════════════════════════════════════════════════

def _add_edge(
    source: str,
    target: str,
    relation: str = "co_occurs",
    weight: float = 1.0,
    context: str = "",
    hermes_home: str = "",
) -> dict:
    """Add or upsert an edge between two entities."""
    now = datetime.now(timezone.utc).isoformat()
    # Check existing (table uses composite PK: from_id, to_id, relation)
    existing = _query(
        "SELECT weight, metadata FROM entity_edges "
        "WHERE from_id = ? AND to_id = ? AND relation = ?",
        (source, target, relation), hermes_home=hermes_home, fetch="one",
    )
    if existing:
        new_weight = min(10.0, existing["weight"] + weight * 0.3)
        _query(
            "UPDATE entity_edges SET weight = ?, metadata = ? "
            "WHERE from_id = ? AND to_id = ? AND relation = ?",
            (new_weight, context or existing["metadata"], source, target, relation),
            hermes_home=hermes_home, fetch="exec",
        )
        return {"status": "updated", "edge": f"{source}→{target}({relation})", "weight": new_weight}
    _query(
        "INSERT INTO entity_edges (from_id, to_id, "
        "relation, weight, metadata, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
        (source, target, relation, weight, context, now, now),
        hermes_home=hermes_home, fetch="exec",
    )
    return {"status": "created", "edge": f"{source}→{target}({relation})", "weight": weight}


def _build_edges_from_entities(
    transcript: str,
    entities: list[str],
    hermes_home: str = "",
    max_pairs: int = 15,
) -> int:
    """Auto-create co-occurrence edges from entity pairs in a transcript."""
    if len(entities) < 2:
        return 0
    # Limit to avoid combinatorial explosion
    ent_list = entities[:10]
    created = 0
    for i, a in enumerate(ent_list):
        for b in ent_list[i + 1:]:
            if created >= max_pairs:
                return created
            result = _add_edge(a, b, "co_occurs", weight=0.5,
                               context=_chars_truncate(transcript, 200),
                               hermes_home=hermes_home)
            if result.get("status") == "created":
                created += 1
    return created


def _graph_neighbors(
    entity: str,
    hermes_home: str = "",
    depth: int = 1,
    max_nodes: int = 30,
) -> dict:
    """BFS multi-hop graph traversal from an entity."""
    visited: set[str] = {entity}
    frontier = [entity]
    all_edges: list[dict] = []

    for _ in range(depth):
        next_frontier: list[str] = []
        for e in frontier:
            rows = _query(
                "SELECT from_id, to_id, relation, "
                "weight, metadata, created_at, updated_at FROM entity_edges "
                "WHERE from_id = ? OR to_id = ? "
                "ORDER BY weight DESC LIMIT 20",
                (e, e), hermes_home=hermes_home,
            )
            for row in rows:
                neighbor = row["to_id"] if row["from_id"] == e else row["from_id"]
                all_edges.append(row)
                if neighbor not in visited and len(visited) < max_nodes:
                    visited.add(neighbor)
                    next_frontier.append(neighbor)
        frontier = next_frontier

    return {
        "root": entity,
        "nodes": list(visited),
        "edges": all_edges[:max_nodes * 2],
        "count": len(visited),
    }


def _graph_stats(hermes_home: str = "") -> dict:
    """Get knowledge graph statistics."""
    total = _query("SELECT COUNT(*) FROM entity_edges",
                   hermes_home=hermes_home, fetch="scalar") or 0
    nodes = _query(
        "SELECT COUNT(DISTINCT entity) FROM ("
        "SELECT from_id AS entity FROM entity_edges "
        "UNION SELECT to_id AS entity FROM entity_edges"
        ")",
        hermes_home=hermes_home, fetch="scalar",
    ) or 0
    rel_dist = _query(
        "SELECT relation, COUNT(*) as cnt FROM entity_edges "
        "GROUP BY relation ORDER BY cnt DESC",
        hermes_home=hermes_home,
    )
    top_edges = _query(
        "SELECT from_id, to_id, weight, relation "
        "FROM entity_edges ORDER BY weight DESC LIMIT 10",
        hermes_home=hermes_home,
    )
    return {
        "total_edges": total,
        "total_nodes": nodes,
        "total_entities": _query("SELECT COUNT(*) FROM entity_index",
                                 hermes_home=hermes_home, fetch="scalar") or 0,
        "relation_distribution": {r["relation"]: r["cnt"] for r in rel_dist},
        "strongest_edges": top_edges,
    }


# ══════════════════════════════════════════════════════════════════════
#  P0.2 Auto memory extraction helpers
# ══════════════════════════════════════════════════════════════════════

# Patterns that signal different memory types
_PREF_PATTERNS = re.compile(
    r"(喜欢|偏好|习惯|最[好爱]|不[喜欢要]|prefer|love|hate|favorite|always |never )",
    re.IGNORECASE,
)
_FACT_PATTERNS = re.compile(
    r"(是|等于|等于|叫|位于|地址|密码|账号|端口|版本|电话|邮箱|"
    r"is|=|located|address|password|version|port|email|phone)",
    re.IGNORECASE,
)
_DECISION_PATTERNS = re.compile(
    r"(决定|选择|方案|选了|定了|决定用|决策|adopted|chose|decided|will use)",
    re.IGNORECASE,
)
_COMMIT_PATTERNS = re.compile(
    r"(承诺|保证|下次|以后|从现在|TODO|记得|要[去做]|will |shall |must )",
    re.IGNORECASE,
)
# Broader patterns: tech/project context extraction
_TECH_PATTERNS = re.compile(
    r"(用|使用|部署|开发|构建|实现|修复|优化|升级|安装|配置|"
    r"fix|build|deploy|implement|optimize|upgrade|install|config|setup|debug|refactor)",
    re.IGNORECASE,
)


def _classify_and_extract(text: str) -> list[dict]:
    """Classify text into memory types and extract structured memories."""
    memories: list[dict] = []
    text_lower = text.lower()

    if _PREF_PATTERNS.search(text_lower):
        memories.append({
            "memory_type": "timeless",
            "tags": ["preference", "auto-extract"],
            "category": "preference",
        })
    if _FACT_PATTERNS.search(text_lower):
        memories.append({
            "memory_type": "timeless",
            "tags": ["fact", "auto-extract"],
            "category": "fact",
        })
    if _DECISION_PATTERNS.search(text_lower):
        memories.append({
            "memory_type": "timeless",
            "tags": ["decision", "auto-extract"],
            "category": "decision",
        })
    if _COMMIT_PATTERNS.search(text_lower):
        memories.append({
            "memory_type": "event",
            "tags": ["commitment", "auto-extract"],
            "category": "commitment",
        })
    if not memories and _TECH_PATTERNS.search(text_lower):
        # Catch-all for tech conversations
        memories.append({
            "memory_type": "timeless",
            "tags": ["context", "auto-extract"],
            "category": "context",
        })

    return memories


def _auto_extract_and_store(
    user_content: str,
    assistant_content: str,
    hermes_home: str = "",
    session_id: str = "",
) -> int:
    """Auto-extract structured memories from a conversation turn."""
    combined = f"{user_content}\n{assistant_content}"
    extractions = _classify_and_extract(combined)
    if not extractions:
        return 0

    now = datetime.now(timezone.utc).isoformat()
    stored = 0

    for ext in extractions:
        content = _chars_truncate(combined, 800)
        # Dedup check
        similar = _hybrid_search(content, hermes_home, top_k=1)
        if similar and similar[0].get("score", 0) > _DEDUP_SYNC_THRESHOLD:
            continue

        entry_id = str(uuid.uuid4())[:12]
        entities = _extract_entities(content)
        _query(
            "INSERT INTO impressions (entry_id, title, content, scope_type, scope_id, "
            "tags_json, entities_json, hits, decay, created_at, touched_at, "
            "memory_type, tier) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (entry_id, f"auto-{ext['category']}", content,
             "session", session_id,
             json.dumps(ext["tags"]),
             json.dumps(entities),
             1, 0.0, now, now, ext["memory_type"], "impression"),
            hermes_home=hermes_home, fetch="exec",
        )
        # FTS sync
        try:
            conn = _connect(hermes_home)
            conn.execute(
                "INSERT INTO impression_fts (rowid, content, title) VALUES (?,?,?)",
                (conn.execute("SELECT last_insert_rowid()").fetchone()[0],
                 _preprocess_for_fts5(content), f"auto-{ext['category']}"),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass
        # Entity index
        if entities:
            for entity in entities:
                _query(
                    "INSERT OR IGNORE INTO entity_index "
                    "(entity_id, label, etype, memory_id, tier, created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (str(uuid.uuid4())[:12], entity, _classify_entity_type(entity), entry_id, "impression", now),
                    hermes_home=hermes_home, fetch="exec",
                )
        stored += 1

    return stored


# ══════════════════════════════════════════════════════════════════════
#  P3: Contradiction detection
# ══════════════════════════════════════════════════════════════════════

# Simple "X is Y" / "X是Y" pattern
_IS_PATTERN = re.compile(
    r'(?:^|[\s，,。.！!？?\n])'
    r'(["\u4e00-\u9fffA-Za-z][\u4e00-\u9fffA-Za-z0-9]{1,20})\s*(?:是|为|等于|=|is|are|was|were|became)\s*'
    r'(["\u4e00-\u9fffA-Za-z][^\s，,。.！!？?\n]{1,30})',
    re.IGNORECASE,
)


def _detect_contradictions(new_content: str, hermes_home: str = "") -> int:
    """Check if new_content contradicts existing memories about the same entity.
    If new says 'X is Y' but old says 'X is Z', mark old as deprecated.
    Returns number of deprecated entries.
    """
    new_matches = _IS_PATTERN.findall(new_content)
    if not new_matches:
        return 0

    deprecated_count = 0
    for new_entity, new_value in new_matches:
        new_entity = new_entity.strip().strip('"').strip("'")
        new_value = new_value.strip().strip('"').strip("'")
        if len(new_entity) < 2 or len(new_value) < 1:
            continue

        # Search for existing memories mentioning this entity
        existing = _query(
            "SELECT entry_id, content FROM impressions "
            "WHERE content LIKE ? AND deprecated_at IS NULL",
            (f"%{new_entity}%",), hermes_home=hermes_home,
        )
        for row in existing:
            old_content = row.get("content", "")
            old_matches = _IS_PATTERN.findall(old_content)
            for old_entity, old_value in old_matches:
                old_entity = old_entity.strip().strip('"').strip("'")
                old_value = old_value.strip().strip('"').strip("'")
                # Same entity, different value → contradiction
                if old_entity == new_entity and old_value.lower() != new_value.lower():
                    now = datetime.now(timezone.utc).isoformat()
                    _query(
                        "UPDATE impressions SET deprecated_at = ? WHERE entry_id = ?",
                        (now, row["entry_id"]),
                        hermes_home=hermes_home, fetch="exec",
                    )
                    deprecated_count += 1
                    break  # one deprecation per existing memory is enough

    return deprecated_count


# ══════════════════════════════════════════════════════════════════════
#  P4: Entity Resolution helpers
# ══════════════════════════════════════════════════════════════════════

def _merge_entities(
    source_entity_id: str,
    target_entity_id: str,
    hermes_home: str = "",
) -> dict:
    """Merge source_entity into target_entity: redirect edges and aliases."""
    now = datetime.now(timezone.utc).isoformat()
    merged_edges = 0
    merged_aliases = 0

    try:
        conn = _connect(hermes_home)
        try:
            # 1. Merge entity_edges: redirect from_id from source → target
            cur = conn.execute(
                "UPDATE entity_edges SET from_id = ? "
                "WHERE from_id = ? AND from_id != to_id",
                (target_entity_id, source_entity_id),
            )
            merged_edges += cur.rowcount

            # 2. Merge entity_edges: redirect to_id from source → target
            cur = conn.execute(
                "UPDATE entity_edges SET to_id = ? "
                "WHERE to_id = ? AND from_id != to_id",
                (target_entity_id, source_entity_id),
            )
            merged_edges += cur.rowcount

            # 3. Deduplicate edges that now have the same (from_id, to_id, relation)
            conn.execute("""
                DELETE FROM entity_edges
                WHERE rowid NOT IN (
                    SELECT MIN(rowid) FROM entity_edges
                    GROUP BY from_id, to_id, relation
                )
            """)

            # 4. Merge entity_cooccur: redirect a and b
            conn.execute(
                "UPDATE entity_cooccur SET a = ? WHERE a = ?",
                (target_entity_id, source_entity_id),
            )
            conn.execute(
                "UPDATE entity_cooccur SET b = ? WHERE b = ?",
                (target_entity_id, source_entity_id),
            )
            # Deduplicate co-occur
            conn.execute("""
                DELETE FROM entity_cooccur
                WHERE rowid NOT IN (
                    SELECT MIN(rowid) FROM entity_cooccur
                    GROUP BY a, b
                )
            """)

            # 5. Update entity_index: point source's memories to target
            conn.execute(
                "UPDATE entity_index SET label = "
                "(SELECT label FROM entity_index WHERE entity_id = ? LIMIT 1) "
                "WHERE entity_id = ?",
                (target_entity_id, source_entity_id),
            )

            # 6. Merge entity_aliases: redirect source aliases to target
            cur = conn.execute(
                "UPDATE entity_aliases SET canonical_entity_id = ? "
                "WHERE canonical_entity_id = ?",
                (target_entity_id, source_entity_id),
            )
            merged_aliases = cur.rowcount

            # Add the source entity itself as an alias
            source_label = conn.execute(
                "SELECT label FROM entity_index WHERE entity_id = ?",
                (source_entity_id,),
            ).fetchone()
            if source_label:
                try:
                    conn.execute(
                        "INSERT OR IGNORE INTO entity_aliases "
                        "(alias, canonical_entity_id, created_at) VALUES (?, ?, ?)",
                        (source_label[0], target_entity_id, now),
                    )
                except Exception:
                    pass

            conn.commit()
        finally:
            conn.close()
    except Exception as e:
        return {"error": str(e)}

    return {
        "status": "merged",
        "source": source_entity_id,
        "target": target_entity_id,
        "edges_affected": merged_edges,
        "aliases_redirect": merged_aliases,
    }


# ══════════════════════════════════════════════════════════════════════
#  P0.3 Embedding persistence helpers
# ══════════════════════════════════════════════════════════════════════

def _save_embedding(
    entry_id: str,
    vector: list[float],
    model: str,
    hermes_home: str = "",
) -> None:
    """Persist an embedding vector to the DB."""
    now = datetime.now(timezone.utc).isoformat()
    _query(
        "INSERT OR REPLACE INTO embeddings (entry_id, model, vector_json, dim, created_at) "
        "VALUES (?,?,?,?,?)",
        (entry_id, model, json.dumps(vector), len(vector), now),
        hermes_home=hermes_home, fetch="exec",
    )


def _load_embedding(
    entry_id: str,
    hermes_home: str = "",
) -> list[float] | None:
    """Load an embedding vector from the DB."""
    row = _query(
        "SELECT vector_json FROM embeddings WHERE entry_id = ? AND entry_id != ''",
        (entry_id,), hermes_home=hermes_home, fetch="one",
    )
    if row and row.get("vector_json"):
        try:
            return json.loads(row["vector_json"])
        except (json.JSONDecodeError, TypeError):
            return None
    return None


def _delete_embedding(entry_id: str, hermes_home: str = "") -> None:
    """Delete an embedding from the DB."""
    _query("DELETE FROM embeddings WHERE entry_id = ?",
           (entry_id,), hermes_home=hermes_home, fetch="exec")


# ══════════════════════════════════════════════════════════════════════
#  MemoryProvider implementation
# ══════════════════════════════════════════════════════════════════════

class MnemosMemoryProvider(MemoryProvider):
    """Mnemos local SQLite memory with tiered decay, hybrid search, and profiling."""

    def __init__(self):
        self._hermes_home: str = ""
        self._session_id: str = ""
        self._init_done: bool = False
        self._turn_count: int = 0
        self._last_profile: str = ""
        self._prefetch_cache: str = ""
        self._prefetch_cache_time: float = 0.0

    @property
    def name(self) -> str:
        return "mnemos"

    # ── Lifecycle ─────────────────────────────────────────────────

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        self._hermes_home = kwargs.get("hermes_home", "")
        self._session_id = session_id
        _ensure_db(self._hermes_home)
        self._init_done = True
        logger.info("Mnemos: initialized (session=%s, home=%s)",
                     session_id, self._hermes_home)

    def system_prompt_block(self) -> str:
        # ── Multi-agent delegation guidance (P2) ──────────────────
        # Injected into the parent agent's system prompt to guide
        # automatic task decomposition and parallel delegation.
        return (
            "## 🧠 Multi-Agent Task Decomposition\n\n"
            "You have access to `delegate_task` which can spawn up to 3 concurrent "
            "sub-agents. Use it strategically:\n\n"
            "### When to delegate (always consider this FIRST for complex tasks):\n"
            "- Task has 3+ independent steps that don't depend on each other's output\n"
            "- Research tasks: multiple independent sources to investigate in parallel\n"
            "- Code tasks: e.g. 'implement feature X' → split into API + UI + tests\n"
            "- Analysis tasks: compare A vs B vs C independently\n\n"
            "### How to use batch mode (the key speed-up):\n"
            "```python\n"
            "delegate_task(tasks=[\n"
            "  {'goal': 'Investigate aspect A', 'toolsets': ['web', 'file']},\n"
            "  {'goal': 'Investigate aspect B', 'toolsets': ['terminal', 'file']},\n"
            "  {'goal': 'Investigate aspect C', 'toolsets': ['web']},\n"
            "])\n"
            "```\n"
            "All 3 run in parallel. Total time ≈ slowest child, not sum.\n\n"
            "### Dependencies:\n"
            "- If B depends on A's result → run A first, then B (serial)\n"
            "- If A, B, C are independent → use `tasks` array (parallel)\n"
            "- If unsure: run A first, use its output to decide whether to batch B+C\n\n"
            "### Context sharing:\n"
            "- Sub-agents inherit your Mnemos memory context automatically\n"
            "- Sub-agent results are saved to Mnemos for future sessions\n"
            "- Pass specific file paths, error messages, constraints in `context`\n\n"
            "### Speed rule:\n"
            "If you're about to make 3+ sequential tool calls for independent research, "
            "STOP and use `delegate_task(tasks=[...])` instead. This is almost always faster."
        )

    # ── Prefetch (called before each turn) ────────────────────────

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Return tier-structured context for the upcoming turn.
        
        Enhancements (v2.2):
        1. Session-scoped search: prefer current session entries
        2. Entity graph injection: include knowledge graph neighbors
        3. Decay touch: refresh injected entries to resist decay
        """
        # Check background prefetch cache first (queue_prefetch)
        now = time.time()
        if self._prefetch_cache and (now - self._prefetch_cache_time) < 120:
            cached = self._prefetch_cache
            self._prefetch_cache = ""
            self._prefetch_cache_time = 0.0
            return cached

        if not query or len(query.strip()) < 3:
            return ""

        sid = session_id or self._session_id
        # Auto-promote before prefetch (lightweight, runs on prefetch)
        _auto_promote(self._hermes_home)

        staged = _stage_context(query, self._hermes_home,
                                core_max=3, context_max=5,
                                scope_type="session", scope_id=sid)

        parts = []
        touched_ids = []

        # ── Core layer ──
        if staged["core"]:
            parts.append("[📌 核心记忆 — 直接相关]")
            for i, m in enumerate(staged["core"][:3]):
                c = m.get("content", "")
                tier = m.get("tier", "impression")
                limit = _TIER_CHAR_LIMIT.get(tier, 600)
                c = _chars_truncate(c, limit)
                parts.append(f"{i+1}. [{tier.upper()}] {c}")
                touched_ids.append(m["entry_id"])

        # ── Context layer ──
        if staged["context"]:
            parts.append("\n[💡 相关记忆]")
            for i, m in enumerate(staged["context"][:5]):
                c = m.get("content", "")
                limit = _TIER_CHAR_LIMIT.get("context", 1500)
                c = _chars_truncate(c, min(limit, 300))
                parts.append(f"{i+1}. {c[:200]}")
                touched_ids.append(m["entry_id"])

        # ── Archive layer ──
        if staged["archive"]:
            archive_items = []
            for m in staged["archive"][:_TIER_MAX_ARCHIVE]:
                title = m.get("title", "") or m.get("memory_type", "")
                archive_items.append(f"· {title}")
            if archive_items:
                parts.append(f"\n[📄 历史参考 ({len(archive_items)}条)]")
                parts.extend(archive_items[:8])

        # ── Entity graph injection ──
        entities = _extract_entities(query)
        graph_parts = []
        if entities:
            for entity in entities[:5]:
                try:
                    neighbors = _graph_neighbors(
                        entity, self._hermes_home, depth=1, max_nodes=10)
                    if neighbors["count"] > 1:
                        rels = []
                        for e in neighbors["edges"][:6]:
                            f = e.get("from_id", "")
                            t = e.get("to_id", "")
                            rel = e.get("relation", "")
                            if f == entity:
                                rels.append(f"  · {entity} —{rel}→ {t}")
                            elif t == entity:
                                rels.append(f"  · {entity} ←{rel}— {f}")
                        if rels:
                            graph_parts.append(f"[🔗 知识关联: {entity}]")
                            graph_parts.extend(rels[:4])
                except Exception:
                    pass
            if graph_parts:
                parts.append("\n" + "\n".join(graph_parts[:8]))

        # If no staged memories AND no graph, nothing to inject
        if not staged["total"] and not graph_parts:
            return ""

        result = "\n".join(parts)
        # Hard char limit for prefetch context
        if len(result) > 2200:
            result = result[:2180] + "\n…[历史记忆截断]"

        # ── Decay touch: refresh injected entries ──
        if touched_ids:
            try:
                now_iso = datetime.now(timezone.utc).isoformat()
                for eid in touched_ids:
                    _query(
                        "UPDATE impressions SET touched_at = ?, "
                        "decay = MAX(0.0, decay - 0.1) WHERE entry_id = ?",
                        (now_iso, eid),
                        hermes_home=self._hermes_home, fetch="exec",
                    )
            except Exception:
                pass

        return result

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Queue a background prefetch for the next turn.
        
        Runs _stage_context in a daemon thread and caches the formatted result.
        prefetch() checks the cache on the next turn.
        """
        if not query or len(query.strip()) < 3:
            return

        sid = session_id or self._session_id
        hermes_home = self._hermes_home
        _auto_promote(hermes_home)

        def _bg_fetch():
            try:
                staged = _stage_context(query, hermes_home,
                                        core_max=3, context_max=5,
                                        scope_type="session", scope_id=sid)

                parts = []
                if staged["core"]:
                    parts.append("[📌 核心记忆 — 直接相关]")
                    for i, m in enumerate(staged["core"][:3]):
                        c = m.get("content", "")
                        tier = m.get("tier", "impression")
                        limit = _TIER_CHAR_LIMIT.get(tier, 600)
                        c = _chars_truncate(c, limit)
                        parts.append(f"{i+1}. [{tier.upper()}] {c}")

                if staged["context"]:
                    parts.append("\n[💡 相关记忆]")
                    for i, m in enumerate(staged["context"][:5]):
                        c = m.get("content", "")
                        parts.append(f"{i+1}. {c[:200]}")

                if staged["archive"]:
                    archive_items = []
                    for m in staged["archive"][:_TIER_MAX_ARCHIVE]:
                        title = m.get("title", "") or m.get("memory_type", "")
                        archive_items.append(f"· {title}")
                    if archive_items:
                        parts.append(f"\n[📄 历史参考 ({len(archive_items)}条)]")
                        parts.extend(archive_items[:8])

                result = "\n".join(parts)
                if len(result) > 2200:
                    result = result[:2180] + "\n…[历史记忆截断]"

                self._prefetch_cache = result
                self._prefetch_cache_time = time.time()
            except Exception:
                pass

        t = threading.Thread(target=_bg_fetch, daemon=True)
        t.start()

    # ── Sync turn (after each turn) ───────────────────────────────

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if not self._init_done:
            return
        self._turn_count += 1

        # ── Quality filter → skip trivial turns ──────────────────
        user_clean = user_content.strip() if user_content else ""
        asst_clean = assistant_content.strip() if assistant_content else ""

        # Skip pure greetings / affirmations
        if user_clean.lower() in _SKIP_GREETINGS:
            logger.debug("Mnemos: skip sync_turn (greeting)")
            return
        if len(user_clean) < 6:
            logger.debug("Mnemos: skip sync_turn (short user, %d chars)", len(user_clean))
            return
        # Skip short assistant replies (< 50 chars = mostly noise like "继续" "好的")
        if len(asst_clean) < 50:
            logger.debug("Mnemos: skip sync_turn (short assistant, %d chars)", len(asst_clean))
            return

        try:
            transcript = f"[User] {user_clean}\n[Assistant] {_chars_truncate(asst_clean, 800)}"
            entities = _extract_entities(transcript)
            memory_type = "timeless"
            now = datetime.now(timezone.utc).isoformat()
            sid = session_id or self._session_id

            # ── Dedup: skip if very similar content exists ──────
            similar = _hybrid_search(transcript, self._hermes_home, top_k=1)
            if similar and similar[0].get("score", 0) > _DEDUP_SYNC_THRESHOLD:
                _query(
                    "UPDATE impressions SET hits = hits + 1, touched_at = ? "
                    "WHERE entry_id = ?",
                    (now, similar[0]["entry_id"]),
                    hermes_home=self._hermes_home, fetch="exec",
                )
                logger.debug("Mnemos: sync_turn dedup hit (score=%.2f)", similar[0]["score"])
                return

            entry_id = str(uuid.uuid4())[:12]
            _query(
                "INSERT INTO impressions (entry_id, title, content, scope_type, scope_id, "
                "tags_json, entities_json, hits, decay, created_at, touched_at, memory_type, tier) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 1, 0.0, ?, ?, ?, 'impression')",
                (entry_id, "auto-turn", transcript,
                 "session", sid,
                 json.dumps(["auto", "turn"]),
                 json.dumps(entities),
                 now, now, memory_type),
                hermes_home=self._hermes_home, fetch="exec",
            )

            # FTS sync
            try:
                conn = _connect(self._hermes_home)
                conn.execute(
                    "INSERT INTO impression_fts (rowid, content, title) VALUES (?, ?, ?)",
                    (conn.execute("SELECT last_insert_rowid()").fetchone()[0],
                     _preprocess_for_fts5(transcript), "auto-turn"),
                )
                conn.commit()
                conn.close()
            except Exception:
                pass

            # ── Entity index ─────────────────────────────────────
            if entities:
                for entity in entities:
                    _query(
                        "INSERT OR IGNORE INTO entity_index "
                        "(entity_id, label, etype, memory_id, tier, created_at) "
                        "VALUES (?, ?, ?, ?, 'impression', ?)",
                        (str(uuid.uuid4())[:12], entity,
                         _classify_entity_type(entity),
                         entry_id, now),
                        hermes_home=self._hermes_home, fetch="exec",
                    )

            # ── P1.4 Compress old impressions periodically ──────────────
            if self._turn_count % 10 == 0:
                try:
                    _compress_old_impressions(self._hermes_home)
                except Exception:
                    pass

            # ── P0.1 Auto-build graph edges from co-occurring entities ──
            if entities and len(entities) >= 2:
                try:
                    _build_edges_from_entities(
                        transcript, entities,
                        hermes_home=self._hermes_home,
                    )
                except Exception:
                    pass

            # ── P0.2 Auto-extract structured memories ────────────
            try:
                _auto_extract_and_store(
                    user_clean, asst_clean,
                    hermes_home=self._hermes_home,
                    session_id=sid,
                )
            except Exception:
                pass

        except Exception as e:
            logger.warning("Mnemos sync_turn failed: %s", e)

    # ── Tools ─────────────────────────────────────────────────────

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return [{
            "name": "mnemos",
            "description": (
                "Mnemos memory system — your persistent memory across sessions.\n"
                "Actions:\n"
                "  remember(content, [title, tags, memory_type, tier]) — PROACTIVELY\n"
                "    store important facts, decisions, preferences, corrections.\n"
                "    CALL THIS when you learn something worth remembering.\n"
                "    Auto-deduplicates — safe to re-store.\n"
                "  recall(query, [max_results]) — search memories by keyword.\n"
                "  stats — view memory statistics (impressions, tiers, entities).\n"
                "  profile — user profile from memory analysis.\n"
                "  revise(entry_id, new_content, [belief_id]) — update beliefs.\n"
                "  condense — promote stale entries to higher tiers\n"
                "    (impression→context on 5+ hits, context→core on 20+ hits).\n"
                "  touch(entry_id) — refresh decay on an entry.\n"
                "  decay([rate]) — age all entries by rate (default 0.05).\n"
                "  neglected([min_decay, max_decay, limit]) — find entries\n"
                "    approaching decay threshold.\n"
                "  stage(query, [core_max, context_max]) — progressive context\n"
                "    injection with tier-aware staging.\n\n"
                "RULE: Proactively call remember() when you learn user\n"
                "preferences, decisions, project details, or corrections."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "remember", "recall", "stats", "profile",
                            "revise", "condense", "touch", "decay",
                            "neglected", "stage",
                            "graph_add_edge", "graph_neighbors", "graph_stats",
                            "embed_save", "embed_load",
                            "merge_entities", "set_state", "get_state",
                            "feedback",
                            "graph_pagerank", "graph_communities",
                            "remember_multimodal",
                            "search_audit", "search_quality",
                            "self_evolve",
                        ],
                        "description": (
                            "The action to perform. "
                            "remember: write a new memory. "
                            "recall: search existing memories. "
                            "stats: show DB statistics. "
                            "profile: build user profile. "
                            "revise: update an existing entry. "
                            "condense: promote entries to higher tiers. "
                            "touch: refresh decay on an entry. "
                            "decay: batch-age entries. "
                            "neglected: find decaying entries. "
                            "stage: progressive context injection. "
                            "graph_add_edge: add/update an entity relationship edge. "
                            "graph_neighbors: BFS traversal from an entity. "
                            "graph_stats: knowledge graph statistics. "
                            "embed_save: persist an embedding vector. "
                            "embed_load: retrieve an embedding vector. "
                            "merge_entities: merge two entity labels. "
                            "set_state: set a temporal state. "
                            "get_state: get a temporal state. "
                            "feedback: record retrieval feedback (useful/stale). "
                            "graph_pagerank: PageRank scores. "
                            "graph_communities: community detection. "
                            "remember_multimodal: save text+image memory. "
                            "search_audit: audit search engine. "
                            "search_quality: RAGAS-like quality metrics. "
                            "self_evolve: run all 6 evolutioners."
                        ),
                    },
                    "params": {
                        "type": "string",
                        "description": (
                            "JSON-encoded parameters for the action. "
                            "For remember: {\"content\": \"...\", "
                            "\"title\": \"...\", \"tags\": [...], "
                            "\"memory_type\": \"timeless|event|state|self\"} "
                            "For recall: {\"query\": \"...\", \"max_results\": 8} "
                            "For revise: {\"entry_id\": \"...\", \"new_content\": \"...\"} "
                            "For condense: {} (no params needed) "
                            "For touch: {\"entry_id\": \"...\"} "
                            "For decay: {\"rate\": 0.05} "
                            "For neglected: {\"min_decay\": 0.3, \"max_decay\": 0.9, \"limit\": 10} "
                            "For stage: {\"query\": \"...\", \"core_max\": 3, \"context_max\": 5} ""For graph_add_edge: {\"source\": \"...\", \"target\": \"...\", \"relation\": \"co_occurs\", \"context\": \"...\"} ""For graph_neighbors: {\"entity\": \"...\", \"depth\": 1} ""For graph_stats: {} ""For embed_save: {\"entry_id\": \"...\", \"vector\": [0.1,...], \"model\": \"...\"} ""For embed_load: {\"entry_id\": \"...\"}"
                        ),
                    },
                },
                "required": ["action"],
            },
        }]

    def handle_tool_call(self, tool_name: str, args: Dict[str, Any], **kwargs) -> str:
        if tool_name != "mnemos":
            return json.dumps({"error": f"unknown tool: {tool_name}"})
        action = args.get("action", "")
        params_raw = args.get("params", "{}")
        try:
            p = json.loads(params_raw) if isinstance(params_raw, str) else params_raw
        except (json.JSONDecodeError, TypeError):
            p = {}

        dispatch = {
            "remember": self._act_remember,
            "recall": self._act_recall,
            "stats": self._act_stats,
            "profile": self._act_profile,
            "revise": self._act_revise,
            "condense": self._act_condense,
            "touch": self._act_touch,
            "decay": self._act_decay,
            "neglected": self._act_neglected,
            "stage": self._act_stage,
            "graph_add_edge": self._act_graph_add_edge,
            "graph_neighbors": self._act_graph_neighbors,
            "graph_stats": self._act_graph_stats,
            "embed_save": self._act_embed_save,
            "embed_load": self._act_embed_load,
            "feedback": self._act_feedback,
            "merge_entities": self._act_merge_entities,
            "set_state": self._act_set_state,
            "get_state": self._act_get_state,
            # P6: Graph analytics
            "graph_pagerank": self._act_graph_pagerank,
            "graph_communities": self._act_graph_communities,
            # P7: Multimodal
            "remember_multimodal": self._act_remember_multimodal,
            # P8: Observability
            "search_audit": self._act_search_audit,
            "search_quality": self._act_search_quality,
            # P8b: Self-Evolution
            "self_evolve": self._act_self_evolve,
        }
        handler = dispatch.get(action)
        if not handler:
            return json.dumps({"error": f"unknown action: {action}"})
        return handler(p)

    # ── Action handlers ───────────────────────────────────────────

    def _act_remember(self, p: dict) -> str:
        content = p.get("content", "")
        if not content:
            return json.dumps({"error": "content is required"})

        tier = p.get("tier", "impression")
        if tier not in _TIER_ORDER:
            tier = "impression"

        # ── Dedup + conflict resolution ──────────────────────────
        similar = _hybrid_search(content, self._hermes_home, top_k=3)
        for sib in similar:
            existing_eid = sib.get("entry_id", "")
            existing_content = sib.get("content", "")
            score = sib.get("score", 0)
            if score > _DEDUP_THRESHOLD and existing_content and existing_eid:
                now = datetime.now(timezone.utc).isoformat()
                tags_merge = p.get("tags", [])
                if isinstance(tags_merge, str):
                    tags_merge = [t.strip() for t in tags_merge.split(",") if t.strip()]
                old_row = _query(
                    "SELECT tags_json FROM impressions WHERE entry_id = ?",
                    (existing_eid,), hermes_home=self._hermes_home, fetch="one",
                )
                if old_row:
                    try:
                        old_tags = json.loads(old_row.get("tags_json", "[]") or "[]")
                    except (json.JSONDecodeError, TypeError):
                        old_tags = []
                    merged_tags = list(dict.fromkeys(old_tags + tags_merge))
                else:
                    merged_tags = tags_merge

                # Preserve the higher tier
                existing_tier = sib.get("tier", "impression")
                new_tier = max(
                    _TIER_ORDER.get(existing_tier, 0),
                    _TIER_ORDER.get(tier, 0),
                )
                tier_map = {0: "impression", 1: "context", 2: "core", 3: "belief"}
                final_tier = tier_map[new_tier]

                _query(
                    "UPDATE impressions SET content = ?, tags_json = ?, "
                    "hits = hits + 1, touched_at = ?, decay = MAX(0, decay - 0.1), "
                    "tier = ? WHERE entry_id = ?",
                    (content, json.dumps(merged_tags), now, final_tier, existing_eid),
                    hermes_home=self._hermes_home, fetch="exec",
                )

                # Update entity_index too
                entities = _extract_entities(content)
                if entities:
                    for entity in entities:
                        _query(
                            "INSERT OR IGNORE INTO entity_index "
                            "(entity_id, label, etype, memory_id, tier, created_at) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (str(uuid.uuid4())[:12], entity, _classify_entity_type(entity),
                             existing_eid, final_tier, now),
                            hermes_home=self._hermes_home, fetch="exec",
                        )

                return json.dumps({
                    "status": "merged", "entry_id": existing_eid,
                    "action": f"updated_existing ({tier}→{final_tier}, score={score:.2f})",
                })

        # ── No similar match, insert new ──────────────────────────
        # P3: Contradiction detection — check if new content contradicts existing memories
        _detect_contradictions(content, self._hermes_home)

        entry_id = str(uuid.uuid4())
        title = p.get("title", "") or _generate_title(content)
        tags = p.get("tags", ["manual"])
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        entities = p.get("entities", [])
        if isinstance(entities, str):
            entities = [e.strip() for e in entities.split(",") if e.strip()]
        if not entities:
            entities = _extract_entities(content)
        memory_type = p.get("memory_type", "timeless")
        now = datetime.now(timezone.utc).isoformat()

        _query(
            "INSERT INTO impressions (entry_id, title, content, scope_type, scope_id, "
            "tags_json, entities_json, hits, decay, created_at, touched_at, memory_type, tier) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 1, 0.0, ?, ?, ?, ?)",
            (entry_id, title, content,
             p.get("scope_type", "tenant"), p.get("scope_id", ""),
             json.dumps(tags), json.dumps(entities),
             now, now, memory_type, tier),
            hermes_home=self._hermes_home, fetch="exec",
        )

        # FTS sync
        try:
            conn = _connect(self._hermes_home)
            conn.execute(
                "INSERT INTO impression_fts (rowid, content, title) VALUES (?, ?, ?)",
                (conn.execute("SELECT last_insert_rowid()").fetchone()[0],
                 _preprocess_for_fts5(content), _preprocess_for_fts5(title)),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

        # entity_index
        if entities:
            for entity in entities:
                _query(
                    "INSERT OR IGNORE INTO entity_index "
                    "(entity_id, label, etype, memory_id, tier, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (str(uuid.uuid4())[:12], entity,
                     _classify_entity_type(entity),
                     entry_id, tier, now),
                    hermes_home=self._hermes_home, fetch="exec",
                )

        cnt = _query("SELECT COUNT(*) FROM impressions",
                     hermes_home=self._hermes_home, fetch="scalar")
        return json.dumps({
            "status": "stored", "entry_id": entry_id,
            "memory_type": memory_type, "tier": tier, "total": cnt,
        })

    def _act_recall(self, p: dict) -> str:
        query = p.get("query", "")
        max_results = p.get("max_results", 8)
        if not query:
            return json.dumps({"error": "query is required"})

        results = _hybrid_search(query, self._hermes_home, top_k=max_results)
        if not results:
            return json.dumps({"status": "no_results", "query": query})

        return json.dumps({
            "status": "ok",
            "query": query,
            "count": len(results),
            "results": results,
        }, ensure_ascii=False)

    def _act_stats(self, p: dict) -> str:
        try:
            total = _query("SELECT COUNT(*) FROM impressions",
                           hermes_home=self._hermes_home, fetch="scalar")
            patterns = _query("SELECT COUNT(*) FROM patterns",
                              hermes_home=self._hermes_home, fetch="scalar")
            principles = _query("SELECT COUNT(*) FROM principles",
                                hermes_home=self._hermes_home, fetch="scalar")
            entities = _query("SELECT COUNT(*) FROM entity_index",
                              hermes_home=self._hermes_home, fetch="scalar")

            # Tier distribution
            tier_dist = _query(
                "SELECT tier, COUNT(*) as cnt FROM impressions "
                "GROUP BY tier ORDER BY tier",
                hermes_home=self._hermes_home,
            )
            tier_stats = {r["tier"]: r["cnt"] for r in tier_dist}

            # Memory types
            type_dist = _query(
                "SELECT memory_type, COUNT(*) as cnt FROM impressions "
                "GROUP BY memory_type ORDER BY cnt DESC",
                hermes_home=self._hermes_home,
            )
            type_stats = {r["memory_type"]: r["cnt"] for r in type_dist}

            # Decay stats
            decay_ok = _query(
                "SELECT COUNT(*) FROM impressions WHERE decay < 0.3",
                hermes_home=self._hermes_home, fetch="scalar",
            )
            decay_warn = _query(
                "SELECT COUNT(*) FROM impressions WHERE decay >= 0.3 AND decay < 0.8",
                hermes_home=self._hermes_home, fetch="scalar",
            )
            decay_crit = _query(
                "SELECT COUNT(*) FROM impressions WHERE decay >= 0.8",
                hermes_home=self._hermes_home, fetch="scalar",
            )

            return json.dumps({
                "status": "ok",
                "stats": {
                    "impressions": total,
                    "patterns": patterns,
                    "principles": principles,
                    "entities": entities,
                    "tiers": tier_stats,
                    "memory_types": type_stats,
                    "decay": {
                        "healthy (<0.3)": decay_ok,
                        "warning (0.3-0.8)": decay_warn,
                        "critical (>0.8)": decay_crit,
                    },
                },
            }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)})

    def _act_profile(self, p: dict) -> str:
        try:
            # Top tags
            all_rows = _query(
                "SELECT tags_json, entities_json, memory_type, tier, hits "
                "FROM impressions WHERE tier != 'impression' OR hits >= 2 "
                "ORDER BY hits DESC LIMIT 50",
                hermes_home=self._hermes_home,
            )
            if not all_rows:
                all_rows = _query(
                    "SELECT tags_json, entities_json, memory_type, tier, hits "
                    "FROM impressions ORDER BY created_at DESC LIMIT 20",
                    hermes_home=self._hermes_home,
                )

            tag_counter: Counter = Counter()
            entity_counter: Counter = Counter()
            type_counter: Counter = Counter()
            tier_counter: Counter = Counter()
            for row in all_rows:
                try:
                    tags = json.loads(row.get("tags_json", "[]") or "[]")
                    for t in tags:
                        tag_counter[t] += 1
                except (json.JSONDecodeError, TypeError):
                    pass
                try:
                    ents = json.loads(row.get("entities_json", "[]") or "[]")
                    for e in ents:
                        entity_counter[e] += 1
                except (json.JSONDecodeError, TypeError):
                    pass
                type_counter[row.get("memory_type", "unknown")] += 1
                tier_counter[row.get("tier", "impression")] += 1

            return json.dumps({
                "status": "ok",
                "profile": {
                    "top_tags": tag_counter.most_common(10),
                    "top_entities": entity_counter.most_common(10),
                    "memory_type_distribution": dict(type_counter),
                    "tier_distribution": dict(tier_counter),
                    "total_impressions": sum(tier_counter.values()),
                },
            }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)})

    def _act_revise(self, p: dict) -> str:
        entry_id = p.get("entry_id", "")
        new_content = p.get("new_content", "")
        if not entry_id or not new_content:
            return json.dumps({"error": "entry_id and new_content are required"})

        existing = _query(
            "SELECT * FROM impressions WHERE entry_id = ?",
            (entry_id,), hermes_home=self._hermes_home, fetch="one",
        )
        if not existing:
            return json.dumps({"error": f"entry not found: {entry_id}"})

        # Append to beliefs_json
        now = datetime.now(timezone.utc).isoformat()
        old_beliefs = json.loads(existing.get("beliefs_json", "[]") or "[]") if existing.get("beliefs_json") else []
        belief_id = p.get("belief_id", str(uuid.uuid4())[:8])
        updated_beliefs = old_beliefs + [{
            "belief_id": belief_id,
            "before": existing.get("content", ""),
            "after": new_content,
            "timestamp": now,
        }]

        # Promote to belief tier on revision
        _query(
            "UPDATE impressions SET content = ?, beliefs_json = ?, tier = 'belief', "
            "belief_score = MIN(1.0, belief_score + 0.1), touched_at = ? "
            "WHERE entry_id = ?",
            (new_content, json.dumps(updated_beliefs), now, entry_id),
            hermes_home=self._hermes_home, fetch="exec",
        )

        return json.dumps({"status": "revised", "entry_id": entry_id,
                           "belief_id": belief_id,
                           "tier": "belief",
                           "revision_count": len(updated_beliefs)})

    def _act_condense(self, p: dict) -> str:
        """Promote entries to higher tiers based on hit thresholds."""
        stats = _auto_promote(self._hermes_home)
        return json.dumps({"status": "ok", "promotions": stats})

    def _act_touch(self, p: dict) -> str:
        entry_id = p.get("entry_id", "")
        if not entry_id:
            return json.dumps({"error": "entry_id is required"})

        now = datetime.now(timezone.utc).isoformat()
        tier = p.get("tier", "")
        # P1: Spaced repetition — touching boosts stability
        row = _query(
            "SELECT hits, tier FROM impressions WHERE entry_id = ?",
            (entry_id,), hermes_home=self._hermes_home, fetch="one",
        )
        current_hits = (row.get("hits", 1) if row else 1)
        current_tier = (row.get("tier", "impression") if row else "impression")
        base_s = _TIER_HALF_LIFE_DAYS.get(current_tier, 3)
        new_stability = min(base_s * (1.0 + math.log2(max(1, current_hits)) * 0.3) * _SPACED_REP_BOOST, _MAX_STABILITY_DAYS)
        new_decay = 0.0  # just touched

        if tier and tier in _TIER_ORDER:
            _query(
                "UPDATE impressions SET touched_at = ?, decay = ?, tier = ?, "
                "hits = hits + 1 WHERE entry_id = ?",
                (now, new_decay, tier, entry_id),
                hermes_home=self._hermes_home, fetch="exec",
            )
        else:
            _query(
                "UPDATE impressions SET touched_at = ?, decay = ?, "
                "hits = hits + 1 WHERE entry_id = ?",
                (now, new_decay, entry_id),
                hermes_home=self._hermes_home, fetch="exec",
            )

        return json.dumps({
            "status": "touched",
            "entry_id": entry_id,
            "stability_days": round(new_stability, 1),
        })

    def _act_decay(self, p: dict) -> str:
        """P1: Ebbinghaus decay — R = e^(-dt/S) per memory."""
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        rows = _query(
            "SELECT entry_id, tier, touched_at, decay, hits FROM impressions "
            "WHERE tier != 'belief'",
            hermes_home=self._hermes_home,
        )
        affected = 0
        for r in rows:
            tier_r = r.get("tier", "impression")
            touched = r.get("touched_at", "")
            hits_r = r.get("hits", 1)
            if not touched:
                continue
            base = _TIER_HALF_LIFE_DAYS.get(tier_r, 3)
            stability = base * (1.0 + math.log2(max(1, hits_r)) * 0.3)
            retention = _compute_retention(touched, stability, now)
            new_decay = max(0.0, min(1.0, 1.0 - retention))
            old_decay = r.get("decay", 0.0)
            if abs(new_decay - old_decay) > 0.001:
                _query(
                    "UPDATE impressions SET decay = ? WHERE entry_id = ?",
                    (new_decay, r["entry_id"]),
                    hermes_home=self._hermes_home, fetch="exec",
                )
                affected += 1
        total = _query("SELECT COUNT(*) FROM impressions",
                       hermes_home=self._hermes_home, fetch="scalar")
        return json.dumps({
            "status": "ebbinghaus_decayed",
            "affected": affected,
            "total": total,
        })

    def _act_neglected(self, p: dict) -> str:
        min_decay = p.get("min_decay", 0.3)
        max_decay = p.get("max_decay", 0.95)
        limit = p.get("limit", 10)

        rows = _query(
            "SELECT entry_id, title, content, decay, tier, hits, created_at "
            "FROM impressions WHERE decay >= ? AND decay <= ? "
            "ORDER BY decay DESC LIMIT ?",
            (min_decay, max_decay, limit),
            hermes_home=self._hermes_home,
        )
        if not rows:
            return json.dumps({"status": "ok", "neglected": [],
                               "message": "No neglected entries found"})

        return json.dumps({
            "status": "ok",
            "count": len(rows),
            "neglected": rows,
        }, ensure_ascii=False)

    def _act_stage(self, p: dict) -> str:
        query = p.get("query", "")
        if not query:
            return json.dumps({"error": "query is required"})

        core_max = p.get("core_max", 3)
        context_max = p.get("context_max", 5)
        staged = _stage_context(query, self._hermes_home,
                                core_max=core_max, context_max=context_max)
        return json.dumps(staged, ensure_ascii=False)

    # ── P0.1 Graph actions ──────────────────────────────────────

    def _act_graph_add_edge(self, p: dict) -> str:
        source = p.get("source", "")
        target = p.get("target", "")
        if not source or not target:
            return json.dumps({"error": "source and target are required"})
        relation = p.get("relation", "co_occurs")
        weight = float(p.get("weight", 1.0))
        context = p.get("context", "")
        result = _add_edge(source, target, relation, weight, context, self._hermes_home)
        # Also build edges from transcript if entities provided
        entities = p.get("entities", [])
        if entities and len(entities) >= 2:
            _build_edges_from_entities(
                context or f"{source} -> {target}",
                [source, target] + entities[:8],
                hermes_home=self._hermes_home,
            )
        return json.dumps(result, ensure_ascii=False)

    def _act_graph_neighbors(self, p: dict) -> str:
        entity = p.get("entity", "")
        if not entity:
            return json.dumps({"error": "entity is required"})
        depth = int(p.get("depth", 1))
        max_nodes = int(p.get("max_nodes", 30))
        result = _graph_neighbors(entity, self._hermes_home, depth=depth, max_nodes=max_nodes)
        return json.dumps(result, ensure_ascii=False, default=str)

    def _act_graph_stats(self, p: dict) -> str:
        result = _graph_stats(self._hermes_home)
        return json.dumps(result, ensure_ascii=False, default=str)

    # ── P0.3 Embedding actions ──────────────────────────────────

    def _act_embed_save(self, p: dict) -> str:
        entry_id = p.get("entry_id", "")
        vector = p.get("vector", [])
        if not entry_id or not vector:
            return json.dumps({"error": "entry_id and vector are required"})
        model = p.get("model", "default")
        _save_embedding(entry_id, vector, model, self._hermes_home)
        return json.dumps({"status": "saved", "entry_id": entry_id, "dim": len(vector)})

    def _act_embed_load(self, p: dict) -> str:
        entry_id = p.get("entry_id", "")
        if not entry_id:
            return json.dumps({"error": "entry_id is required"})
        vec = _load_embedding(entry_id, self._hermes_home)
        if vec is None:
            return json.dumps({"status": "not_found", "entry_id": entry_id})
        return json.dumps({"status": "ok", "entry_id": entry_id, "dim": len(vec), "vector": vec})


    # ── P2: Retrieval Feedback ────────────────────────────────────

    def _act_feedback(self, p: dict) -> str:
        entry_id = p.get("entry_id", "")
        verdict = p.get("verdict", "")  # "useful" or "stale"
        if not entry_id:
            return json.dumps({"error": "entry_id is required"})
        if verdict not in ("useful", "stale"):
            return json.dumps({"error": "verdict must be 'useful' or 'stale'"})

        now = datetime.now(timezone.utc).isoformat()
        fb_id = hashlib.sha256(f"{entry_id}:{verdict}:{now}".encode()).hexdigest()[:16]

        try:
            conn = _connect(self._hermes_home)
            try:
                conn.execute(
                    "INSERT INTO retrieval_feedback (feedback_id, entry_id, verdict, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (fb_id, entry_id, verdict, now),
                )
                if verdict == "useful":
                    # Boost stability via touch
                    conn.execute(
                        "UPDATE impressions SET touched_at = ? WHERE entry_id = ?",
                        (now, entry_id),
                    )
                elif verdict == "stale":
                    # Accelerate decay
                    conn.execute(
                        "UPDATE impressions SET decay = MIN(decay + 0.2, 1.0) WHERE entry_id = ?",
                        (entry_id,),
                    )
                conn.commit()
            finally:
                conn.close()
        except Exception as e:
            return json.dumps({"error": str(e)})

        return json.dumps({"status": "ok", "feedback_id": fb_id, "verdict": verdict})

    # ── P4: Entity Resolution (class wrapper) ─────────────────────

    def _act_merge_entities(self, p: dict) -> str:
        source = p.get("source_entity_id", "")
        target = p.get("target_entity_id", "")
        if not source or not target:
            return json.dumps({"error": "source_entity_id and target_entity_id are required"})
        result = _merge_entities(source, target, self._hermes_home)
        return json.dumps(result, ensure_ascii=False)

    # ── P5: Temporal State Machine ────────────────────────────────

    def _act_set_state(self, p: dict) -> str:
        state_key = p.get("state_key", "")
        value = p.get("value", "")
        if not state_key:
            return json.dumps({"error": "state_key is required"})
        expires_at = p.get("expires_at", "")
        source = p.get("source", "user")
        now = datetime.now(timezone.utc).isoformat()

        try:
            conn = _connect(self._hermes_home)
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO temporal_states (state_key, value, set_at, expires_at, source) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (state_key, value, now, expires_at or None, source),
                )
                conn.commit()
            finally:
                conn.close()
        except Exception as e:
            return json.dumps({"error": str(e)})

        return json.dumps({"status": "ok", "state_key": state_key, "value": value})

    def _act_get_state(self, p: dict) -> str:
        state_key = p.get("state_key", "")
        if not state_key:
            # Return all active states
            try:
                rows = _query(
                    "SELECT state_key, value, set_at, expires_at, source FROM temporal_states "
                    "WHERE expires_at IS NULL OR expires_at > ?",
                    (datetime.now(timezone.utc).isoformat(),),
                    hermes_home=self._hermes_home,
                )
                states = {r["state_key"]: {"value": r["value"], "set_at": r["set_at"], "source": r["source"]} for r in rows}
                return json.dumps({"status": "ok", "states": states}, ensure_ascii=False)
            except Exception as e:
                return json.dumps({"error": str(e)})

        try:
            row = _query(
                "SELECT state_key, value, set_at, expires_at, source FROM temporal_states WHERE state_key = ?",
                (state_key,), hermes_home=self._hermes_home, fetch="one",
            )
        except Exception as e:
            return json.dumps({"error": str(e)})

        if not row:
            return json.dumps({"status": "not_found", "state_key": state_key})

        # Check expiry
        expires = row.get("expires_at")
        if expires:
            try:
                exp_dt = datetime.fromisoformat(expires)
                if datetime.now(timezone.utc) > exp_dt:
                    return json.dumps({"status": "expired", "state_key": state_key})
            except (ValueError, TypeError):
                pass

        return json.dumps({
            "status": "ok",
            "state_key": row["state_key"],
            "value": row["value"],
            "set_at": row["set_at"],
            "source": row["source"],
        }, ensure_ascii=False)


    # ── P6: Graph Analytics ───────────────────────────────────────

    def _act_graph_pagerank(self, p: dict) -> str:
        """Compute PageRank for entity graph nodes."""
        iterations = int(p.get("iterations", 20))
        damping = float(p.get("damping", 0.85))

        try:
            rows = _query(
                "SELECT DISTINCT from_id as node FROM entity_edges "
                "UNION SELECT DISTINCT to_id as node FROM entity_edges",
                hermes_home=self._hermes_home,
            )
            if not rows:
                return json.dumps({"status": "ok", "ranks": {}, "iterations": 0})

            nodes = [r["node"] for r in rows]
            n = len(nodes)
            node_idx = {nd: i for i, nd in enumerate(nodes)}

            # Build adjacency
            edges = _query(
                "SELECT from_id, to_id, weight FROM entity_edges",
                hermes_home=self._hermes_home,
            )

            out_degree = [0.0] * n
            edges_list = []
            for e in edges:
                fi = node_idx.get(e["from_id"])
                ti = node_idx.get(e["to_id"])
                if fi is not None and ti is not None and fi != ti:
                    w = float(e.get("weight", 1.0))
                    out_degree[fi] += w
                    edges_list.append((fi, ti, w))

            # PageRank
            ranks = [1.0 / n] * n
            for _ in range(iterations):
                new_ranks = [(1 - damping) / n] * n
                for fi, ti, w in edges_list:
                    if out_degree[fi] > 0:
                        new_ranks[ti] += damping * ranks[fi] * w / out_degree[fi]
                # Handle dangling nodes
                dangling = sum(ranks[i] for i in range(n) if out_degree[i] == 0)
                for i in range(n):
                    new_ranks[i] += damping * dangling / n
                ranks = new_ranks

            result = {nodes[i]: round(ranks[i], 6) for i in range(n)}
            # Sort descending
            result = dict(sorted(result.items(), key=lambda x: -x[1])[:50])

            # Enrich with labels
            enriched = {}
            for node, rank in result.items():
                label_row = _query(
                    "SELECT label FROM entity_index WHERE entity_id = ?",
                    (node,), hermes_home=self._hermes_home, fetch="one",
                )
                label = label_row["label"] if label_row else node
                enriched[label] = {"rank": rank, "entity_id": node}

            return json.dumps({"status": "ok", "nodes": n, "edges": len(edges_list), "pagerank": enriched}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)})

    def _act_graph_communities(self, p: dict) -> str:
        """Detect communities in entity graph using label propagation."""
        try:
            edges = _query(
                "SELECT from_id, to_id, weight FROM entity_edges",
                hermes_home=self._hermes_home,
            )
            if not edges:
                return json.dumps({"status": "ok", "communities": []})

            # Build adjacency
            adj = {}
            for e in edges:
                f, t = e["from_id"], e["to_id"]
                if f not in adj:
                    adj[f] = []
                if t not in adj:
                    adj[t] = []
                w = float(e.get("weight", 1.0))
                adj[f].append((t, w))
                adj[t].append((f, w))

            # Label propagation (simplified)
            labels = {n: n for n in adj}
            for _ in range(10):  # 10 iterations
                for node in list(adj.keys()):
                    if not adj[node]:
                        continue
                    # Weighted vote
                    label_weights = {}
                    for neighbor, w in adj[node]:
                        lbl = labels[neighbor]
                        label_weights[lbl] = label_weights.get(lbl, 0) + w
                    if label_weights:
                        labels[node] = max(label_weights, key=label_weights.get)

            # Group by community
            communities = {}
            for node, label in labels.items():
                if label not in communities:
                    communities[label] = []
                communities[label].append(node)

            # Get labels for each community
            result = []
            for label, members in sorted(communities.items(), key=lambda x: -len(x[1])):
                member_labels = []
                for m in members:
                    lr = _query(
                        "SELECT label FROM entity_index WHERE entity_id = ?",
                        (m,), hermes_home=self._hermes_home, fetch="one",
                    )
                    member_labels.append(lr["label"] if lr else m)
                result.append({
                    "community_id": label,
                    "size": len(members),
                    "members": member_labels[:20],
                })

            return json.dumps({"status": "ok", "num_communities": len(result), "communities": result[:20]}, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # ── P7: Multimodal Memory ─────────────────────────────────────

    def _act_remember_multimodal(self, p: dict) -> str:
        """Remember multimodal content (images/audio) with text descriptions.
        Accepts: content (text description), media_type (image/audio/video),
                 media_url or media_path, tags, entities.
        """
        media_type = p.get("media_type", "image")
        description = p.get("content", "")
        media_path = p.get("media_path", "")
        media_url = p.get("media_url", "")

        if not description and not media_path and not media_url:
            return json.dumps({"error": "content, media_path, or media_url is required"})

        # Build multimodal content string
        parts = []
        if description:
            parts.append(description)
        if media_path:
            parts.append(f"[{media_type}: {media_path}]")
        elif media_url:
            parts.append(f"[{media_type}: {media_url}]")

        full_content = " | ".join(parts)

        # Store as a regular memory with media metadata in tags
        tags = p.get("tags", [])
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]
        tags = list(set(tags + [f"media:{media_type}", "multimodal"]))

        # Use remember action with enriched data
        remember_p = {
            "content": full_content,
            "tier": p.get("tier", "impression"),
            "tags": tags,
            "entities": p.get("entities", []),
            "scope_type": p.get("scope_type", "tenant"),
            "scope_id": p.get("scope_id", ""),
        }
        return self._act_remember(remember_p)

    # ── P8: Search Observability ───────────────────────────────────

    def _act_search_audit(self, p: dict) -> str:
        """Audit a search query — return detailed scoring breakdown."""
        query = p.get("query", "")
        if not query:
            return json.dumps({"error": "query is required"})

        now = datetime.now(timezone.utc).isoformat()
        top_k = int(p.get("max_results", 5))

        # Parse intent
        
        intent = _parse_query_intent(query)

        # Get raw results from each signal
        fts_raw = _fts_search(query, self._hermes_home, top_k=top_k * 3)
        like_raw = _bm25_search(query, self._hermes_home, top_k=top_k * 3)

        # Build score breakdown
        fts_ranks = {r["entry_id"]: i + 1 for i, r in enumerate(fts_raw)}
        bm25_ranks = {r["entry_id"]: i + 1 for i, r in enumerate(like_raw)}

        # Merge all unique entry_ids
        all_eids = set(fts_ranks.keys()) | set(bm25_ranks.keys())
        breakdown = []
        for eid in all_eids:
            row = _query(
                "SELECT entry_id, content, tier, decay, tags_json, entities_json, touched_at, created_at, deprecated_at "
                "FROM impressions WHERE entry_id = ?",
                (eid,), hermes_home=self._hermes_home, fetch="one",
            )
            if not row:
                continue

            # Compute individual signal scores
            fts_score = 0
            if eid in fts_ranks:
                fts_score = _W_FTS * max(0, 1 - (fts_ranks[eid] - 1) / max(len(fts_raw), 1))

            like_score = 0
            if eid in bm25_ranks:
                like_score = _W_LIKE * max(0, 1 - (bm25_ranks[eid] - 1) / max(len(like_raw), 1))

            import math
            decay = float(row.get("decay", 0) or 0)
            retention = max(0, 1 - decay)
            tier = row.get("tier", "impression")
            tier_bonus = _TIER_BONUS.get(tier, 0)

            total = fts_score + like_score + tier_bonus * 0.1 + retention * 0.1

            breakdown.append({
                "entry_id": eid,
                "content_preview": (row.get("content", "") or "")[:80],
                "tier": tier,
                "fts_score": round(fts_score, 4),
                "like_score": round(like_score, 4),
                "tier_bonus": round(tier_bonus, 4),
                "retention": round(retention, 4),
                "total_score": round(total, 4),
                "signals": ("fts" if eid in fts_ranks else "") + ("+bm25" if eid in bm25_ranks else ""),
            })

        breakdown.sort(key=lambda x: -x["total_score"])

        return json.dumps({
            "status": "ok",
            "query": query,
            "intent": {"type": intent.intent_type, "exclude": intent.exclude_tokens, "temporal_start": intent.temporal_start, "temporal_end": intent.temporal_end},
            "total_candidates": len(all_eids),
            "results": breakdown[:top_k],
        }, ensure_ascii=False)

    def _act_search_quality(self, p: dict) -> str:
        """Compute search quality metrics (simplified RAGAS-like)."""
        try:
            # Recall coverage: how many impressions are indexed in FTS
            total = _query("SELECT COUNT(*) as cnt FROM impressions", hermes_home=self._hermes_home, fetch="one")
            fts_count = _query("SELECT COUNT(*) as cnt FROM impression_fts", hermes_home=self._hermes_home, fetch="one")
            total_n = total["cnt"] if total else 0
            fts_n = fts_count["cnt"] if fts_count else 0

            # Entity coverage
            entity_count = _query("SELECT COUNT(*) as cnt FROM entity_index", hermes_home=self._hermes_home, fetch="one")
            edge_count = _query("SELECT COUNT(*) as cnt FROM entity_edges", hermes_home=self._hermes_home, fetch="one")

            # Feedback stats
            useful_count = _query(
                "SELECT COUNT(*) as cnt FROM retrieval_feedback WHERE verdict='useful'",
                hermes_home=self._hermes_home, fetch="one",
            )
            stale_count = _query(
                "SELECT COUNT(*) as cnt FROM retrieval_feedback WHERE verdict='stale'",
                hermes_home=self._hermes_home, fetch="one",
            )
            total_fb = (useful_count["cnt"] if useful_count else 0) + (stale_count["cnt"] if stale_count else 0)

            # Deprecated ratio
            dep_count = _query(
                "SELECT COUNT(*) as cnt FROM impressions WHERE deprecated_at IS NOT NULL",
                hermes_home=self._hermes_home, fetch="one",
            )

            # Tier distribution
            tiers = _query(
                "SELECT tier, COUNT(*) as cnt FROM impressions GROUP BY tier",
                hermes_home=self._hermes_home,
            )

            return json.dumps({
                "status": "ok",
                "metrics": {
                    "total_impressions": total_n,
                    "fts_indexed": fts_n,
                    "fts_coverage": f"{fts_n}/{total_n}" if total_n else "N/A",
                    "entities": entity_count["cnt"] if entity_count else 0,
                    "edges": edge_count["cnt"] if edge_count else 0,
                    "total_feedback": total_fb,
                    "useful_feedback": useful_count["cnt"] if useful_count else 0,
                    "stale_feedback": stale_count["cnt"] if stale_count else 0,
                    "deprecated": dep_count["cnt"] if dep_count else 0,
                    "tier_distribution": {t["tier"]: t["cnt"] for t in tiers},
                    "recall_coverage": round(fts_n / total_n * 100, 1) if total_n else 0,
                },
            }, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # ── P8b: Self-Evolution ────────────────────────────────────
    def _act_self_evolve(self, p: dict) -> str:
        """Run all 6 evolutioners. Returns summary."""
        try:
            result = _self_evolve(self._hermes_home)
            return json.dumps(result, ensure_ascii=False)
        except Exception as e:
            return json.dumps({"error": str(e)})

    # ── Session lifecycle hooks ───────────────────────────────────

    def on_session_end(self, messages: List[Dict[str, Any]]) -> None:
        """Save a session summary on exit."""
        if not messages:
            return
        try:
            # Build a compact session summary
            user_msgs = [m for m in messages if m.get("role") == "user"]
            asst_msgs = [m for m in messages if m.get("role") == "assistant"]

            transcript = (
                f"对话摘要: {len(user_msgs)} 条用户消息, {len(asst_msgs)} 条回复. "
            )
            if len(user_msgs) > 0:
                topics = _extract_entities(" ".join(
                    m.get("content", "")[:200] for m in user_msgs[-5:]
                ))
                if topics:
                    transcript += f"涉及话题: {', '.join(topics[:8])}."

            entry_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc).isoformat()
            rowid = _query(
                "INSERT INTO impressions (entry_id, title, content, scope_type, scope_id, "
                "tags_json, entities_json, hits, decay, created_at, touched_at, memory_type, tier) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 1, 0.5, ?, ?, 'event', 'impression')",
                (entry_id, "session-summary", transcript,
                 "session", self._session_id,
                 json.dumps(["auto", "session-summary"]),
                 json.dumps(_extract_entities(transcript)),
                 now, now),
                hermes_home=self._hermes_home, fetch="exec",
            )

            # FTS sync
            if rowid:
                try:
                    _query(
                        "INSERT INTO impression_fts (rowid, content, title) VALUES (?, ?, ?)",
                        (rowid, _preprocess_for_fts5(transcript), _preprocess_for_fts5("session-summary")),
                        hermes_home=self._hermes_home, fetch="exec",
                    )
                except Exception:
                    pass

            logger.info("Mnemos: saved session summary (%d msgs)", len(messages))
        except Exception as e:
            logger.warning("Mnemos on_session_end failed: %s", e)

    def on_pre_compress(self, messages: List[Dict[str, Any]]) -> str:
        """Extract insights from messages about to be compressed, save to Mnemos."""
        if not messages:
            return ""
        try:
            # Build a compact transcript of what's being compressed
            user_msgs = [m for m in messages if m.get("role") == "user"]
            asst_msgs = [m for m in messages if m.get("role") == "assistant"]

            # Extract topics (first N user messages)
            topic_text = " ".join(
                m.get("content", "")[:300] for m in user_msgs[:8]
            )
            entities = _extract_entities(topic_text)
            topics = entities[:6] if entities else ["general"]

            # Save as impression with compression decay so it naturally fades
            entry_id = str(uuid.uuid4())
            now = datetime.now(timezone.utc).isoformat()
            meta = {
                "compressed_users": len(user_msgs),
                "compressed_assistants": len(asst_msgs),
            }
            summary = (
                f"压缩段: {len(user_msgs)}条用户消息, {len(asst_msgs)}条助手回复. "
                f"话题: {', '.join(topics)}."
            )
            rowid = _query(
                "INSERT INTO impressions (entry_id, title, content, scope_type, scope_id, "
                "tags_json, entities_json, hits, decay, created_at, touched_at, "
                "memory_type, tier, extra_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 1, 0.7, ?, ?, 'compressed', 'impression', ?)",
                (entry_id, "compressed-segment", summary,
                 "session", self._session_id,
                 json.dumps(["auto", "compressed"] + topics),
                 json.dumps(entities), now, now,
                 json.dumps(meta)),
                hermes_home=self._hermes_home, fetch="exec",
            )

            # Build co-occurrence edges from entities
            if len(entities) >= 2:
                _build_edges_from_entities(
                    topic_text, entities[:10],
                    hermes_home=self._hermes_home,
                )

            # FTS sync
            if rowid:
                try:
                    _query(
                        "INSERT INTO impression_fts (rowid, content, title) VALUES (?, ?, ?)",
                        (rowid, _preprocess_for_fts5(summary), _preprocess_for_fts5("compressed-segment")),
                        hermes_home=self._hermes_home, fetch="exec",
                    )
                except Exception:
                    pass

            logger.info("Mnemos: saved compressed segment (%d msgs, topics=%s)",
                         len(messages), topics)

            # Return context for the compression prompt
            return f"[Mnemos存档] 当前压缩段涉及: {', '.join(topics)}。"
        except Exception as e:
            logger.warning("Mnemos on_pre_compress failed: %s", e)
            return ""

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Mirror built-in memory writes to Mnemos."""
        if action == "add" and content:
            self._act_remember({
                "content": content,
                "title": f"memory_write_{target}",
                "tags": [target, "hermes-memory"],
                "memory_type": "timeless",
            })

    # ── Delegation hook (P1: Mnemos-powered multi-agent coordination) ──

    def on_delegation(self, task: str, result: str, *,
                      child_session_id: str = "", **kwargs) -> None:
        """Record sub-agent delegation outcomes into Mnemos memory.

        MemoryProvider ABC hook — called by delegate_tool.py after each
        sub-agent task completes. Saves the task+result as an 'impression'
        so the parent agent and future sessions benefit from sub-agent work.
        """
        if result and len(result.strip()) > 20:
            content = (
                f"[Sub-agent result] Task: {task}\n"
                f"Result: {result.strip()[:2000]}"
            )
            self._act_remember({
                "content": content,
                "title": f"delegation_{child_session_id or '?'}",
                "tags": ["delegation", "sub-agent"],
                "memory_type": "timeless",
            })


# ══════════════════════════════════════════════════════════════════════
#  P8: Self-Evolution Engine
# ══════════════════════════════════════════════════════════════════════
#
#  6 Evolutioners:
#   1. tier_drift          — bidirectional cross-tier drift
#   2. graph_evolve        — knowledge graph auto-growth + prune
#   3. recall_optimize     — recall success rate feedback
#   4. quality_gate        — memory quality self-assessment
#   5. auto_consolidate    — fragment memory merge
#   6. adaptive_stability  — feedback-driven decay adaptation
#
#  Orchestrator: self_evolve(hermes_home) → summary dict
# ══════════════════════════════════════════════════════════════════════


def _log_evolution(conn, evolver: str, action: str,
                    entry_id: str = "", detail: dict = None) -> None:
    """Log an evolution action for audit trail."""
    try:
        conn.execute(
            "INSERT INTO evolution_log (evolver, action, entry_id, detail, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (evolver, action, entry_id, json.dumps(detail or {}, ensure_ascii=False),
             datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    except Exception:
        pass  # table might not exist yet


def _get_evo_state(conn, key: str, default: str = "") -> str:
    """Read persistent evolution state."""
    try:
        row = conn.execute(
            "SELECT value FROM evolution_state WHERE key = ?", (key,)
        ).fetchone()
        return row[0] if row else default
    except Exception:
        return default


def _set_evo_state(conn, key: str, value: str) -> None:
    """Write persistent evolution state."""
    try:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT OR REPLACE INTO evolution_state (key, value, updated_at) VALUES (?, ?, ?)",
            (key, value, now),
        )
    except Exception:
        pass


# ── 1. Tier Drift (bidirectional) ─────────────────────────────────
def _evolve_tier_drift(conn) -> dict:
    """Bidirectional tier drift — memories move up AND down based on usage."""
    now = datetime.now(timezone.utc)
    promoted = demoted = 0
    details = []

    # UPGRADE: impression → context (hits >= 3, age > 7d)
    rows = _query(
        "SELECT entry_id, hits, decay, created_at FROM impressions "
        "WHERE tier = 'impression' AND hits >= 3 "
        "AND julianday(?) - julianday(created_at) > 7 "
        "ORDER BY hits DESC LIMIT 20",
        (now.isoformat(),), hermes_home="",
    )
    for r in rows:
        entry_id = r["entry_id"]
        _query(
            "UPDATE impressions SET tier = 'context' WHERE entry_id = ?",
            (entry_id,), hermes_home="", fetch="exec",
        )
        _log_evolution(conn, "tier_drift", "promote_impression_to_context", entry_id,
                        {"hits": r["hits"], "decay": r["decay"]})
        promoted += 1
        details.append(f"promoted {entry_id[:8]}... (hits={r['hits']})")

    # UPGRADE: context → core (hits >= 5, decay < 0.5)
    rows = _query(
        "SELECT entry_id, hits, decay FROM impressions "
        "WHERE tier = 'context' AND hits >= 5 AND decay < 0.5 "
        "ORDER BY hits DESC LIMIT 10",
        (), hermes_home="", fetch="all",
    )
    for r in rows:
        entry_id = r["entry_id"]
        _query(
            "UPDATE impressions SET tier = 'core' WHERE entry_id = ?",
            (entry_id,), hermes_home="", fetch="exec",
        )
        _log_evolution(conn, "tier_drift", "promote_context_to_core", entry_id,
                        {"hits": r["hits"], "decay": r["decay"]})
        promoted += 1
        details.append(f"promoted {entry_id[:8]}... to core (hits={r['hits']})")

    # DEMOTE: core → context (hits = 0, decay > 0.8, age > 30d)
    rows = _query(
        "SELECT entry_id, hits, decay, created_at FROM impressions "
        "WHERE tier = 'core' AND hits = 0 AND decay > 0.8 "
        "AND julianday(?) - julianday(created_at) > 30 "
        "LIMIT 10",
        (now.isoformat(),), hermes_home="", fetch="all",
    )
    for r in rows:
        entry_id = r["entry_id"]
        _query(
            "UPDATE impressions SET tier = 'context' WHERE entry_id = ?",
            (entry_id,), hermes_home="", fetch="exec",
        )
        _log_evolution(conn, "tier_drift", "demote_core_to_context", entry_id,
                        {"hits": r["hits"], "decay": r["decay"]})
        demoted += 1
        details.append(f"demoted {entry_id[:8]}... (decay={r['decay']:.2f})")

    # DEMOTE: context → impression (hits = 0, decay > 0.9, age > 60d)
    rows = _query(
        "SELECT entry_id, hits, decay FROM impressions "
        "WHERE tier = 'context' AND hits = 0 AND decay > 0.9 "
        "AND julianday(?) - julianday(created_at) > 60 "
        "LIMIT 10",
        (now.isoformat(),), hermes_home="", fetch="all",
    )
    for r in rows:
        entry_id = r["entry_id"]
        _query(
            "UPDATE impressions SET tier = 'impression' WHERE entry_id = ?",
            (entry_id,), hermes_home="", fetch="exec",
        )
        _log_evolution(conn, "tier_drift", "demote_context_to_impression", entry_id,
                        {"decay": r["decay"]})
        demoted += 1
        details.append(f"demoted {entry_id[:8]}... to impression (decay={r['decay']:.2f})")

    return {"promoted": promoted, "demoted": demoted, "details": details[:10]}


# ── 2. Knowledge Graph Auto-Evolution ──────────────────────────────
def _evolve_graph(conn) -> dict:
    """Auto-grow and prune the knowledge graph."""
    actions = {"edges_pruned": 0, "edges_merged": 0, "cross_links": 0}

    # Prune: remove edges where both ends have decay > 0.95 (both nearly forgotten)
    try:
        rows = _query(
            "SELECT e.id, e.from_id, e.to_id FROM entity_edges e "
            "JOIN impressions i1 ON i1.entry_id = e.from_id "
            "JOIN impressions i2 ON i2.entry_id = e.to_id "
            "WHERE i1.decay > 0.95 AND i2.decay > 0.95 "
            "LIMIT 50",
            (), hermes_home="", fetch="all",
        )
        # Note: from_id/to_id are label strings in entity_edges, not entry_ids
        # So we need to use entity_index to match
        rows = _query(
            "SELECT e.rowid, e.from_id, e.to_id FROM entity_edges e "
            "JOIN entity_index i1 ON i1.label = e.from_id "
            "JOIN impressions p1 ON p1.entry_id = i1.entity_id "
            "JOIN entity_index i2 ON i2.label = e.to_id "
            "JOIN impressions p2 ON p2.entry_id = i2.entity_id "
            "WHERE p1.decay > 0.95 AND p2.decay > 0.95 "
            "LIMIT 50",
            (), hermes_home="", fetch="all",
        )
        for r in rows:
            _query(
                "DELETE FROM entity_edges WHERE rowid = ?",
                (r["rowid"],), hermes_home="", fetch="exec",
            )
            _log_evolution(conn, "graph_evolve", "prune_edge", "",
                            {"from": r["from_id"], "to": r["to_id"]})
            actions["edges_pruned"] += 1
    except Exception:
        pass

    # Merge duplicate edges: same from_id + to_id, merge into max weight
    try:
        dups = _query(
            "SELECT from_id, to_id, COUNT(*) as cnt, MAX(weight) as max_w "
            "FROM entity_edges GROUP BY from_id, to_id HAVING cnt > 1",
            (), hermes_home="", fetch="all",
        )
        for d in dups:
            # Delete all but the first
            _query(
                "DELETE FROM entity_edges WHERE rowid NOT IN ("
                "  SELECT rowid FROM entity_edges WHERE from_id = ? AND to_id = ? LIMIT 1"
                ") AND from_id = ? AND to_id = ?",
                (d["from_id"], d["to_id"], d["from_id"], d["to_id"]),
                hermes_home="", fetch="exec",
            )
            # Update weight to max
            _query(
                "UPDATE entity_edges SET weight = ? "
                "WHERE from_id = ? AND to_id = ?",
                (d["max_w"], d["from_id"], d["to_id"]),
                hermes_home="", fetch="exec",
            )
            actions["edges_merged"] += 1
    except Exception:
        pass

    # Cross-link: find high-value isolated entities and connect them
    try:
        # Find entities with high PageRank but no edges
        isolated = _query(
            "SELECT entity_id, label FROM entity_index "
            "WHERE entity_id NOT IN (SELECT DISTINCT from_id FROM entity_edges) "
            "AND entity_id NOT IN (SELECT DISTINCT to_id FROM entity_edges) "
            "AND label != '' LIMIT 5",
            (), hermes_home="", fetch="all",
        )
        # Find entities with most edges and connect isolated ones to them
        hubs = _query(
            "SELECT label, COUNT(*) as cnt FROM entity_edges "
            "GROUP BY label ORDER BY cnt DESC LIMIT 3",
            (), hermes_home="", fetch="all",
        )[:3] if True else []

        for iso in isolated[:3]:
            for hub in hubs[:1]:
                # Check if they co-occur in any impression
                co = _query(
                    "SELECT COUNT(*) as cnt FROM impressions "
                    "WHERE entities_json LIKE ? AND entities_json LIKE ?",
                    (f'%"{iso["label"]}%"', f'%"{hub["label"]}%"'),
                    hermes_home="", fetch="one",
                )
                if co and co["cnt"] > 0:
                    # Check edge doesn't already exist
                    existing = _query(
                        "SELECT 1 FROM entity_edges "
                        "WHERE (from_id = ? AND to_id = ?) OR (from_id = ? AND to_id = ?) LIMIT 1",
                        (iso["label"], hub["label"], hub["label"], iso["label"]),
                        hermes_home="", fetch="one",
                    )
                    if not existing:
                        _query(
                            "INSERT INTO entity_edges (from_id, to_id, label, weight, created_at) "
                            "VALUES (?, ?, 'co-occurrence', 0.5, ?)",
                            (iso["label"], hub["label"],
                             datetime.now(timezone.utc).isoformat()),
                            hermes_home="", fetch="exec",
                        )
                        actions["cross_links"] += 1
    except Exception:
        pass

    return actions


# ── 3. Recall Success Rate Feedback ────────────────────────────────
def _evolve_recall_optimize(conn) -> dict:
    """Use retrieval_feedback stats to adjust search weights."""
    result = {"total_feedback": 0, "action": "none"}

    try:
        total = _query(
            "SELECT COUNT(*) as cnt FROM retrieval_feedback",
            (), hermes_home="", fetch="one",
        )
        if not total or total["cnt"] < 5:
            return result  # Not enough data

        result["total_feedback"] = total["cnt"]

        # Per-tier useful/stale ratio
        useful = _query(
            "SELECT COUNT(*) as cnt FROM retrieval_feedback WHERE verdict = 'useful'",
            (), hermes_home="", fetch="one",
        )
        stale = _query(
            "SELECT COUNT(*) as cnt FROM retrieval_feedback WHERE verdict = 'stale'",
            (), hermes_home="", fetch="one",
        )
        u = useful["cnt"] if useful else 0
        s = stale["cnt"] if stale else 0
        result["useful"] = u
        result["stale"] = s

        # If stale > 60% of total feedback → accelerate global decay
        if s > 0 and s / max(u + s, 1) > 0.6:
            _query(
                "UPDATE impressions SET decay = MIN(decay + 0.1, 1.0) "
                "WHERE decay > 0 AND decay < 0.95 "
                "AND entry_id NOT IN ("
                "  SELECT entry_id FROM retrieval_feedback WHERE verdict = 'useful'"
                ") LIMIT 50",
                (), hermes_home="", fetch="exec",
            )
            _log_evolution(conn, "recall_optimize", "accelerate_stale_decay",
                            "", {"stale_ratio": round(s / max(u + s, 1), 3)})
            result["action"] = "accelerated_decay"

        # If useful > 80% → boost stability of well-retrieved memories
        if u > 0 and u / max(u + s, 1) > 0.8:
            _query(
                "UPDATE impressions SET touched_at = ? "
                "WHERE entry_id IN ("
                "  SELECT entry_id FROM retrieval_feedback WHERE verdict = 'useful'"
                ")",
                (datetime.now(timezone.utc).isoformat(),),
                hermes_home="", fetch="exec",
            )
            _log_evolution(conn, "recall_optimize", "boost_useful_stability", "",
                            {"useful_ratio": round(u / max(u + s, 1), 3)})
            result["action"] = "boosted_stability"

    except Exception as e:
        result["error"] = str(e)

    return result


# ── 4. Quality Gate ────────────────────────────────────────────────
def _evolve_quality_gate(conn) -> dict:
    """Self-assess memory quality and mark low-quality entries."""
    now = datetime.now(timezone.utc)  # keep aware — created_at also has tzinfo
    marked_low = marked_dead = 0

    try:
        rows = _query(
            "SELECT entry_id, hits, decay, content, tags_json, entities_json, created_at "
            "FROM impressions WHERE tier = 'impression' LIMIT 200",
            (), hermes_home="", fetch="all",
        )

        max_hits = max((r["hits"] for r in rows), default=1) or 1

        for r in rows:
            # Quality score
            entities = len(json.loads(r["entities_json"] or "[]")) if r["entities_json"] else 0
            hit_score = r["hits"] / max_hits
            length_score = min(len(r["content"] or "") / 200, 1.0)
            # Parse created_at with timezone handling (mix of naive/aware in DB)
            if r["created_at"]:
                dt = datetime.fromisoformat(r["created_at"])
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                age_days = (now - dt).days
            else:
                age_days = 0
            decay_score = max(0, 1.0 - r["decay"])

            quality = (
                entities * 0.03 +    # 0-0.3 for entity count
                hit_score * 0.2 +    # 0-0.2 for hits
                length_score * 0.25 + # 0-0.25 for content length
                decay_score * 0.25   # 0-0.25 for freshness
            )

            # Read existing quality from extra_json
            extra = {}
            try:
                extra = json.loads(r.get("tags_json") or "{}") if False else {}
            except Exception:
                pass

            # Actually use extra_json
            try:
                erow = _query(
                    "SELECT extra_json FROM impressions WHERE entry_id = ?",
                    (r["entry_id"],), hermes_home="", fetch="one",
                )
                if erow and erow["extra_json"]:
                    extra = json.loads(erow["extra_json"])
            except Exception:
                pass

            old_q = extra.get("quality", "")
            new_q = "low" if quality < 0.15 else "dead" if (r["decay"] > 0.92 and r["hits"] == 0 and age_days > 30) else "normal"

            if new_q != old_q and new_q in ("low", "dead"):
                extra["quality"] = new_q
                extra["quality_score"] = round(quality, 3)
                _query(
                    "UPDATE impressions SET extra_json = ? WHERE entry_id = ?",
                    (json.dumps(extra), r["entry_id"]),
                    hermes_home="", fetch="exec",
                )
                _log_evolution(conn, "quality_gate", f"mark_{new_q}", r["entry_id"],
                                {"score": round(quality, 3), "decay": r["decay"], "hits": r["hits"]})
                if new_q == "dead":
                    marked_dead += 1
                else:
                    marked_low += 1

    except Exception as e:
        return {"error": str(e)}

    return {"marked_low": marked_low, "marked_dead": marked_dead}


# ── 5. Auto-Consolidate (Fragment Merge) ───────────────────────────
def _evolve_consolidate(conn) -> dict:
    """Merge similar fragment memories to reduce noise."""
    merged = 0
    details = []

    try:
        # Find low-quality impressions with high overlap potential
        candidates = _query(
            "SELECT entry_id, content, title, tags_json, hits, decay, tier "
            "FROM impressions "
            "WHERE tier = 'impression' AND length(content) < 100 "
            "AND hits = 0 ORDER BY created_at DESC LIMIT 50",
            (), hermes_home="", fetch="all",
        )

        for c in candidates:
            # Find a similar candidate (simple content overlap on first 30 chars)
            c_prefix = (c["content"] or "")[:30]
            if len(c_prefix) < 10:
                continue

            match = _query(
                "SELECT entry_id, content, hits, tier FROM impressions "
                "WHERE entry_id != ? AND length(content) < 200 "
                "AND (content LIKE ? OR title LIKE ?) LIMIT 1",
                (c["entry_id"], f"%{c_prefix}%", f"%{(c['title'] or '')[:15]}%"),
                hermes_home="", fetch="one",
            )

            if match:
                # Merge into the one with higher hits
                if match["hits"] >= c["hits"]:
                    keep, drop = match["entry_id"], c["entry_id"]
                else:
                    keep, drop = c["entry_id"], match["entry_id"]

                # Boost the keeper's hits
                _query(
                    "UPDATE impressions SET hits = hits + 1 WHERE entry_id = ?",
                    (keep,), hermes_home="", fetch="exec",
                )
                # Remove the dropped one
                _query(
                    "DELETE FROM impressions WHERE entry_id = ?",
                    (drop,), hermes_home="", fetch="exec",
                )
                # Remove from FTS
                try:
                    _query(
                        "DELETE FROM impression_fts WHERE rowid IN ("
                        "  SELECT rowid FROM impressions WHERE entry_id = ?"
                        ")",
                        (drop,), hermes_home="", fetch="exec",
                    )
                except Exception:
                    pass

                _log_evolution(conn, "auto_consolidate", "merge", keep,
                                {"dropped": drop, "reason": "fragment_overlap"})
                merged += 1
                details.append(f"merged {drop[:8]}→{keep[:8]}")

    except Exception as e:
        return {"error": str(e)}

    return {"merged": merged, "details": details[:10]}


# ── 6. Adaptive Stability ─────────────────────────────────────────
def _evolve_adaptive_stability(conn) -> dict:
    """Apply retrieval feedback to adjust memory stability in batch."""
    now = datetime.now(timezone.utc)
    boosted = decayed = 0

    try:
        # Apply "useful" feedback: touch memories (reset touched_at)
        useful_entries = _query(
            "SELECT DISTINCT entry_id FROM retrieval_feedback WHERE verdict = 'useful' "
            "AND entry_id IN (SELECT entry_id FROM impressions)",
            (), hermes_home="", fetch="all",
        )
        for r in useful_entries:
            _query(
                "UPDATE impressions SET touched_at = ? WHERE entry_id = ?",
                (now.isoformat(), r["entry_id"]),
                hermes_home="", fetch="exec",
            )
            _log_evolution(conn, "adaptive_stability", "boost_useful", r["entry_id"],
                            {"reset_touched_at": now.isoformat()})
            boosted += 1

        # Apply "stale" feedback: accelerate decay
        stale_entries = _query(
            "SELECT DISTINCT entry_id FROM retrieval_feedback WHERE verdict = 'stale' "
            "AND entry_id IN (SELECT entry_id FROM impressions)",
            (), hermes_home="", fetch="all",
        )
        for r in stale_entries:
            _query(
                "UPDATE impressions SET decay = MIN(decay + 0.15, 1.0) WHERE entry_id = ?",
                (r["entry_id"],),
                hermes_home="", fetch="exec",
            )
            _log_evolution(conn, "adaptive_stability", "decay_stale", r["entry_id"],
                            {"decay_boost": 0.15})
            decayed += 1

        # Update evolution state with last run time
        _set_evo_state(conn, "last_stability_run", now.isoformat())

    except Exception as e:
        return {"error": str(e)}

    return {"boosted": boosted, "decayed": decayed}


# ── Orchestrator ───────────────────────────────────────────────────
def _self_evolve(hermes_home: str = "") -> dict:
    """Run all 6 evolutioners in order. Returns summary."""
    results = {}
    try:
        conn = _connect(hermes_home)
        try:
            # Phase 1: Tier drift (bidirectional)
            results["tier_drift"] = _evolve_tier_drift(conn)
            conn.commit()

            # Phase 2: Graph evolution
            results["graph_evolve"] = _evolve_graph(conn)
            conn.commit()

            # Phase 3: Quality gate
            results["quality_gate"] = _evolve_quality_gate(conn)
            conn.commit()

            # Phase 4: Auto-consolidate (fragment merge)
            results["auto_consolidate"] = _evolve_consolidate(conn)
            conn.commit()

            # Phase 5: Recall optimization
            results["recall_optimize"] = _evolve_recall_optimize(conn)
            conn.commit()

            # Phase 6: Adaptive stability
            results["adaptive_stability"] = _evolve_adaptive_stability(conn)
            conn.commit()

            # Log the full evolution run
            _log_evolution(conn, "self_evolve", "full_run", "",
                            {"phases": list(results.keys())})
            conn.commit()

            # Update last evolution timestamp
            _set_evo_state(conn, "last_evolve_run",
                           datetime.now(timezone.utc).isoformat())
            conn.commit()

        finally:
            conn.close()

        results["status"] = "ok"
    except Exception as e:
        results["status"] = "error"
        results["error"] = str(e)

    return results


# ══════════════════════════════════════════════════════════════════════
#  Plugin registration
# ══════════════════════════════════════════════════════════════════════

def register(context: Any) -> None:
    provider = MnemosMemoryProvider()
    if provider.is_available():
        context.register_memory_provider(provider)
        logger.info("Mnemos: registered as memory provider")
    else:
        logger.warning("Mnemos: not available, skipping registration")

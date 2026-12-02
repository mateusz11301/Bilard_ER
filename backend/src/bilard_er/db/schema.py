from __future__ import annotations

import sqlite3
from pathlib import Path

from bilard_er.config import DEFAULT_DB_PATH


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;
PRAGMA foreign_keys = ON;
PRAGMA temp_store = MEMORY;

-- =========================================================================
-- BRONZE LAYER: raw payloads & incremental sync checkpoints
-- =========================================================================
CREATE TABLE IF NOT EXISTS raw_sources (
    source TEXT NOT NULL,           -- 'cuescore' | 'pzbil'
    entity_type TEXT NOT NULL,      -- 'player' | 'tournament' | 'venue' | 'club' | 'ranking'
    source_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    payload_hash TEXT NOT NULL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (source, entity_type, source_id)
);

CREATE TABLE IF NOT EXISTS sync_checkpoints (
    sync_key TEXT PRIMARY KEY,
    cursor TEXT,
    last_synced_at TEXT NOT NULL,
    meta_json TEXT
);

-- =========================================================================
-- SILVER LAYER: normalized source accounts, venues, tournaments, matches
-- =========================================================================
CREATE TABLE IF NOT EXISTS source_accounts (
    account_uid TEXT PRIMARY KEY,   -- e.g. 'pzbil:1738' or 'cuescore:33857092'
    source TEXT NOT NULL,           -- 'pzbil' | 'cuescore'
    source_id TEXT NOT NULL,
    full_name TEXT NOT NULL,
    first_name TEXT NOT NULL DEFAULT '',
    last_name TEXT NOT NULL DEFAULT '',
    url TEXT DEFAULT '',
    image_url TEXT DEFAULT '',
    image_token TEXT DEFAULT '',
    is_default_avatar INTEGER NOT NULL DEFAULT 1,
    badge TEXT DEFAULT '',          -- 'claimed' | 'unverified' | 'pzbil_official'
    country_code TEXT DEFAULT '',   -- 'POL', 'BRN', '' etc.
    lives_in_city TEXT DEFAULT '',
    birth_year INTEGER,
    license_no TEXT DEFAULT '',
    license_year INTEGER,
    game_card_no TEXT DEFAULT '',
    gender_hint TEXT DEFAULT '',    -- 'M' | 'F' | ''
    age_category_hint TEXT DEFAULT '', -- 'junior' | 'senior' | 'open' | ''

    -- Normalized & Slavic-canonicalized name representations
    norm_first TEXT NOT NULL DEFAULT '',
    norm_last TEXT NOT NULL DEFAULT '',
    norm_full TEXT NOT NULL DEFAULT '',
    canon_first TEXT NOT NULL DEFAULT '',
    canon_last TEXT NOT NULL DEFAULT '',
    canon_full TEXT NOT NULL DEFAULT '',
    first_name_group TEXT NOT NULL DEFAULT '',

    -- Aggregated behavioral & contextual features (Feature Store)
    primary_club TEXT DEFAULT '',
    primary_city TEXT DEFAULT '',
    primary_lat REAL,
    primary_lng REAL,
    cities_json TEXT DEFAULT '{}',      -- {"warszawa": 12, "kielce": 2}
    clubs_json TEXT DEFAULT '[]',       -- normalized club names
    venues_json TEXT DEFAULT '{}',      -- {"venue_id": count}
    branches_json TEXT DEFAULT '{}',    -- {"pool": 10, "snooker": 2}
    categories_json TEXT DEFAULT '[]',  -- ["open", "amator", "junior"]
    first_active_year INTEGER,
    last_active_year INTEGER,
    tournaments_count INTEGER NOT NULL DEFAULT 0,
    matches_count INTEGER NOT NULL DEFAULT 0,
    wins_count INTEGER NOT NULL DEFAULT 0,
    win_rate REAL,
    elo_estimate REAL,
    is_polish_scope INTEGER NOT NULL DEFAULT 1,
    features_dirty INTEGER NOT NULL DEFAULT 1,
    updated_at TEXT NOT NULL,
    UNIQUE(source, source_id)
);

CREATE INDEX IF NOT EXISTS idx_accounts_source ON source_accounts(source, source_id);
CREATE INDEX IF NOT EXISTS idx_accounts_dirty ON source_accounts(features_dirty);
CREATE INDEX IF NOT EXISTS idx_accounts_canon_last ON source_accounts(canon_last);
CREATE INDEX IF NOT EXISTS idx_accounts_norm_full ON source_accounts(norm_full);

-- Multi-pass blocking index for O(1) online candidate retrieval
CREATE TABLE IF NOT EXISTS blocking_index (
    block_type TEXT NOT NULL,       -- 'phon_last_fi' | 'pref3' | 'rev_phon' | 'tri_last' | 'exact_norm'
    block_key TEXT NOT NULL,
    account_uid TEXT NOT NULL,
    PRIMARY KEY (block_type, block_key, account_uid),
    FOREIGN KEY (account_uid) REFERENCES source_accounts(account_uid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_blocking_lookup ON blocking_index(block_type, block_key);
CREATE INDEX IF NOT EXISTS idx_blocking_uid ON blocking_index(account_uid);

-- Venues (CueScore) & Clubs (PZBil)
CREATE TABLE IF NOT EXISTS venues_clubs (
    venue_uid TEXT PRIMARY KEY,     -- 'cuescore:29830615' or 'pzbil:264'
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    name TEXT NOT NULL,
    norm_name TEXT NOT NULL DEFAULT '',
    city TEXT DEFAULT '',
    norm_city TEXT DEFAULT '',
    postcode TEXT DEFAULT '',
    address TEXT DEFAULT '',
    lat REAL,
    lng REAL,
    country_code TEXT DEFAULT '',
    updated_at TEXT NOT NULL,
    UNIQUE(source, source_id)
);

-- Tournaments & Leagues from both platforms
CREATE TABLE IF NOT EXISTS tournaments (
    tournament_uid TEXT PRIMARY KEY, -- 'cuescore:93295774' or 'pzbil:1084'
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    name TEXT NOT NULL,
    norm_name TEXT NOT NULL DEFAULT '',
    event_type TEXT DEFAULT 'tournament', -- 'tournament' | 'league' | 'ranking'
    start_date TEXT DEFAULT '',     -- YYYY-MM-DD
    end_date TEXT DEFAULT '',
    year INTEGER,
    discipline TEXT DEFAULT '',     -- '8-ball', '9-ball', '10-ball', 'snooker', 'heyball', 'carom'
    branch TEXT DEFAULT '',         -- 'pool' | 'snooker' | 'carom' | 'heyball' | 'other'
    category TEXT DEFAULT '',       -- 'open' | 'women' | 'junior' | 'senior' | 'amator' | 'disabled'
    city TEXT DEFAULT '',
    norm_city TEXT DEFAULT '',
    lat REAL,
    lng REAL,
    venue_uid TEXT DEFAULT '',
    owner_name TEXT DEFAULT '',
    url TEXT DEFAULT '',
    participants_fetched INTEGER NOT NULL DEFAULT 0,
    matches_fetched INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    UNIQUE(source, source_id)
);

CREATE INDEX IF NOT EXISTS idx_tournaments_date ON tournaments(source, start_date);
CREATE INDEX IF NOT EXISTS idx_tournaments_pending ON tournaments(source, participants_fetched);

-- Cross-platform tournament bridge (same real-world tournament on PZBil & CueScore)
CREATE TABLE IF NOT EXISTS tournament_links (
    pzbil_tournament_uid TEXT NOT NULL,
    cuescore_tournament_uid TEXT NOT NULL,
    similarity REAL NOT NULL,
    date_diff_days INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (pzbil_tournament_uid, cuescore_tournament_uid)
);

-- Participations (player <-> tournament)
CREATE TABLE IF NOT EXISTS participations (
    account_uid TEXT NOT NULL,
    tournament_uid TEXT NOT NULL,
    source TEXT NOT NULL,
    event_date TEXT DEFAULT '',     -- YYYY-MM-DD
    club_name TEXT DEFAULT '',
    city TEXT DEFAULT '',
    norm_city TEXT DEFAULT '',
    lat REAL,
    lng REAL,
    category TEXT DEFAULT '',
    branch TEXT DEFAULT '',
    place INTEGER,
    points REAL,
    PRIMARY KEY (account_uid, tournament_uid),
    FOREIGN KEY (account_uid) REFERENCES source_accounts(account_uid) ON DELETE CASCADE,
    FOREIGN KEY (tournament_uid) REFERENCES tournaments(tournament_uid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_part_tournament ON participations(tournament_uid);
CREATE INDEX IF NOT EXISTS idx_part_account_date ON participations(account_uid, event_date);

-- Match graph edges (opponent co-occurrence & sporting fingerprint)
CREATE TABLE IF NOT EXISTS matches (
    match_uid TEXT PRIMARY KEY,     -- 'cuescore:93157960'
    source TEXT NOT NULL,
    tournament_uid TEXT NOT NULL,
    match_date TEXT DEFAULT '',
    account_a_uid TEXT NOT NULL,
    account_b_uid TEXT NOT NULL,
    score_a INTEGER,
    score_b INTEGER,
    winner_uid TEXT DEFAULT '',
    branch TEXT DEFAULT '',
    FOREIGN KEY (account_a_uid) REFERENCES source_accounts(account_uid) ON DELETE CASCADE,
    FOREIGN KEY (account_b_uid) REFERENCES source_accounts(account_uid) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_matches_a ON matches(account_a_uid);
CREATE INDEX IF NOT EXISTS idx_matches_b ON matches(account_b_uid);
CREATE INDEX IF NOT EXISTS idx_matches_tourn ON matches(tournament_uid);

-- Term frequency statistics for Fellegi-Sunter rarity weighting
CREATE TABLE IF NOT EXISTS name_frequencies (
    field_type TEXT NOT NULL,       -- 'norm_last' | 'canon_last' | 'norm_first' | 'first_group'
    token TEXT NOT NULL,
    doc_count INTEGER NOT NULL,
    freq REAL NOT NULL,
    PRIMARY KEY (field_type, token)
);

-- =========================================================================
-- GOLD LAYER: Golden Players, Crosswalk, Constraints, Review Queue, ML
-- =========================================================================
CREATE TABLE IF NOT EXISTS golden_players (
    golden_id TEXT PRIMARY KEY,     -- UUID or deterministic 'gp_...'
    canonical_name TEXT NOT NULL,
    first_name TEXT NOT NULL DEFAULT '',
    last_name TEXT NOT NULL DEFAULT '',
    birth_year INTEGER,
    license_no TEXT DEFAULT '',
    primary_club TEXT DEFAULT '',
    primary_city TEXT DEFAULT '',
    country_code TEXT DEFAULT 'POL',
    image_url TEXT DEFAULT '',
    gender_hint TEXT DEFAULT '',
    elo_estimate REAL,
    tournaments_total INTEGER NOT NULL DEFAULT 0,
    accounts_count INTEGER NOT NULL DEFAULT 1,
    has_pzbil INTEGER NOT NULL DEFAULT 0,
    has_cuescore INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_golden_name ON golden_players(canonical_name);

-- Crosswalk: maps every source_account -> golden_player
CREATE TABLE IF NOT EXISTS identity_links (
    account_uid TEXT PRIMARY KEY,
    golden_id TEXT NOT NULL,
    match_confidence REAL NOT NULL DEFAULT 1.0,
    link_method TEXT NOT NULL DEFAULT 'seed', -- 'seed' | 'auto_ml' | 'human_approved' | 'tournament_bridge'
    linked_at TEXT NOT NULL,
    FOREIGN KEY (account_uid) REFERENCES source_accounts(account_uid) ON DELETE CASCADE,
    FOREIGN KEY (golden_id) REFERENCES golden_players(golden_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_links_golden ON identity_links(golden_id);

-- Hard CANNOT_LINK & MUST_LINK constraints (ordered: account_uid_a < account_uid_b)
CREATE TABLE IF NOT EXISTS pairwise_constraints (
    account_uid_a TEXT NOT NULL,
    account_uid_b TEXT NOT NULL,
    constraint_type TEXT NOT NULL,  -- 'CANNOT_LINK' | 'MUST_LINK'
    reason TEXT NOT NULL,
    source TEXT NOT NULL,           -- 'auto_same_tournament' | 'auto_spatiotemporal' | 'auto_birth_year' | 'auto_license' | 'auto_age_conflict' | 'human'
    created_at TEXT NOT NULL,
    PRIMARY KEY (account_uid_a, account_uid_b, constraint_type)
);

CREATE INDEX IF NOT EXISTS idx_constraints_a ON pairwise_constraints(account_uid_a);
CREATE INDEX IF NOT EXISTS idx_constraints_b ON pairwise_constraints(account_uid_b);

-- Human-in-the-loop Review Queue (grey zone)
CREATE TABLE IF NOT EXISTS review_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    account_uid_a TEXT NOT NULL,
    account_uid_b TEXT NOT NULL,
    match_prob REAL NOT NULL,
    bayes_log_odds REAL NOT NULL,
    features_json TEXT NOT NULL,
    explanation_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', -- 'pending' | 'approved_merge' | 'rejected_split' | 'skipped'
    decided_by TEXT DEFAULT '',
    decided_at TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    UNIQUE(account_uid_a, account_uid_b)
);

CREATE INDEX IF NOT EXISTS idx_review_status_prob ON review_queue(status, match_prob DESC);

-- Active Learning labeled pairs (used to recalibrate ML model)
CREATE TABLE IF NOT EXISTS ml_training_labels (
    account_uid_a TEXT NOT NULL,
    account_uid_b TEXT NOT NULL,
    label INTEGER NOT NULL,         -- 1 = same person, 0 = different people
    source TEXT NOT NULL,           -- 'human' | 'weak_auto'
    features_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (account_uid_a, account_uid_b)
);

-- Full audit trail of cluster splits, merges, and live updates
CREATE TABLE IF NOT EXISTS merge_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action TEXT NOT NULL,
    golden_id TEXT DEFAULT '',
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 30000;")
    return conn


def init_db(db_path: Path | str | None = None) -> Path:
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    conn = get_connection(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()
    return path

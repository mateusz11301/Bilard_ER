from __future__ import annotations

import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz
from rapidfuzz.distance import DamerauLevenshtein, JaroWinkler

from bilard_er.config import DEFAULT_MODEL_DIR, THRESHOLDS
from bilard_er.normalization.geo import haversine_km


def _sigmoid(x: float) -> float:
    x = max(-25.0, min(25.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _cosine_counter(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    common = set(a.keys()) & set(b.keys())
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


@dataclass
class PairScoreResult:
    match_prob: float
    log_odds: float
    features: dict[str, Any]
    explanation: list[dict[str, Any]]
    common_name_capped: bool = False


class HybridEntityScorer:
    """
    Probabilistic Fellegi-Sunter Entity Resolution scorer with:
      - Slavic/Cyrillic name similarity & token-reversal handling
      - Empirical Term-Frequency (TF) rarity adjustment for surnames
      - Cross-platform linked tournament bridge
      - Geographic distance & club/venue overlap
      - Opponent social graph overlap
      - Sporting fingerprint (branch cosine, Elo difference)
      - CueScore claimed/unverified duplicate asymmetry
      - Optional Splink EM calibrated weights + Active Learning sklearn LogisticRegression blend
      - Risk-asymmetric homonym shield (never auto-merges common surnames without context!)
    """

    def __init__(self, conn: sqlite3.Connection, model_dir: Path | None = None):
        self.conn = conn
        self.model_dir = model_dir or DEFAULT_MODEL_DIR
        self._freq_cache: dict[tuple[str, str], float] = {}
        self._opponents_cache: dict[str, set[str]] = {}
        self._tourn_links_cache: dict[str, set[str]] = {}
        self._participations_cache: dict[str, set[str]] = {}
        self._em_weights: dict[str, float] = {}
        self._al_model: Any = None
        self._al_feature_names: list[str] = []
        self._load_caches()
        self._load_saved_models()

    def _load_caches(self) -> None:
        for r in self.conn.execute("SELECT field_type, token, freq FROM name_frequencies").fetchall():
            self._freq_cache[(r["field_type"], r["token"])] = float(r["freq"])

        # Cross-platform tournament bridge lookup (bidirectional)
        for r in self.conn.execute("SELECT pzbil_tournament_uid, cuescore_tournament_uid FROM tournament_links").fetchall():
            self._tourn_links_cache.setdefault(r["pzbil_tournament_uid"], set()).add(r["cuescore_tournament_uid"])
            self._tourn_links_cache.setdefault(r["cuescore_tournament_uid"], set()).add(r["pzbil_tournament_uid"])

    def _load_saved_models(self) -> None:
        weights_path = self.model_dir / "splink_em_weights.json"
        if weights_path.exists():
            try:
                self._em_weights = json.loads(weights_path.read_text(encoding="utf-8"))
            except Exception:
                self._em_weights = {}

        al_path = self.model_dir / "active_learning_clf.joblib"
        if al_path.exists():
            try:
                import joblib
                bundle = joblib.load(al_path)
                self._al_model = bundle.get("model")
                self._al_feature_names = bundle.get("feature_names", [])
            except Exception:
                self._al_model = None

    def get_opponents(self, uid: str) -> set[str]:
        if uid not in self._opponents_cache:
            rows = self.conn.execute(
                """
                SELECT account_b_uid AS opp FROM matches WHERE account_a_uid=?
                UNION
                SELECT account_a_uid AS opp FROM matches WHERE account_b_uid=?
                """,
                (uid, uid),
            ).fetchall()
            self._opponents_cache[uid] = {r["opp"] for r in rows}
        return self._opponents_cache[uid]

    def get_tournaments(self, uid: str) -> set[str]:
        if uid not in self._participations_cache:
            rows = self.conn.execute(
                "SELECT tournament_uid FROM participations WHERE account_uid=?",
                (uid,),
            ).fetchall()
            self._participations_cache[uid] = {r["tournament_uid"] for r in rows}
        return self._participations_cache[uid]

    def get_surname_freq(self, canon_last: str, norm_last: str) -> float:
        f1 = self._freq_cache.get(("canon_last", canon_last), 0.0)
        f2 = self._freq_cache.get(("norm_last", norm_last), 0.0)
        return max(f1, f2, 1e-5)

    def extract_features(self, a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
        # 1. Name similarities (original normalized + Slavic canonicalized + reversed order)
        nf_a, nl_a = a.get("norm_first") or "", a.get("norm_last") or ""
        nf_b, nl_b = b.get("norm_first") or "", b.get("norm_last") or ""
        cf_a, cl_a = a.get("canon_first") or "", a.get("canon_last") or ""
        cf_b, cl_b = b.get("canon_first") or "", b.get("canon_last") or ""
        fg_a, fg_b = a.get("first_name_group") or "", b.get("first_name_group") or ""

        norm_last_jw = JaroWinkler.similarity(nl_a, nl_b) if nl_a and nl_b else 0.0
        norm_first_jw = JaroWinkler.similarity(nf_a, nf_b) if nf_a and nf_b else 0.0
        canon_last_jw = JaroWinkler.similarity(cl_a, cl_b) if cl_a and cl_b else 0.0
        canon_first_jw = JaroWinkler.similarity(cf_a, cf_b) if cf_a and cf_b else 0.0
        canon_last_dl = DamerauLevenshtein.normalized_similarity(cl_a, cl_b) if cl_a and cl_b else 0.0
        canon_first_dl = DamerauLevenshtein.normalized_similarity(cf_a, cf_b) if cf_a and cf_b else 0.0
        first_group_eq = 1.0 if (fg_a and fg_b and fg_a == fg_b) else 0.0

        # Check reversed name ("Kowalski Jan" vs "Jan Kowalski")
        rev_last_jw = JaroWinkler.similarity(cl_a, cf_b) if cl_a and cf_b else 0.0
        rev_first_jw = JaroWinkler.similarity(cf_a, cl_b) if cf_a and cl_b else 0.0
        is_reversed = 1.0 if (rev_last_jw >= 0.92 and rev_first_jw >= 0.92 and (canon_last_jw < 0.8 or canon_first_jw < 0.8)) else 0.0
        if is_reversed:
            canon_last_jw = max(canon_last_jw, rev_last_jw)
            canon_first_jw = max(canon_first_jw, rev_first_jw)
            canon_last_dl = max(canon_last_dl, DamerauLevenshtein.normalized_similarity(cl_a, cf_b) if cl_a and cf_b else 0.0)
            canon_first_dl = max(canon_first_dl, DamerauLevenshtein.normalized_similarity(cf_a, cl_b) if cf_a and cl_b else 0.0)
            canon_last_ed = DamerauLevenshtein.distance(cl_a, cf_b) if (cl_a and cf_b) else 99
            canon_first_ed = DamerauLevenshtein.distance(cf_a, cl_b) if (cf_a and cl_b) else 99
        else:
            canon_last_ed = DamerauLevenshtein.distance(cl_a, cl_b) if (cl_a and cl_b) else 99
            canon_first_ed = DamerauLevenshtein.distance(cf_a, cf_b) if (cf_a and cf_b) else 99

        # Surname rarity (Term Frequency)
        surname_freq = max(self.get_surname_freq(cl_a, nl_a), self.get_surname_freq(cl_b, nl_b))
        # -log10(freq): ~4.0 for unique surname, ~2.0 for 1% ultra-common surname
        surname_rarity = min(4.5, max(1.0, -math.log10(max(surname_freq, 1e-5))))

        # 2. Cross-platform tournament bridge (PZBil <-> CueScore linked tournaments!)
        ta = self.get_tournaments(a["account_uid"])
        tb = self.get_tournaments(b["account_uid"])
        linked_tourn_hits = 0
        if a["source"] != b["source"] and ta and tb:
            for t in ta:
                mapped = self._tourn_links_cache.get(t)
                if mapped and (mapped & tb):
                    linked_tourn_hits += 1

        # 3. Geography: cities & Haversine distance
        cities_a: dict[str, int] = json.loads(a.get("cities_json") or "{}")
        cities_b: dict[str, int] = json.loads(b.get("cities_json") or "{}")
        if a.get("primary_city"):
            cities_a.setdefault(a["primary_city"], 1)
        if b.get("primary_city"):
            cities_b.setdefault(b["primary_city"], 1)

        shared_cities = set(cities_a.keys()) & set(cities_b.keys())
        city_cosine = _cosine_counter(cities_a, cities_b)
        has_both_cities = bool(cities_a and cities_b)

        geo_dist_km: float | None = None
        if (
            a.get("primary_lat") is not None
            and a.get("primary_lng") is not None
            and b.get("primary_lat") is not None
            and b.get("primary_lng") is not None
        ):
            geo_dist_km = round(
                haversine_km(float(a["primary_lat"]), float(a["primary_lng"]), float(b["primary_lat"]), float(b["primary_lng"])),
                1,
            )

        # 4. Club & Venue overlap
        clubs_a: list[str] = json.loads(a.get("clubs_json") or "[]")
        clubs_b: list[str] = json.loads(b.get("clubs_json") or "[]")
        club_sim = 0.0
        for ca in clubs_a:
            for cb in clubs_b:
                if ca and cb:
                    club_sim = max(club_sim, fuzz.token_set_ratio(ca, cb) / 100.0)

        venues_a: dict[str, int] = json.loads(a.get("venues_json") or "{}")
        venues_b: dict[str, int] = json.loads(b.get("venues_json") or "{}")
        shared_venues = len(set(venues_a.keys()) & set(venues_b.keys()))

        # 5. Opponent Social Graph
        opp_a = self.get_opponents(a["account_uid"])
        opp_b = self.get_opponents(b["account_uid"])
        shared_opponents = len(opp_a & opp_b)
        opp_jaccard = (shared_opponents / len(opp_a | opp_b)) if (opp_a and opp_b) else 0.0

        # 6. Sporting Fingerprint (branch cosine & Elo difference)
        br_a: dict[str, float] = json.loads(a.get("branches_json") or "{}")
        br_b: dict[str, float] = json.loads(b.get("branches_json") or "{}")
        has_both_branches = bool(br_a and br_b)
        branch_cos = _cosine_counter(br_a, br_b) if has_both_branches else -1.0

        elo_diff: float | None = None
        if a.get("elo_estimate") is not None and b.get("elo_estimate") is not None:
            if (a.get("matches_count") or 0) >= 5 and (b.get("matches_count") or 0) >= 5:
                elo_diff = round(abs(float(a["elo_estimate"]) - float(b["elo_estimate"])), 1)

        # 7. Verification / Duplicate signals
        same_source = 1.0 if a["source"] == b["source"] else 0.0
        badge_a, badge_b = a.get("badge") or "", b.get("badge") or ""
        claimed_unverified_pair = 1.0 if (
            same_source == 1.0 and a["source"] == "cuescore" and ({badge_a, badge_b} == {"claimed", "unverified"})
        ) else 0.0
        both_unverified = 1.0 if (
            same_source == 1.0 and a["source"] == "cuescore" and badge_a == "unverified" and badge_b == "unverified"
        ) else 0.0

        # Non-default avatar match
        avatar_match = 1.0 if (
            a.get("is_default_avatar") == 0
            and b.get("is_default_avatar") == 0
            and a.get("image_token")
            and a.get("image_token") == b.get("image_token")
        ) else 0.0

        # Gender conflict
        ga, gb = a.get("gender_hint") or "", b.get("gender_hint") or ""
        gender_conflict = 1.0 if (ga and gb and ga != gb) else 0.0

        return {
            "norm_last_jw": round(norm_last_jw, 4),
            "norm_first_jw": round(norm_first_jw, 4),
            "canon_last_jw": round(canon_last_jw, 4),
            "canon_first_jw": round(canon_first_jw, 4),
            "canon_last_dl": round(canon_last_dl, 4),
            "canon_first_dl": round(canon_first_dl, 4),
            "canon_last_ed": int(canon_last_ed),
            "canon_first_ed": int(canon_first_ed),
            "first_group_eq": first_group_eq,
            "is_reversed": is_reversed,
            "surname_freq": round(surname_freq, 6),
            "surname_rarity": round(surname_rarity, 3),
            "linked_tourn_hits": linked_tourn_hits,
            "shared_cities_count": len(shared_cities),
            "city_cosine": round(city_cosine, 4),
            "has_both_cities": int(has_both_cities),
            "geo_dist_km": geo_dist_km,
            "club_sim": round(club_sim, 4),
            "shared_venues": shared_venues,
            "shared_opponents": shared_opponents,
            "opp_jaccard": round(opp_jaccard, 4),
            "branch_cos": round(branch_cos, 4),
            "elo_diff": elo_diff,
            "same_source": same_source,
            "claimed_unverified_pair": claimed_unverified_pair,
            "both_unverified": both_unverified,
            "avatar_match": avatar_match,
            "gender_conflict": gender_conflict,
        }

    def score_pair(self, a: dict[str, Any], b: dict[str, Any]) -> PairScoreResult:
        """
        Compute Fellegi-Sunter log-odds + calibrated probability + transparent per-feature explanation.
        """
        f = self.extract_features(a, b)
        expl: list[dict[str, Any]] = []

        def add_weight(signal: str, weight: float, detail: str) -> float:
            expl.append({"signal": signal, "weight": round(weight, 3), "detail": detail})
            return weight

        # Prior log-odds (conservative prior: P_prior ≈ 0.0025 => log-odds ≈ -6.0)
        prior = float(self._em_weights.get("prior_log_odds", -6.0))
        log_odds = add_weight("prior", prior, "Bazowe prawdopodobieństwo a priori dla pary kandydatów")

        # 1. Surname comparison (Fellegi-Sunter tiered + TF rarity adjustment + strict edit-distance bounds)
        cl_jw = f["canon_last_jw"]
        cl_dl = f["canon_last_dl"]
        cl_ed = f["canon_last_ed"]
        nl_jw = f["norm_last_jw"]
        rarity_adj = (f["surname_rarity"] - 2.7) * 1.15  # +1.5 for rare surname, -1.0 for ultra-common

        if nl_jw >= 0.999:
            w = float(self._em_weights.get("last_exact", 4.8)) + rarity_adj
            log_odds += add_weight("surname", w, f"Identyczne nazwisko (rzadkość={f['surname_rarity']})")
        elif cl_jw >= 0.999 or cl_dl >= 0.999 or cl_ed == 0:
            w = float(self._em_weights.get("last_canon_exact", 4.3)) + rarity_adj
            log_odds += add_weight("surname", w, f"Zgodne po kanonizacji slawistycznej/cyrylicy (rzadkość={f['surname_rarity']})")
        elif cl_ed == 1 and cl_dl >= 0.82:
            w = float(self._em_weights.get("last_fuzzy_high", 2.0)) + rarity_adj * 0.5
            log_odds += add_weight("surname", w, f"Nazwisko różni się o 1 znak (DL={cl_dl:.2f}, ED={cl_ed})")
        elif cl_ed == 2 and cl_dl >= 0.84 and cl_jw >= 0.91:
            w = 0.4 + rarity_adj * 0.25
            log_odds += add_weight("surname", w, f"Zbliżone nazwisko (DL={cl_dl:.2f}, ED={cl_ed})")
        else:
            log_odds += add_weight("surname", -5.8, f"Rozbieżne nazwisko (JW={cl_jw:.2f}, DL={cl_dl:.2f}, ED={cl_ed})")

        # 2. First name comparison (supports Slavic variants & Cyrillic transliteration, shields against siblings)
        cf_jw = f["canon_first_jw"]
        cf_dl = f["canon_first_dl"]
        cf_ed = f["canon_first_ed"]
        nf_jw = f["norm_first_jw"]
        if nf_jw >= 0.999:
            log_odds += add_weight("firstname", float(self._em_weights.get("first_exact", 3.0)), "Identyczne imię")
        elif f["first_group_eq"] == 1.0:
            log_odds += add_weight(
                "firstname",
                float(self._em_weights.get("first_group", 2.8)),
                "Równoważny wariant imienia (np. cyrylica/spolszczenie/zdrobnienie)",
            )
        elif cf_ed == 0:
            log_odds += add_weight("firstname", float(self._em_weights.get("first_exact", 3.0)) - 0.1, "Zgodne imię po kanonizacji")
        elif cf_ed == 1 and cf_dl >= 0.80:
            log_odds += add_weight("firstname", float(self._em_weights.get("first_fuzzy_high", 1.8)), f"Imię różni się o 1 znak (DL={cf_dl:.2f})")
        elif cf_ed == 2 and cf_dl >= 0.85 and cf_jw >= 0.92:
            log_odds += add_weight("firstname", 0.5, f"Zbliżone imię (DL={cf_dl:.2f}, ED={cf_ed})")
        else:
            log_odds += add_weight("firstname", -4.6, f"Rozbieżne imię (JW={cf_jw:.2f}, DL={cf_dl:.2f}, ED={cf_ed})")

        if f["is_reversed"] == 1.0:
            log_odds += add_weight("reversed_order", -0.3, "Wykryto zamienioną kolejność imienia i nazwiska")

        # 3. Cross-platform linked tournament bridge (GOLD anchor!)
        if f["linked_tourn_hits"] > 0:
            w = min(6.5, 4.2 + 1.2 * (f["linked_tourn_hits"] - 1))
            log_odds += add_weight(
                "tournament_bridge",
                w,
                f"Wspólny turniej PZBil↔CueScore ({f['linked_tourn_hits']}x)",
            )

        # 4. Geographic proximity / city distribution
        has_context_confirmation = False
        if f["shared_cities_count"] > 0:
            w = 1.8 + 1.2 * f["city_cosine"]
            log_odds += add_weight("geography", w, f"Zgodne miasto aktywności/klubu (cos={f['city_cosine']:.2f})")
            has_context_confirmation = True
        elif f["geo_dist_km"] is not None:
            d = f["geo_dist_km"]
            if d <= 35.0:
                log_odds += add_weight("geography", 2.0, f"Ta sama aglomeracja ({d:.0f} km)")
                has_context_confirmation = True
            elif d <= 85.0:
                log_odds += add_weight("geography", 0.6, f"Bliski region ({d:.0f} km)")
                has_context_confirmation = True
            elif f["linked_tourn_hits"] > 0:
                # Players travel nationwide for Polish championships (MPA / MP / GP Polski) — do not penalize travel
                add_weight("geography", 0.0, f"Podróż na ogólnopolski turniej ({d:.0f} km — brak kary geo)")
            elif d >= 220.0:
                log_odds += add_weight("geography", -2.4, f"Odległe regiony bez wspólnych miast ({d:.0f} km)")
            elif d >= 140.0:
                log_odds += add_weight("geography", -1.2, f"Różne regiony ({d:.0f} km)")

        # 5. Club & Venue overlap
        if f["shared_venues"] > 0:
            w = min(3.8, 2.2 + 0.6 * (f["shared_venues"] - 1))
            log_odds += add_weight("venues", w, f"Wspólne kluby/lokale na CueScore ({f['shared_venues']})")
            has_context_confirmation = True
        if f["club_sim"] >= 0.78:
            log_odds += add_weight("club", 2.2, f"Zgodność nazwy klubu ({f['club_sim']:.2f})")
            has_context_confirmation = True

        # 6. Opponent Social Graph
        if f["shared_opponents"] > 0:
            w = min(4.5, 1.4 + 0.85 * math.log1p(f["shared_opponents"]) + 2.5 * f["opp_jaccard"])
            log_odds += add_weight(
                "opponent_graph",
                w,
                f"Wspólni przeciwnicy w grafie meczów ({f['shared_opponents']}, Jaccard={f['opp_jaccard']:.2f})",
            )
            has_context_confirmation = True

        # 7. Avatar match (non-default image)
        if f["avatar_match"] == 1.0:
            log_odds += add_weight("avatar", 3.5, "Identyczne zdjęcie profilowe (nie-domyślny avatar)")
            has_context_confirmation = True

        # 8. CueScore claimed + unverified duplicate asymmetry
        if f["claimed_unverified_pair"] == 1.0:
            log_odds += add_weight("badge_asymmetry", 1.1, "Para kont CueScore: zweryfikowane (claimed) + tymczasowe (unverified)")
        elif f["same_source"] == 1.0 and a["source"] == "cuescore" and not f["both_unverified"]:
            # Two separate CLAIMED accounts on CueScore are less likely to be duplicates than claimed+unverified
            log_odds += add_weight("both_claimed_penalty", -1.0, "Oba konta CueScore są zweryfikowane (claimed)")

        # 9. Sporting Fingerprint (branch & Elo)
        if f["branch_cos"] >= 0.0:
            if f["branch_cos"] >= 0.8:
                log_odds += add_weight("branch", 0.45, f"Zgodna odmiana gry (cos={f['branch_cos']:.2f})")
            elif f["branch_cos"] == 0.0:
                log_odds += add_weight("branch", -1.6, "Rozłączne odmiany gry (np. wyłącznie snooker vs pool)")

        if f["elo_diff"] is not None:
            if f["elo_diff"] <= 75.0:
                log_odds += add_weight("elo", 0.5, f"Zbliżony poziom sportowy Elo (Δ={f['elo_diff']:.0f})")
            elif f["elo_diff"] >= 260.0:
                log_odds += add_weight("elo", -1.4, f"Duża różnica poziomu sportowego Elo (Δ={f['elo_diff']:.0f})")

        # 10. Gender conflict
        if f["gender_conflict"] == 1.0:
            log_odds += add_weight("gender_conflict", -3.8, "Niezgodność płci (imię/kategoria)")

        bayes_prob = _sigmoid(log_odds)

        # Blend with Active Learning supervised classifier if trained
        final_prob = bayes_prob
        if self._al_model is not None and self._al_feature_names:
            try:
                vec = [float(f.get(k) if f.get(k) is not None else -1.0) for k in self._al_feature_names]
                al_prob = float(self._al_model.predict_proba([vec])[0][1])
                final_prob = 0.6 * bayes_prob + 0.4 * al_prob
                expl.append({"signal": "active_learning_ml", "weight": round(al_prob - bayes_prob, 3), "detail": f"Korekta modelu Active Learning (p_AL={al_prob:.3f})"})
            except Exception:
                pass

        # =====================================================================
        # RISK ASYMMETRY GUARDRAILS (Zero-False-Positive Defense-in-Depth)
        # =====================================================================
        capped = False
        strong_proof = f["linked_tourn_hits"] > 0 or f["shared_opponents"] >= 2 or f["avatar_match"] == 1.0

        # Guardrail A: Strict Surname Precision Shield
        # Never auto-merge distinct Polish surnames (ED >= 2 or DL < 0.86), e.g. Pawłowski vs Pałkowski.
        if cl_ed >= 2 or cl_dl < 0.86:
            cap = 0.84 if strong_proof else 0.72
            if final_prob > cap:
                final_prob = cap
                capped = True
                expl.append({
                    "signal": "surname_precision_shield",
                    "weight": -2.5,
                    "detail": f"Tarcza nazwisk: rozbieżność ED={cl_ed}, DL={cl_dl:.2f} -> blokada auto-scalania",
                })
        elif cl_ed == 1 and not strong_proof:
            # 1-char surname diff (e.g. Kraśnicka vs Krasicka or typo Fabiańczyk vs Fabijańczyk)
            # requires human review unless backed by linked tournament / >=2 shared opponents / avatar
            if final_prob >= THRESHOLDS.auto_merge_prob:
                final_prob = 0.90
                capped = True
                expl.append({
                    "signal": "surname_typo_review_shield",
                    "weight": -1.2,
                    "detail": f"Różnica 1 znaku w nazwisku (DL={cl_dl:.2f}) bez twardego mostu turniejowego -> do weryfikacji",
                })

        # Guardrail B: Sibling / Different First Name Shield
        # Blocks merging siblings in the same club (e.g. Maciej Czarnecki vs Marceli Czarnecki)
        if f["first_group_eq"] == 0.0 and (cf_ed >= 2 or cf_dl < 0.83):
            cap = 0.86 if f["linked_tourn_hits"] > 0 else 0.72
            if final_prob > cap:
                final_prob = cap
                capped = True
                expl.append({
                    "signal": "sibling_firstname_shield",
                    "weight": -2.5,
                    "detail": f"Tarcza rodzeństwa/imion: różne imiona (ED={cf_ed}, DL={cf_dl:.2f}) -> blokada auto-scalania",
                })

        # Guardrail C: Common Surname Homonym Shield
        # Never auto-merge common Polish surnames (e.g. Nowak, Kowalski) without ANY context confirmation
        is_common_surname = f["surname_freq"] >= THRESHOLDS.common_name_freq_threshold
        if is_common_surname and not has_context_confirmation and f["linked_tourn_hits"] == 0:
            if final_prob >= THRESHOLDS.auto_merge_prob:
                final_prob = 0.86
                capped = True
                expl.append({
                    "signal": "homonym_shield",
                    "weight": -1.5,
                    "detail": "Tarcza anty-homonimowa: popularne nazwisko bez potwierdzenia kontekstowego -> skierowano do weryfikacji",
                })

        # Guardrail D: Fuzzy Match Without Context Shield
        if (cl_jw < 0.99 or (cf_jw < 0.99 and f["first_group_eq"] == 0.0)) and not has_context_confirmation and f["linked_tourn_hits"] == 0:
            if final_prob >= THRESHOLDS.auto_merge_prob:
                final_prob = 0.88
                capped = True
                expl.append({
                    "signal": "fuzzy_context_shield",
                    "weight": -1.0,
                    "detail": "Ostrożność dla dopasowania rozmytego bez potwierdzenia kontekstowego -> skierowano do weryfikacji",
                })

        return PairScoreResult(
            match_prob=round(final_prob, 5),
            log_odds=round(log_odds, 4),
            features=f,
            explanation=expl,
            common_name_capped=capped,
        )


def train_splink_em_weights(conn: sqlite3.Connection, model_dir: Path | None = None) -> dict[str, Any]:
    """
    Use Splink (DuckDB backend) Fellegi-Sunter EM on the live Polish players table
    to empirically calibrate m/u match weights and save them for the real-time scorer.
    """
    import duckdb
    import pandas as pd
    import splink.comparison_library as cl
    from splink import Linker, SettingsCreator, block_on
    try:
        from splink.backends.duckdb import DuckDBAPI
    except ImportError:
        from splink import DuckDBAPI

    df = pd.read_sql_query(
        """
        SELECT
            account_uid AS unique_id,
            source,
            canon_first,
            canon_last,
            first_name_group,
            primary_city,
            primary_club,
            gender_hint
        FROM source_accounts
        WHERE length(canon_last) > 0
        """,
        conn,
    )
    if len(df) < 50:
        return {"status": "skipped", "reason": f"Za mało rekordów do estymacji EM Splink ({len(df)} < 50)"}

    settings = SettingsCreator(
        link_type="dedupe_only",
        blocking_rules_to_generate_predictions=[
            block_on("canon_last"),
            block_on("first_name_group", "primary_city"),
        ],
        comparisons=[
            cl.JaroWinklerAtThresholds("canon_last", [0.92, 0.85]).configure(term_frequency_adjustments=True),
            cl.JaroWinklerAtThresholds("canon_first", [0.92, 0.85]),
            cl.ExactMatch("first_name_group"),
            cl.ExactMatch("primary_city").configure(term_frequency_adjustments=True),
            cl.ExactMatch("gender_hint"),
        ],
        retain_intermediate_calculation_columns=False,
    )

    db_api = DuckDBAPI(duckdb.connect(":memory:"))
    if hasattr(db_api, "register"):
        sdf = db_api.register(df)
        linker = Linker(sdf, settings)
    else:
        linker = Linker(df, settings, db_api=db_api)
    linker.training.estimate_u_using_random_sampling(max_pairs=250_000)
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(block_on("canon_last"))
    except Exception:
        pass
    try:
        linker.training.estimate_parameters_using_expectation_maximisation(block_on("first_name_group", "primary_city"))
    except Exception:
        pass

    model_dict = linker.misc.save_model_to_json()
    prior_prob = float(model_dict.get("probability_two_random_records_match", 0.0025))
    prior_prob = min(0.05, max(1e-5, prior_prob))
    prior_lo = math.log(prior_prob / (1.0 - prior_prob))

    calibrated: dict[str, float] = {"prior_log_odds": round(max(-6.2, min(-5.2, prior_lo)), 4)}
    for comp in model_dict.get("comparisons", []):
        cname = comp.get("output_column_name", "")
        levels = comp.get("comparison_levels", [])
        if cname == "canon_last" and len(levels) >= 3:
            for lv in levels:
                m = lv.get("m_probability")
                u = lv.get("u_probability")
                lbl = (lv.get("label_for_charts") or "").lower()
                if m and u and u > 0 and m > 0:
                    bf = math.log(m / u)
                    if "exact" in lbl:
                        calibrated["last_exact"] = round(min(6.2, max(4.2, bf)), 4)
                        calibrated["last_canon_exact"] = round(min(5.6, max(3.8, bf * 0.92)), 4)
                    elif "0.92" in lbl:
                        calibrated["last_fuzzy_high"] = round(min(2.6, max(1.2, bf * 0.65)), 4)
        elif cname == "canon_first" and len(levels) >= 2:
            for lv in levels:
                m = lv.get("m_probability")
                u = lv.get("u_probability")
                lbl = (lv.get("label_for_charts") or "").lower()
                if m and u and u > 0 and m > 0 and "exact" in lbl:
                    bf = math.log(m / u)
                    calibrated["first_exact"] = round(min(3.4, max(2.4, bf)), 4)

    out_dir = model_dir or DEFAULT_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "splink_em_weights.json").write_text(json.dumps(calibrated, indent=2), encoding="utf-8")
    (out_dir / "splink_full_model.json").write_text(json.dumps(model_dict, indent=2), encoding="utf-8")
    return {"status": "ok", "records_used": len(df), "calibrated_weights": calibrated}


def train_active_learning_model(conn: sqlite3.Connection, model_dir: Path | None = None) -> dict[str, Any]:
    """
    Train a calibrated LogisticRegression Active Learning model from human-reviewed pairs
    in `ml_training_labels` (requires >= 12 labels with both positive and negative examples).
    """
    rows = conn.execute("SELECT label, features_json FROM ml_training_labels").fetchall()
    if len(rows) < 12:
        return {"status": "skipped", "reason": f"Za mało etykiet Active Learning ({len(rows)}/12)"}

    feature_names = [
        "norm_last_jw", "norm_first_jw", "canon_last_jw", "canon_first_jw",
        "canon_last_dl", "canon_first_dl", "canon_last_ed", "canon_first_ed",
        "first_group_eq", "is_reversed",
        "surname_rarity", "linked_tourn_hits", "shared_cities_count", "city_cosine",
        "club_sim", "shared_venues", "shared_opponents", "opp_jaccard",
        "branch_cos", "claimed_unverified_pair", "avatar_match", "gender_conflict",
    ]
    X, y = [], []
    for r in rows:
        fd = json.loads(r["features_json"])
        X.append([float(fd.get(k) if fd.get(k) is not None else -1.0) for k in feature_names])
        y.append(int(r["label"]))

    if len(set(y)) < 2:
        return {"status": "skipped", "reason": "Potrzebne są zarówno przykłady pozytywne (scal), jak i negatywne (rozdziel)"}

    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"))
    clf.fit(X, y)

    out_dir = model_dir or DEFAULT_MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": clf, "feature_names": feature_names}, out_dir / "active_learning_clf.joblib")
    return {"status": "ok", "labels_used": len(y), "positives": sum(y), "negatives": len(y) - sum(y)}

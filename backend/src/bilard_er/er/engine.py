from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from bilard_er.config import THRESHOLDS
from bilard_er.db.repository import Repository, ordered_pair, utc_now
from bilard_er.er.clustering import PositiveEdge, constrained_graph_clustering
from bilard_er.er.constraints import check_pair_constraints, mine_auto_cannot_links
from bilard_er.er.scorer import HybridEntityScorer
from bilard_er.er.survivorship import upsert_golden_cluster
from bilard_er.features.builder import rebuild_account_features
from bilard_er.features.tournament_matcher import match_cross_platform_tournaments
from bilard_er.normalization.names import is_non_individual_name


class EntityResolutionEngine:
    """
    Unified Entity Resolution engine supporting BOTH:
      1. Batch resolution (`resolve_all_batch`): full blocking, constraint mining, scoring,
         constrained graph clustering, Golden Record build, and review queue population.
      2. Real-time live incremental resolution (`resolve_account_live`): O(1) blocking lookup
         triggered immediately as new records stream in from CueScore / PZBil APIs!
      3. Human-in-the-loop feedback (`apply_human_decision`): immediate merge/split + Active Learning label.
    """

    def __init__(self, conn: sqlite3.Connection, model_dir: Path | None = None):
        self.conn = conn
        self.repo = Repository(conn)
        self.model_dir = model_dir

    # ------------------------------------------------------------------
    # 1. Batch Entity Resolution (initial build & periodic full refresh)
    # ------------------------------------------------------------------
    def resolve_all_batch(self, rebuild_features: bool = True) -> dict[str, Any]:
        purged = self.purge_non_individual_accounts()
        t_links = match_cross_platform_tournaments(self.conn)
        feat_stats = rebuild_account_features(self.conn, only_dirty=not rebuild_features) if rebuild_features else {"accounts_updated": 0}
        cl_mined = mine_auto_cannot_links(self.conn)

        # Load all source accounts
        accounts_map = {
            r["account_uid"]: dict(r)
            for r in self.conn.execute("SELECT * FROM source_accounts").fetchall()
        }
        all_uids = list(accounts_map.keys())
        if not all_uids:
            return {"status": "empty"}

        # Load all persisted constraints
        cannot_link_pairs: dict[tuple[str, str], str] = {}
        must_link_edges: list[PositiveEdge] = []
        for r in self.conn.execute(
            "SELECT account_uid_a, account_uid_b, constraint_type, reason, source FROM pairwise_constraints"
        ).fetchall():
            pair = (r["account_uid_a"], r["account_uid_b"])
            if r["constraint_type"] == "CANNOT_LINK":
                cannot_link_pairs[pair] = r["reason"]
            elif r["constraint_type"] == "MUST_LINK":
                must_link_edges.append(PositiveEdge(pair[0], pair[1], 1.0, "human_approved"))

        # Retrieve candidate pairs from multi-pass blocking index
        cand_rows = self.conn.execute(
            """
            WITH valid_blocks AS (
                SELECT block_type, block_key
                FROM blocking_index
                GROUP BY block_type, block_key
                HAVING COUNT(*) BETWEEN 2 AND 350
            )
            SELECT DISTINCT b1.account_uid AS a, b2.account_uid AS b
            FROM blocking_index b1
            JOIN valid_blocks vb
              ON b1.block_type = vb.block_type AND b1.block_key = vb.block_key
            JOIN blocking_index b2
              ON b1.block_type = b2.block_type
             AND b1.block_key = b2.block_key
             AND b1.account_uid < b2.account_uid
            """
        ).fetchall()

        scorer = HybridEntityScorer(self.conn, model_dir=self.model_dir)
        positive_edges: list[PositiveEdge] = list(must_link_edges)
        review_candidates = 0
        auto_edges = 0
        blocked_by_constraint = 0
        now = utc_now()

        # Clear stale pending & transitive auto-resolved items (keep explicit human decisions!)
        self.conn.execute(
            "DELETE FROM review_queue WHERE status IN ('pending', 'auto_resolved_conflict', 'auto_resolved_merged', 'auto_resolved_duplicate')"
        )

        for cr in cand_rows:
            uid_a, uid_b = cr["a"], cr["b"]
            acc_a = accounts_map.get(uid_a)
            acc_b = accounts_map.get(uid_b)
            if not acc_a or not acc_b:
                continue

            # Hard constraint check first
            violation = check_pair_constraints(self.conn, acc_a, acc_b)
            if violation:
                if violation.constraint_type == "CANNOT_LINK":
                    cannot_link_pairs[(uid_a, uid_b)] = violation.reason
                    if violation.source != "human":
                        a_ord, b_ord = ordered_pair(uid_a, uid_b)
                        self.conn.execute(
                            """
                            INSERT OR IGNORE INTO pairwise_constraints
                            (account_uid_a, account_uid_b, constraint_type, reason, source, created_at)
                            VALUES (?, ?, 'CANNOT_LINK', ?, ?, ?)
                            """,
                            (a_ord, b_ord, violation.reason, violation.source, now),
                        )
                    blocked_by_constraint += 1
                    continue
                elif violation.constraint_type == "MUST_LINK":
                    positive_edges.append(PositiveEdge(uid_a, uid_b, 1.0, "human_approved"))
                    continue

            res = scorer.score_pair(acc_a, acc_b)
            if res.match_prob >= THRESHOLDS.auto_merge_prob:
                method = "tournament_bridge" if res.features.get("linked_tourn_hits", 0) > 0 else "auto_ml"
                positive_edges.append(PositiveEdge(uid_a, uid_b, res.match_prob, method))
                auto_edges += 1
            elif res.match_prob >= THRESHOLDS.review_queue_prob:
                self._enqueue_review(uid_a, uid_b, res, now)
                review_candidates += 1

        # Constrained Graph Clustering (conflict-safe!)
        clus = constrained_graph_clustering(all_uids, positive_edges, cannot_link_pairs)

        # Rebuild Gold tables cleanly inside transaction
        self.conn.execute("DELETE FROM identity_links")
        self.conn.execute("DELETE FROM golden_players")

        # Map confidence per account from best incident edge
        best_conf: dict[str, tuple[float, str]] = {}
        for e in positive_edges:
            for u in (e.uid_a, e.uid_b):
                prev = best_conf.get(u)
                if prev is None or e.weight > prev[0]:
                    best_conf[u] = (e.weight, e.method)

        for cluster in clus.clusters:
            upsert_golden_cluster(self.conn, cluster, confidence_map=best_conf)

        # Transitive closure pruning: if 1==2 != 3==4, close (1,3), (1,4), (2,4) as conflict,
        # close already-merged pairs, and collapse N*M duplicate cards between the same cluster pair to 1!
        pruned = self.prune_review_queue(extra_cannot_links=set(cannot_link_pairs.keys()))
        remaining_pending = int(
            self.conn.execute("SELECT COUNT(*) FROM review_queue WHERE status='pending'").fetchone()[0]
        )

        self.repo.log_audit(
            "batch_resolve",
            "",
            {
                "accounts": len(all_uids),
                "candidate_pairs": len(cand_rows),
                "auto_edges": auto_edges,
                "golden_players": len(clus.clusters),
                "blocked_transitive_merges": len(clus.blocked_merges),
                "review_queued": remaining_pending,
                "review_pruned_conflicts": pruned["auto_closed_conflicts"],
                "review_pruned_merged": pruned["auto_closed_merged"],
                "review_pruned_duplicates": pruned["auto_closed_duplicates"],
            },
        )
        self.conn.commit()
        return {
            "purged_non_individual": purged["purged_accounts"],
            "tournament_links": t_links,
            "features": feat_stats,
            "cannot_links_mined": cl_mined,
            "candidate_pairs_scored": len(cand_rows),
            "blocked_by_hard_constraint": blocked_by_constraint,
            "auto_merge_edges": auto_edges,
            "blocked_transitive_merges": len(clus.blocked_merges),
            "review_queue_added": remaining_pending,
            "review_pruned_conflicts": pruned["auto_closed_conflicts"],
            "review_pruned_merged": pruned["auto_closed_merged"],
            "review_pruned_duplicates": pruned["auto_closed_duplicates"],
            "golden_players": len(clus.clusters),
            "merged_multi_account_clusters": sum(1 for c in clus.clusters if len(c) > 1),
        }

    # ------------------------------------------------------------------
    # 2. Real-Time Incremental Resolution (as new records arrive from API)
    # ------------------------------------------------------------------
    def resolve_account_live(self, account_uid: str) -> dict[str, Any]:
        """
        Incrementally resolve a newly ingested or updated source account in real time:
          - O(1) candidate lookup via `blocking_index`
          - Hard CANNOT_LINK check against every member of candidate golden clusters
          - Auto-attach / safe cluster merge if P >= auto_merge_prob
          - Enqueue to `review_queue` if P in [review_queue_prob, auto_merge_prob)
          - Otherwise create/keep standalone Golden Player
        """
        acc_row = self.conn.execute("SELECT * FROM source_accounts WHERE account_uid=?", (account_uid,)).fetchone()
        if not acc_row:
            return {"status": "not_found", "account_uid": account_uid}
        acc = dict(acc_row)

        cand_uids = self.repo.get_candidates_for_account(account_uid, max_candidates=60)
        scorer = HybridEntityScorer(self.conn, model_dir=self.model_dir)
        now = utc_now()

        best_auto_matches: list[tuple[str, float, str]] = []  # (cand_uid, prob, method)
        queued = 0

        for cuid in cand_uids:
            crow = self.conn.execute("SELECT * FROM source_accounts WHERE account_uid=?", (cuid,)).fetchone()
            if not crow:
                continue
            cand = dict(crow)

            violation = check_pair_constraints(self.conn, acc, cand)
            if violation:
                if violation.constraint_type == "CANNOT_LINK":
                    self.repo.add_constraint(account_uid, cuid, "CANNOT_LINK", violation.reason, violation.source)
                    continue
                elif violation.constraint_type == "MUST_LINK":
                    best_auto_matches.append((cuid, 1.0, "human_approved"))
                    continue

            res = scorer.score_pair(acc, cand)
            if res.match_prob >= THRESHOLDS.auto_merge_prob:
                method = "tournament_bridge" if res.features.get("linked_tourn_hits", 0) > 0 else "auto_ml"
                best_auto_matches.append((cuid, res.match_prob, method))
            elif res.match_prob >= THRESHOLDS.review_queue_prob:
                self._enqueue_review(account_uid, cuid, res, now)
                queued += 1

        # Current golden_id of account (if already linked)
        cur_link = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (account_uid,)).fetchone()
        cur_gid = cur_link["golden_id"] if cur_link else None

        if not best_auto_matches:
            if not cur_gid:
                gid = upsert_golden_cluster(self.conn, {account_uid})
                self.repo.log_audit("live_create_golden", gid, {"account_uid": account_uid, "queued": queued})
            else:
                gid = cur_gid
                members = self._get_cluster_members(gid)
                upsert_golden_cluster(self.conn, members, golden_id=gid)
            self.prune_review_queue()
            self.conn.commit()
            return {"action": "standalone", "golden_id": gid, "review_queued": queued}

        # Sort by highest confidence and pick best compatible existing golden cluster
        best_auto_matches.sort(key=lambda x: x[1], reverse=True)
        for cuid, prob, method in best_auto_matches:
            t_link = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (cuid,)).fetchone()
            if not t_link:
                continue
            target_gid = t_link["golden_id"]
            if target_gid == cur_gid:
                members = self._get_cluster_members(target_gid)
                upsert_golden_cluster(self.conn, members, golden_id=target_gid)
                self.prune_review_queue()
                self.conn.commit()
                return {"action": "refreshed", "golden_id": target_gid, "review_queued": queued}

            # Verify no CANNOT_LINK against ANY member of target cluster (and current cluster if merging!)
            my_members = self._get_cluster_members(cur_gid) if cur_gid else {account_uid}
            target_members = self._get_cluster_members(target_gid)
            if self._clusters_have_conflict(my_members, target_members):
                continue

            merged_members = my_members | target_members
            upsert_golden_cluster(
                self.conn,
                merged_members,
                golden_id=target_gid,
                confidence_map={account_uid: (prob, method)},
            )
            if cur_gid and cur_gid != target_gid:
                self.conn.execute("DELETE FROM golden_players WHERE golden_id=?", (cur_gid,))
            self.repo.log_audit(
                "live_merge",
                target_gid,
                {"account_uid": account_uid, "matched_with": cuid, "prob": prob, "method": method},
            )
            self.prune_review_queue()
            self.conn.commit()
            return {"action": "merged", "golden_id": target_gid, "matched_with": cuid, "prob": prob, "review_queued": queued}

        # All auto candidates conflicted at cluster level -> stay standalone
        gid = cur_gid or upsert_golden_cluster(self.conn, {account_uid})
        self.prune_review_queue()
        self.conn.commit()
        return {"action": "standalone_after_conflict", "golden_id": gid, "review_queued": queued}

    # ------------------------------------------------------------------
    # 3. Human-in-the-Loop Decision + Active Learning Label
    # ------------------------------------------------------------------
    def apply_human_decision(
        self,
        review_id: int,
        decision: str,  # 'approved_merge' | 'rejected_split' | 'skipped'
        reviewer: str = "web_user",
    ) -> dict[str, Any]:
        row = self.conn.execute("SELECT * FROM review_queue WHERE id=?", (review_id,)).fetchone()
        if not row:
            raise ValueError(f"Review item {review_id} not found")

        uid_a, uid_b = ordered_pair(row["account_uid_a"], row["account_uid_b"])
        now = utc_now()

        if decision == "approved_merge":
            # Guard against merging two clusters that have an indirect CANNOT_LINK between other members
            la = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (uid_a,)).fetchone()
            lb = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (uid_b,)).fetchone()
            members_a = self._get_cluster_members(la["golden_id"]) if la else {uid_a}
            members_b = self._get_cluster_members(lb["golden_id"]) if lb else {uid_b}
            if members_a != members_b and self._clusters_have_conflict(members_a, members_b, ignore_pair=(uid_a, uid_b)):
                raise RuntimeError(
                    "Konflikt przechodni CANNOT-LINK: inne konta w tych klastrach zostały wcześniej wykluczone jako różne osoby. "
                    "Jeśli to błąd wcześniejszego scalenia, najpierw użyj przycisku 'Rozdziel' w Złotej Bazie Graczy."
                )

            self.conn.execute(
                "UPDATE review_queue SET status=?, decided_by=?, decided_at=? WHERE id=?",
                (decision, reviewer, now, review_id),
            )
            # Persist human MUST_LINK + positive Active Learning training label
            self.conn.execute(
                "DELETE FROM pairwise_constraints WHERE account_uid_a=? AND account_uid_b=? AND constraint_type='CANNOT_LINK'",
                (uid_a, uid_b),
            )
            self.repo.add_constraint(uid_a, uid_b, "MUST_LINK", f"Zatwierdzone ręcznie ({reviewer})", "human")
            self.conn.execute(
                """
                INSERT OR REPLACE INTO ml_training_labels(account_uid_a, account_uid_b, label, source, features_json, created_at)
                VALUES (?, ?, 1, 'human', ?, ?)
                """,
                (uid_a, uid_b, row["features_json"], now),
            )
            # Merge their two golden clusters immediately!
            gid = self._merge_two_accounts_now(uid_a, uid_b, method="human_approved")
            # Propagate transitive equivalence & cluster-level CANNOT_LINK across pending review queue
            pruned = self.prune_review_queue()
            self.repo.log_audit(
                "human_merge",
                gid,
                {"uid_a": uid_a, "uid_b": uid_b, "reviewer": reviewer, **pruned},
            )
            self.conn.commit()
            return {"status": "merged", "golden_id": gid, "uid_a": uid_a, "uid_b": uid_b, **pruned}

        elif decision == "rejected_split":
            self.conn.execute(
                "UPDATE review_queue SET status=?, decided_by=?, decided_at=? WHERE id=?",
                (decision, reviewer, now, review_id),
            )
            # Persist human CANNOT_LINK + negative Active Learning training label
            self.conn.execute(
                "DELETE FROM pairwise_constraints WHERE account_uid_a=? AND account_uid_b=? AND constraint_type='MUST_LINK'",
                (uid_a, uid_b),
            )
            self.repo.add_constraint(uid_a, uid_b, "CANNOT_LINK", f"Odrzucone ręcznie jako różne osoby ({reviewer})", "human")
            self.conn.execute(
                """
                INSERT OR REPLACE INTO ml_training_labels(account_uid_a, account_uid_b, label, source, features_json, created_at)
                VALUES (?, ?, 0, 'human', ?, ?)
                """,
                (uid_a, uid_b, row["features_json"], now),
            )
            # If they happened to be in the same golden cluster, split them cleanly!
            self._split_if_same_cluster(uid_a, uid_b)
            # Propagate transitive cluster-level CANNOT_LINK (1==2 != 3==4 => close 1!=3, 1!=4, 2!=4)
            pruned = self.prune_review_queue()
            self.repo.log_audit(
                "human_reject",
                "",
                {"uid_a": uid_a, "uid_b": uid_b, "reviewer": reviewer, **pruned},
            )
            self.conn.commit()
            return {"status": "rejected_and_blocked", "uid_a": uid_a, "uid_b": uid_b, **pruned}

        self.conn.execute(
            "UPDATE review_queue SET status=?, decided_by=?, decided_at=? WHERE id=?",
            (decision, reviewer, now, review_id),
        )
        self.conn.commit()
        return {"status": "skipped", "review_id": review_id}

    def manual_split_account(self, account_uid: str, reviewer: str = "web_user") -> dict[str, Any]:
        """Detach a wrongly merged account from its golden cluster and add CANNOT_LINK to remaining members."""
        link = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (account_uid,)).fetchone()
        if not link:
            raise ValueError(f"Account {account_uid} not linked")
        old_gid = link["golden_id"]
        members = self._get_cluster_members(old_gid)
        if len(members) <= 1:
            return {"status": "already_singleton", "golden_id": old_gid}

        remaining = members - {account_uid}
        for other in remaining:
            a, b = ordered_pair(account_uid, other)
            self.conn.execute(
                "DELETE FROM pairwise_constraints WHERE account_uid_a=? AND account_uid_b=? AND constraint_type='MUST_LINK'",
                (a, b),
            )
            self.repo.add_constraint(account_uid, other, "CANNOT_LINK", f"Ręczne rozdzielenie ({reviewer})", "human")

        upsert_golden_cluster(self.conn, remaining, golden_id=old_gid)
        new_gid = upsert_golden_cluster(self.conn, {account_uid})
        # Reopen transitively closed items touching the detached account so it can be cleanly re-evaluated
        self.conn.execute(
            """
            UPDATE review_queue
            SET status='pending', decided_by='', decided_at=''
            WHERE status IN ('auto_resolved_conflict', 'auto_resolved_duplicate')
              AND (account_uid_a=? OR account_uid_b=?)
            """,
            (account_uid, account_uid),
        )
        pruned = self.prune_review_queue()
        self.repo.log_audit("manual_split", new_gid, {"detached": account_uid, "from_golden_id": old_gid, **pruned})
        self.conn.commit()
        return {"status": "split", "old_golden_id": old_gid, "new_golden_id": new_gid, **pruned}

    # ------------------------------------------------------------------
    # Transitive Cluster Closure for Review Queue (1==2 != 3==4)
    # ------------------------------------------------------------------
    def prune_review_queue(
        self,
        extra_cannot_links: set[tuple[str, str]] | None = None,
    ) -> dict[str, int]:
        """
        Enforce equivalence + negation transitivity AND cluster-pair deduplication on pending `review_queue` items:
          1. Same cluster (`cluster(a) == cluster(b)`): already merged -> close as 'auto_resolved_merged'.
          2. Conflicting clusters: if ANY member of cluster(a) has CANNOT_LINK (or different birth_year / license_no)
             with ANY member of cluster(b) -> e.g. 1 == 2 != 3 == 4 implies 1 != 3, 1 != 4, 2 != 4
             -> close as 'auto_resolved_conflict'.
          3. Cluster-pair deduplication: if multiple pending pairs connect the EXACT SAME two clusters
             (e.g. 1 == 2 and both (1, 3) and (2, 3) are pending) -> keep ONLY the highest-probability card
             as 'pending' and close redundant cards as 'auto_resolved_duplicate'.
        """
        pending = self.conn.execute(
            "SELECT id, account_uid_a, account_uid_b, match_prob FROM review_queue WHERE status='pending' ORDER BY match_prob DESC, id ASC"
        ).fetchall()
        if not pending:
            return {"auto_closed_conflicts": 0, "auto_closed_merged": 0, "auto_closed_duplicates": 0}

        # Map every account_uid -> golden_id (fallback to singleton account_uid if unlinked)
        uid_to_gid: dict[str, str] = {
            r["account_uid"]: r["golden_id"]
            for r in self.conn.execute("SELECT account_uid, golden_id FROM identity_links").fetchall()
        }

        def gid_of(uid: str) -> str:
            return uid_to_gid.get(uid, f"__singleton__:{uid}")

        # Lift all CANNOT_LINK edges to cluster-pair level: (gid1, gid2)
        cluster_conflicts: set[tuple[str, str]] = set()
        for r in self.conn.execute(
            "SELECT account_uid_a, account_uid_b FROM pairwise_constraints WHERE constraint_type='CANNOT_LINK'"
        ).fetchall():
            ga = gid_of(r["account_uid_a"])
            gb = gid_of(r["account_uid_b"])
            if ga != gb:
                cluster_conflicts.add(ordered_pair(ga, gb))

        if extra_cannot_links:
            for u, v in extra_cannot_links:
                ga, gb = gid_of(u), gid_of(v)
                if ga != gb:
                    cluster_conflicts.add(ordered_pair(ga, gb))

        # Also collect intrinsic hard identifiers per cluster (birth_year & license_no)
        # so cluster-level conflicts are caught even before a full batch re-mine!
        cluster_birth_years: dict[str, set[int]] = {}
        cluster_licenses: dict[str, set[str]] = {}
        for r in self.conn.execute(
            "SELECT account_uid, birth_year, license_no FROM source_accounts WHERE birth_year IS NOT NULL OR length(license_no) > 0"
        ).fetchall():
            g = gid_of(r["account_uid"])
            if r["birth_year"] is not None:
                cluster_birth_years.setdefault(g, set()).add(int(r["birth_year"]))
            if r["license_no"]:
                cluster_licenses.setdefault(g, set()).add(str(r["license_no"]).strip())

        def has_intrinsic_conflict(ga: str, gb: str) -> bool:
            by_a = cluster_birth_years.get(ga)
            by_b = cluster_birth_years.get(gb)
            if by_a and by_b and by_a.isdisjoint(by_b):
                return True
            lic_a = cluster_licenses.get(ga)
            lic_b = cluster_licenses.get(gb)
            if lic_a and lic_b and lic_a.isdisjoint(lic_b):
                return True
            return False

        now = utc_now()
        closed_conflicts = 0
        closed_merged = 0
        closed_duplicates = 0
        seen_cluster_pairs: set[tuple[str, str]] = set()

        for r in pending:
            ga = gid_of(r["account_uid_a"])
            gb = gid_of(r["account_uid_b"])
            if ga == gb:
                self.conn.execute(
                    "UPDATE review_queue SET status='auto_resolved_merged', decided_by='transitive_closure', decided_at=? WHERE id=?",
                    (now, r["id"]),
                )
                closed_merged += 1
                continue

            cpair = ordered_pair(ga, gb)
            if cpair in cluster_conflicts or has_intrinsic_conflict(ga, gb):
                self.conn.execute(
                    "UPDATE review_queue SET status='auto_resolved_conflict', decided_by='transitive_closure', decided_at=? WHERE id=?",
                    (now, r["id"]),
                )
                closed_conflicts += 1
                continue

            if cpair in seen_cluster_pairs:
                self.conn.execute(
                    "UPDATE review_queue SET status='auto_resolved_duplicate', decided_by='transitive_closure', decided_at=? WHERE id=?",
                    (now, r["id"]),
                )
                closed_duplicates += 1
            else:
                seen_cluster_pairs.add(cpair)

        return {
            "auto_closed_conflicts": closed_conflicts,
            "auto_closed_merged": closed_merged,
            "auto_closed_duplicates": closed_duplicates,
        }

    def purge_non_individual_accounts(self) -> dict[str, int]:
        """
        Remove non-individual accounts (doubles pairs like 'Paweł Ostrowski/ Piotr Wójcik',
        club-team entries like '- UKS 13 Joker -', and placeholders like 'Wolny Los')
        along with their review items, constraints, labels, and orphaned golden players.
        """
        rows = self.conn.execute("SELECT account_uid, full_name FROM source_accounts").fetchall()
        bad_uids = [r["account_uid"] for r in rows if is_non_individual_name(r["full_name"])]
        if not bad_uids:
            return {"purged_accounts": 0, "updated_golden": 0, "deleted_golden": 0}

        affected_gids: set[str] = set()
        for uid in bad_uids:
            link = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (uid,)).fetchone()
            if link:
                affected_gids.add(link["golden_id"])
            self.conn.execute(
                "DELETE FROM review_queue WHERE account_uid_a=? OR account_uid_b=?", (uid, uid)
            )
            self.conn.execute(
                "DELETE FROM pairwise_constraints WHERE account_uid_a=? OR account_uid_b=?", (uid, uid)
            )
            self.conn.execute(
                "DELETE FROM ml_training_labels WHERE account_uid_a=? OR account_uid_b=?", (uid, uid)
            )
            # Cascades to blocking_index, participations, matches, identity_links
            self.conn.execute("DELETE FROM source_accounts WHERE account_uid=?", (uid,))

        deleted_golden = 0
        updated_golden = 0
        for gid in affected_gids:
            rem = self._get_cluster_members(gid)
            if not rem:
                self.conn.execute("DELETE FROM golden_players WHERE golden_id=?", (gid,))
                deleted_golden += 1
            else:
                upsert_golden_cluster(self.conn, rem, golden_id=gid)
                updated_golden += 1

        return {
            "purged_accounts": len(bad_uids),
            "updated_golden": updated_golden,
            "deleted_golden": deleted_golden,
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _enqueue_review(self, uid_a: str, uid_b: str, res: Any, now: str) -> None:
        a, b = ordered_pair(uid_a, uid_b)
        existing = self.conn.execute(
            "SELECT status FROM review_queue WHERE account_uid_a=? AND account_uid_b=?", (a, b)
        ).fetchone()
        if existing and existing["status"] in ("approved_merge", "rejected_split", "skipped"):
            return
        self.conn.execute(
            """
            INSERT INTO review_queue (
                account_uid_a, account_uid_b, match_prob, bayes_log_odds,
                features_json, explanation_json, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
            ON CONFLICT(account_uid_a, account_uid_b) DO UPDATE SET
                match_prob=excluded.match_prob,
                bayes_log_odds=excluded.bayes_log_odds,
                features_json=excluded.features_json,
                explanation_json=excluded.explanation_json,
                status='pending',
                decided_by='',
                decided_at=''
            """,
            (
                a, b, res.match_prob, res.log_odds,
                json.dumps(res.features, ensure_ascii=False),
                json.dumps(res.explanation, ensure_ascii=False),
                now,
            ),
        )

    def _get_cluster_members(self, golden_id: str) -> set[str]:
        rows = self.conn.execute(
            "SELECT account_uid FROM identity_links WHERE golden_id=?", (golden_id,)
        ).fetchall()
        return {r["account_uid"] for r in rows}

    def _clusters_have_conflict(
        self,
        set_a: set[str],
        set_b: set[str],
        ignore_pair: tuple[str, str] | None = None,
    ) -> bool:
        ignored = ordered_pair(ignore_pair[0], ignore_pair[1]) if ignore_pair else None
        for u in set_a:
            for v in set_b:
                if u == v:
                    continue
                a, b = ordered_pair(u, v)
                if ignored and (a, b) == ignored:
                    continue
                row = self.conn.execute(
                    "SELECT 1 FROM pairwise_constraints WHERE account_uid_a=? AND account_uid_b=? AND constraint_type='CANNOT_LINK'",
                    (a, b),
                ).fetchone()
                if row:
                    return True

        # Also verify intrinsic birth_year / license_no compatibility across clusters
        all_uids = list(set_a | set_b)
        if all_uids:
            placeholders = ",".join("?" for _ in all_uids)
            meta = {
                r["account_uid"]: (r["birth_year"], (r["license_no"] or "").strip())
                for r in self.conn.execute(
                    f"SELECT account_uid, birth_year, license_no FROM source_accounts WHERE account_uid IN ({placeholders})",
                    all_uids,
                ).fetchall()
            }
            for u in set_a:
                for v in set_b:
                    if u == v:
                        continue
                    if ignored and ordered_pair(u, v) == ignored:
                        continue
                    by_u, lic_u = meta.get(u, (None, ""))
                    by_v, lic_v = meta.get(v, (None, ""))
                    if by_u is not None and by_v is not None and int(by_u) != int(by_v):
                        return True
                    if lic_u and lic_v and lic_u != lic_v:
                        return True
        return False

    def _merge_two_accounts_now(self, uid_a: str, uid_b: str, method: str) -> str:
        la = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (uid_a,)).fetchone()
        lb = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (uid_b,)).fetchone()
        gid_a = la["golden_id"] if la else None
        gid_b = lb["golden_id"] if lb else None
        members_a = self._get_cluster_members(gid_a) if gid_a else {uid_a}
        members_b = self._get_cluster_members(gid_b) if gid_b else {uid_b}
        merged = members_a | members_b
        target_gid = gid_a or gid_b
        gid = upsert_golden_cluster(
            self.conn,
            merged,
            golden_id=target_gid,
            confidence_map={uid_a: (1.0, method), uid_b: (1.0, method)},
        )
        if gid_b and gid_b != gid:
            self.conn.execute("DELETE FROM golden_players WHERE golden_id=?", (gid_b,))
        return gid

    def _split_if_same_cluster(self, uid_a: str, uid_b: str) -> None:
        la = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (uid_a,)).fetchone()
        lb = self.conn.execute("SELECT golden_id FROM identity_links WHERE account_uid=?", (uid_b,)).fetchone()
        if la and lb and la["golden_id"] == lb["golden_id"]:
            gid = la["golden_id"]
            members = self._get_cluster_members(gid)
            rem = members - {uid_b}
            for other in rem:
                a, b = ordered_pair(uid_b, other)
                self.conn.execute(
                    "DELETE FROM pairwise_constraints WHERE account_uid_a=? AND account_uid_b=? AND constraint_type='MUST_LINK'",
                    (a, b),
                )
            if rem:
                upsert_golden_cluster(self.conn, rem, golden_id=gid)
            upsert_golden_cluster(self.conn, {uid_b})

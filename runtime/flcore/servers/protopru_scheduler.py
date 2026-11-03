"""Paper EATS, Section 4.2, Eqs. (9)--(13), using measured GPU joules.

Assumptions where the paper leaves implementation details unspecified:
* q/c EMA starts at its first actual observation (no zero-initialization bias).
* Q_sys is the SUM of signed q over all allocated epochs, including epoch 1;
  C_sys sums log1p(epoch_energy_j). This follows 'cumulative' in the paper and
  the old implementation. It is not the sum of final-epoch qualities.
* Each complete candidate curve is min-max normalized on each coordinate;
  a constant coordinate normalizes to zero. Equal utilities use input order.
* Missing profiles are re-profiled at Emax; missing observations are never
  imputed and time/FLOPs never silently replace measured energy.
* Non-overlapping prototype dictionaries have undefined alignment (None);
  zero-norm prototype pairs contribute cosine 0 as a numerical convention.

Call assign_epochs BEFORE training round t, then update_profiles (or the
legacy adapter update_after_round) AFTER that round. Assignment never mutates
EMA history. The optional round_idx on updates guards against future leakage.
"""

import json
import math
from collections import defaultdict

import numpy as np


def prototype_alignment(local_prototypes, global_prototypes, eps=1e-12):
    """Eq. (9): mean_c cosine(local_c, global_c)/(1+Euclidean distance)."""
    common = set(local_prototypes).intersection(global_prototypes)
    if not common:
        return None
    scores = []
    for label in sorted(common, key=str):
        local = np.asarray(local_prototypes[label], dtype=float).reshape(-1)
        global_ = np.asarray(global_prototypes[label], dtype=float).reshape(-1)
        if local.shape != global_.shape or not (
            np.isfinite(local).all() and np.isfinite(global_).all()
        ):
            raise ValueError("Prototype vectors must be finite and equally sized")
        norm_product = float(np.linalg.norm(local) * np.linalg.norm(global_))
        cosine = float(np.dot(local, global_)) / max(norm_product, eps)
        scores.append(cosine / (1.0 + float(np.linalg.norm(local - global_))))
    return float(np.mean(scores))


class PaperEATSScheduler:
    """Standalone scheduler; legacy OursEpochScheduler constructor compatible.

    `args`, when supplied, supplies epoch_ema_beta, knee_threshold,
    adaptive_epoch_max/local_epochs, allocation_profile_rounds and score_eps.
    Legacy reliability, clipping, transform and gain flags have NO effect.
    """

    def __init__(self, args=None, *, beta=0.7, rho=0.2, max_epochs=5,
                 profile_rounds=2, score_eps=1e-12):
        self.args = args
        self.epoch_ema_beta = float(getattr(args, "epoch_ema_beta", beta))
        self.knee_threshold = float(getattr(args, "knee_threshold", rho))
        configured_max = getattr(args, "adaptive_epoch_max", None)
        if configured_max is None:
            configured_max = getattr(args, "local_epochs", max_epochs)
        self.adaptive_epoch_max = int(configured_max)
        self.profile_rounds = int(getattr(args, "allocation_profile_rounds", profile_rounds))
        self.score_eps = float(getattr(args, "score_eps", score_eps))
        if not 0 <= self.epoch_ema_beta < 1:
            raise ValueError("beta must be in [0, 1)")
        if not 0 <= self.knee_threshold <= 1:
            raise ValueError("rho must be in [0, 1]")
        if self.adaptive_epoch_max < 1 or self.profile_rounds < 0 or self.score_eps <= 0:
            raise ValueError("Invalid epoch/profile/epsilon configuration")

        self.utility_energy_transform = "log1p"
        self.utility_energy_log_scale = 1.0
        self.scheduler_cost_source = "energy"
        self.client_last_epoch_quality = defaultdict(dict)
        self.client_last_epoch_cost = defaultdict(dict)
        # These attributes are compatibility-only; neither enters scheduling.
        self.client_last_epoch_gain = defaultdict(dict)
        self.client_server_fit_scores = {}
        self.client_last_train_time = {}
        self.client_utility_scores = {}
        self.latest_epoch_assignment_reason_json = "{}"
        self.latest_epoch_quality_ema_json = "{}"
        self.latest_epoch_cost_ema_json = "{}"
        self.latest_epoch_gain_ema_json = "{}"
        self.latest_diagnostics = {}
        self.last_observed_round = None

    @staticmethod
    def _client_id(client):
        return getattr(client, "id", client)

    def _ema_update(self, old, new):
        if old is None:
            return float(new)
        return self.epoch_ema_beta * float(old) + (1 - self.epoch_ema_beta) * float(new)

    def _has_profile(self, cid):
        """Require all epochs: otherwise unseen tail costs must not be invented."""
        cid = str(cid)
        return all(
            e in self.client_last_epoch_quality[cid] and e in self.client_last_epoch_cost[cid]
            for e in range(1, self.adaptive_epoch_max + 1)
        )

    def update_profiles(self, profiles, round_idx=None):
        """Update ONLY observed (q, joules) pairs: {cid: {epoch: (q, c)}}.

        Missing clients/epochs remain exactly unchanged, as Eq. (10) m=0.
        None/NaN values are errors, not observations. Do not supply those pairs.
        """
        validated = []
        if round_idx is not None:
            round_idx = int(round_idx)
            if self.last_observed_round is not None and round_idx < self.last_observed_round:
                raise ValueError("Round observations must arrive in chronological order")
        for client_id, epochs in profiles.items():
            cid = str(client_id)
            for epoch, pair in epochs.items():
                epoch = int(epoch)
                quality, energy = map(float, pair)
                if not 1 <= epoch <= self.adaptive_epoch_max:
                    raise ValueError("Observed epoch lies outside [1, Emax]")
                if not math.isfinite(quality) or not math.isfinite(energy) or energy <= 0:
                    raise ValueError(
                        "Require finite signed quality and positive measured joules: "
                        f"round={round_idx!r}, client={cid!r}, epoch={epoch}, "
                        f"q={quality!r}, c_j={energy!r}"
                    )
                validated.append((cid, epoch, quality, energy))
        for cid, epoch, quality, energy in validated:
            self.client_last_epoch_quality[cid][epoch] = self._ema_update(
                self.client_last_epoch_quality[cid].get(epoch), quality)
            self.client_last_epoch_cost[cid][epoch] = self._ema_update(
                self.client_last_epoch_cost[cid].get(epoch), energy)
        if round_idx is not None:
            self.last_observed_round = round_idx

    def update_profile(self, client_id, qualities, energies_j, round_idx=None):
        """Convenience wrapper for a contiguous list of actually observed epochs."""
        if len(qualities) != len(energies_j):
            raise ValueError("Quality and measured-energy vectors must have equal length")
        self.update_profiles({client_id: {
            e: (q, c) for e, (q, c) in enumerate(zip(qualities, energies_j), 1)
        }}, round_idx=round_idx)

    def _get_epoch_utility_cost(self, cid, epoch):
        return max(math.log1p(self.client_last_epoch_cost[str(cid)][int(epoch)]), self.score_eps)

    def epoch_utility(self, cid, epoch):
        """Eq. (11), retaining signed q with no reliability multiplier."""
        return self.client_last_epoch_quality[str(cid)][int(epoch)] / self._get_epoch_utility_cost(cid, epoch)

    def _normalize(self, values):
        values = np.asarray(values, dtype=float)
        return (values - values.min()) / max(float(np.ptp(values)), self.score_eps)

    def _find_knee_index_energy_contribution(self, xs, ys):
        """Literal Eq. (13): rightmost qualifying prefix, including flat curves."""
        if len(xs) != len(ys):
            raise ValueError("Cost and quality curves must have equal length")
        if not len(xs):
            return -1
        distances = self._normalize(ys) - self._normalize(xs)
        threshold = self.knee_threshold * float(distances.max())
        # Absolute tolerance protects the mathematical equality at endpoints.
        indices = np.flatnonzero(distances >= threshold - self.score_eps)
        return int(indices[-1])

    def _export_epoch_json(self, selected_clients):
        ids = [str(self._client_id(c)) for c in selected_clients]
        self.latest_epoch_quality_ema_json = json.dumps({c: self.client_last_epoch_quality[c] for c in ids})
        self.latest_epoch_cost_ema_json = json.dumps({c: self.client_last_epoch_cost[c] for c in ids})
        self.latest_epoch_gain_ema_json = json.dumps({c: {} for c in ids})

    def _record_assignment(self, epoch_map, **diagnostics):
        diagnostics.update({
            "epoch_map": {str(k): int(v) for k, v in epoch_map.items()},
            "beta": self.epoch_ema_beta, "rho": self.knee_threshold,
            "max_epochs": self.adaptive_epoch_max,
            "utility_energy_transform": "log1p", "scheduler_cost_source": "energy",
            "cumulative_quality_convention": "sum_signed_epoch_quality",
        })
        self.latest_diagnostics = diagnostics
        self.latest_epoch_assignment_reason_json = json.dumps(diagnostics)
        return epoch_map

    def assign_epochs(self, selected_clients, round_idx):
        """Use history through t-1. Return {original_client_id: local_epochs}."""
        selected_clients = list(selected_clients)
        ids = [self._client_id(c) for c in selected_clients]
        if len(set(map(str, ids))) != len(ids):
            raise ValueError("Client IDs must be unique")
        round_idx = int(round_idx)
        if self.last_observed_round is not None and self.last_observed_round >= round_idx:
            raise ValueError("Scheduling round t may only use observations through t-1")
        self._export_epoch_json(selected_clients)
        if round_idx < self.profile_rounds:
            return self._record_assignment({c: self.adaptive_epoch_max for c in ids},
                                           policy="paper_initial_profile", round=round_idx)
        seen = [c for c in ids if self._has_profile(c)]
        unseen = [c for c in ids if not self._has_profile(c)]
        assignments = {c: self.adaptive_epoch_max for c in unseen}
        assignments.update({c: 1 for c in seen})
        if not seen:
            return self._record_assignment(assignments, policy="paper_cold_start_profile", round=round_idx)

        temporary = {c: 1 for c in seen}
        curve_cost = [sum(self._get_epoch_utility_cost(c, 1) for c in seen)]
        curve_quality = [sum(self.client_last_epoch_quality[str(c)][1] for c in seen)]
        greedy = []
        while True:
            available = [c for c in seen if temporary[c] < self.adaptive_epoch_max]
            if not available:
                break
            chosen = max(available, key=lambda c: self.epoch_utility(c, temporary[c] + 1))
            epoch = temporary[chosen] + 1
            quality = float(self.client_last_epoch_quality[str(chosen)][epoch])
            cost = self._get_epoch_utility_cost(chosen, epoch)
            greedy.append({
                "client_id": chosen, "from_epoch": epoch - 1, "target_epoch": epoch,
                "quality": quality, "log_energy_cost": cost,
                "raw_energy_j": self.client_last_epoch_cost[str(chosen)][epoch],
                "utility": quality / cost,
            })
            temporary[chosen] = epoch
            curve_cost.append(curve_cost[-1] + cost)
            curve_quality.append(curve_quality[-1] + quality)
        knee = self._find_knee_index_energy_contribution(curve_cost, curve_quality)
        for item in greedy[:knee]:
            assignments[item["client_id"]] = item["target_epoch"]
        normalized_c = self._normalize(curve_cost)
        normalized_q = self._normalize(curve_quality)
        return self._record_assignment(
            assignments, policy="paper_signed_log_energy_prefix_knee", round=round_idx,
            num_seen_clients=len(seen), num_unseen_clients=len(unseen),
            selected_curve_len=knee, total_curve_len=len(greedy), knee_idx=knee,
            greedy_curve=greedy, selected_curve=greedy[:knee],
            curve_energy=curve_cost, curve_quality=curve_quality,
            normalized_cost=normalized_c.tolist(), normalized_quality=normalized_q.tolist(),
            separation=(normalized_q - normalized_c).tolist(),
        )

    def update_after_round(self, client_stats, contribution_detail_map, round_idx=None):
        """Adapter for old server formats; requires measured epoch_energy_history_j.

        contribution_detail_map[cid]['local_epoch_quality'] must already contain
        SIGNED Eq. (9) alignment to the global prototypes received before local
        training. Old clipped scores / changed global prototypes cannot be fixed
        by a scheduler, so upstream alignment must also be corrected.
        Incomplete q/c records update their shared observed prefix only.
        """
        profiles = {}
        for stat in client_stats:
            cid = str(stat["client_id"])
            if not bool(stat.get("energy_available", False)):
                raise ValueError("Paper EATS requires measured GPU energy; time fallback is disabled")
            detail = contribution_detail_map.get(cid, contribution_detail_map.get(stat["client_id"], {}))
            qualities = list(detail.get("local_epoch_quality", []))
            energies = list(stat.get("epoch_energy_history_j", []))
            completed = int(stat.get("completed_local_epochs", stat.get("num_epochs", len(energies))))
            observed = min(len(qualities), len(energies), completed)
            profiles[cid] = {e: (qualities[e-1], energies[e-1]) for e in range(1, observed + 1)}
        self.update_profiles(profiles, round_idx=round_idx)
        scores = {}
        for cid, epochs in profiles.items():
            if epochs:
                quality = sum(self.client_last_epoch_quality[cid][e] for e in epochs)
                cost = sum(self._get_epoch_utility_cost(cid, e) for e in epochs)
                scores[cid] = quality / cost
        self.client_utility_scores.update(scores)
        return scores


OursEpochScheduler = PaperEATSScheduler
TwoStageEpochScheduler = PaperEATSScheduler

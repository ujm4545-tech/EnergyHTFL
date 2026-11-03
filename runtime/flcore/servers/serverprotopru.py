from utils.local_run_audit import initial_manifest, client_done
import csv
import json
import math
import os
import time

import numpy as np
import torch

from utils.energy_utils import EnergyMeter
from utils.paper_checkpoint import atomic_json, save_checkpoint, restore_checkpoint
from flcore.clients.clientbase import load_item, save_item
from flcore.clients.clientprotopru import clientProtopru
from flcore.servers.protopru_scheduler import TwoStageEpochScheduler
from flcore.servers.serverbase import Server
from utils.proto_trace import build_local_epoch_profile
from utils.proto_utils import (
    aggregate_proto_dicts,
    clone_proto_dict,
    score_proto_dict_against_reference,
)


class FedProtopru(Server):
    """
    FedProto server for local-adaptive comparisons without pruning.

    Supports:
      - fixed local epochs
      - ALT step-level early stopping
      - AMBLE-style time-budgeted epoch/batch adaptation
      - Ours adaptive local epoch allocation

    Kept:
      - FedProto prototype aggregation
      - adaptive epoch allocation via TwoStageEpochScheduler for Ours
      - contribution / server-fit update
      - energy/time logging
      - prototype-based evaluation via clientProtopru.test_metrics()
    """

    def __init__(self, args, times):
        super().__init__(args, times)

        self.run_seed = int(times)

        self.set_slow_clients()
        self.set_clients(clientProtopru)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        self.Budget = []
        self.num_classes = args.num_classes

        self.round_logs = []
        self.cumulative_time = 0.0
        self.cumulative_client_energy_j = 0.0
        self.target_client_energy_j = float(
            getattr(args, "target_client_energy_j", 0.0) or 0.0
        )
        self.min_rounds_before_energy_stop = max(
            0,
            int(getattr(args, "min_rounds_before_energy_stop", 0)),
        )
        self.target_energy_accounting = str(
            getattr(args, "target_energy_accounting", "client")
        ).lower()
        if self.target_energy_accounting not in {"client", "system"}:
            raise ValueError(
                "target_energy_accounting must be either 'client' or 'system'"
            )

        self.enable_energy_measurement = bool(
            getattr(args, "enable_energy_measurement", 0)
        )

        self.score_eps = float(getattr(args, "score_eps", 1e-12))

        self.base_local_learning_rate = float(
            getattr(args, "local_learning_rate", 0.01)
        )
        self.base_batch_size = int(
            getattr(args, "batch_size", 32)
        )

        self.fixed_batch_size = int(
            getattr(args, "fixed_batch_size", self.base_batch_size)
        )

        self.prev_global_protos = None
        self.active_clients = []

        self.scheduler = TwoStageEpochScheduler(args)
        self.local_epoch_policy = str(
            getattr(args, "local_epoch_policy", "ours")
        ).lower()
        if self.local_epoch_policy not in {"fixed", "alt", "amble", "ours"}:
            raise ValueError(
                "FedProtopru supports --local_epoch_policy fixed, alt, amble, or ours "
                f"for no-pruning local-adaptive comparisons; got {self.local_epoch_policy!r}"
            )

        self.alt_max_local_epochs = int(
            getattr(args, "alt_max_local_epochs", self.local_epochs)
        )
        self.alt_safety_local_epochs = max(
            1,
            int(getattr(args, "alt_safety_local_epochs", 10)),
        )
        self.alt_a = float(getattr(args, "alt_a", 0.1))
        self.alt_b = float(getattr(args, "alt_b", 0.8))
        self.alt_enabled = int(getattr(args, "alt_enabled", 0))
        self.alt_threshold_rounds = int(getattr(args, "alt_threshold_rounds", 0))
        self.alt_min_local_epochs = max(
            0,
            int(getattr(args, "alt_min_local_epochs", 0)),
        )

        self.amble_profile_rounds = int(getattr(args, "amble_profile_rounds", 1))
        self.amble_target_time_quantile = float(
            getattr(args, "amble_target_time_quantile", 1.0)
        )
        self.amble_target_time_slack = float(
            getattr(args, "amble_target_time_slack", 0.05)
        )
        self.amble_lr_scaling = bool(getattr(args, "amble_lr_scaling", 1))
        self.amble_batch_min = int(getattr(args, "amble_batch_min", 1))
        self.amble_batch_max = int(getattr(args, "amble_batch_max", 0))
        self.amble_profile_local_epochs = int(
            getattr(args, "amble_profile_local_epochs", -1)
        )
        self.amble_base_local_epochs = int(
            getattr(args, "amble_base_local_epochs", -1)
        )
        self.amble_client_train_time = {}
        self.amble_client_step_time = {}
        if self.local_epoch_policy == "amble":
            self._configure_amble(args)

        self.server_energy_meter = EnergyMeter(
            device=self.device,
            enabled=self.enable_energy_measurement,
        )

        self.cumulative_server_schedule_assign_energy_j = 0.0
        self.cumulative_server_schedule_update_energy_j = 0.0
        self.cumulative_server_schedule_energy_j = 0.0
        self.cumulative_server_agg_energy_j = 0.0
        self.cumulative_server_eval_energy_j = 0.0
        self.cumulative_server_total_energy_j = 0.0
        self.cumulative_system_total_energy_j = 0.0
        self._paper_evaluations = []
        self._paper_resume_boundary = None

    def _sync_cuda(self):
        if torch.cuda.is_available() and "cuda" in str(getattr(self, "device", "cpu")):
            torch.cuda.synchronize()

    def _zero_energy_mes(self):
        return {
            "backend": "disabled",
            "available": 0,
            "total_energy_j": 0.0,
            "gpu_energy_j": {},
        }

    def _energy_total_j(self, mes):
        if mes is None:
            return 0.0

        if int(mes.get("available", 0)) != 1:
            return 0.0

        return float(mes.get("total_energy_j", 0.0))

    def _energy_gpu_json(self, mes):
        if mes is None or int(mes.get("available", 0)) != 1:
            return json.dumps({}, ensure_ascii=False)

        return json.dumps(
            {
                str(k): float(v)
                for k, v in mes.get("gpu_energy_j", {}).items()
            },
            ensure_ascii=False,
        )

    def _alt_threshold(self, round_idx):
        total_rounds = (
            int(self.alt_threshold_rounds)
            if int(self.alt_threshold_rounds) > 0
            else int(self.global_rounds)
        )
        total_rounds = max(total_rounds, 1)
        progress = min(float(round_idx) / float(total_rounds), 1.0)
        return float(self.alt_a + self.alt_b * progress)

    def _configure_amble(self, args):
        """Validate the baseline profile used by the AMBLE-adapted policy."""
        self.adaptive_epoch_min = int(getattr(args, "adaptive_epoch_min", 1))
        epoch_max = getattr(args, "adaptive_epoch_max", None)
        self.adaptive_epoch_max = int(
            self.local_epochs if epoch_max is None else epoch_max
        )
        if not 1 <= self.adaptive_epoch_min <= self.adaptive_epoch_max:
            raise ValueError("AMBLE requires 1 <= adaptive_epoch_min <= adaptive_epoch_max")
        if self.amble_profile_local_epochs <= 0:
            self.amble_profile_local_epochs = int(self.local_epochs)
        if self.amble_base_local_epochs <= 0:
            self.amble_base_local_epochs = int(self.local_epochs)
        if self.amble_profile_local_epochs != self.amble_base_local_epochs:
            raise ValueError("AMBLE profile and base epochs must match for the baseline-time estimate")
        if not self.adaptive_epoch_min <= self.amble_base_local_epochs <= self.adaptive_epoch_max:
            raise ValueError("AMBLE base epochs must be within the adaptive epoch bounds")
        if self.amble_profile_rounds < 1:
            raise ValueError("AMBLE requires at least one baseline profiling round")
        if not 0.0 <= self.amble_target_time_quantile <= 1.0:
            raise ValueError("AMBLE target time quantile must lie in [0, 1]")
        if not math.isfinite(self.amble_target_time_slack) or self.amble_target_time_slack < 0.0:
            raise ValueError("AMBLE target time slack must be finite and nonnegative")
        if self.amble_batch_min < 1 or (
            self.amble_batch_max != 0 and self.amble_batch_max < self.amble_batch_min
        ):
            raise ValueError("AMBLE requires a positive batch minimum and maximum >= minimum (or 0)")

    def _amble_lr(self, batch_size, local_epochs):
        if not self.amble_lr_scaling:
            return float(self.base_local_learning_rate)

        # AMBLE: eta_i = eta_base * (E_base / E_i) * (B_i / B_base).
        # E_base is the profiled baseline, not the maximum allowed local epochs.
        base_epoch = int(self.amble_base_local_epochs)
        if base_epoch <= 0:
            base_epoch = int(self.local_epochs)
        batch_scale = float(batch_size) / max(float(self.base_batch_size), 1.0)
        epoch_scale = float(base_epoch) / max(float(local_epochs), 1.0)

        return float(
            self.base_local_learning_rate
            * batch_scale
            * epoch_scale
        )

    def _update_amble_profile(self, client_stats):
        # Freeze the first valid baseline observation for each client. Training
        # time from adapted epochs/batches is not a new baseline measurement.
        if self._current_round >= self.amble_profile_rounds:
            return
        for stat in client_stats:
            cid = str(stat["client_id"])
            if cid in self.amble_client_train_time:
                continue
            train_time = float(stat.get("train_time_sec", 0.0))
            num_steps = int(stat.get("num_steps", 0))
            if not math.isfinite(train_time) or train_time <= 0.0 or num_steps <= 0:
                continue
            self.amble_client_train_time[cid] = train_time
            self.amble_client_step_time[cid] = train_time / float(num_steps)

    def _assign_amble_epochs_and_batches(self, selected_clients, round_idx):
        base_batch = max(1, int(self.base_batch_size))

        profile_epoch = int(self.amble_profile_local_epochs)
        if profile_epoch <= 0:
            profile_epoch = int(self.local_epochs)
        profile_epoch = max(1, profile_epoch)

        base_epoch = int(self.amble_base_local_epochs)
        if base_epoch <= 0:
            base_epoch = int(self.local_epochs)
        base_epoch = max(1, base_epoch)

        epoch_min = max(1, int(getattr(self, "adaptive_epoch_min", 1)))
        epoch_max = max(
            epoch_min,
            int(getattr(self, "adaptive_epoch_max", self.local_epochs)),
        )

        if round_idx < self.amble_profile_rounds:
            epoch_map = {
                client.id: profile_epoch
                for client in selected_clients
            }
            batch_map = {
                client.id: base_batch
                for client in selected_clients
            }
            lr_map = {
                client.id: self._amble_lr(base_batch, profile_epoch)
                for client in selected_clients
            }

            self.scheduler.latest_epoch_assignment_reason_json = json.dumps(
                {
                    "policy": "amble_profile_baseline",
                    "round": int(round_idx),
                    "epoch_map": {str(k): int(v) for k, v in epoch_map.items()},
                    "batch_map": {str(k): int(v) for k, v in batch_map.items()},
                    "lr_map": {str(k): float(v) for k, v in lr_map.items()},
                },
                ensure_ascii=False,
            )

            return epoch_map, batch_map, lr_map

        observed_times = list(self.amble_client_train_time.values())

        if len(observed_times) == 0:
            epoch_map = {
                client.id: base_epoch
                for client in selected_clients
            }
            batch_map = {
                client.id: base_batch
                for client in selected_clients
            }
            lr_map = {
                client.id: self._amble_lr(base_batch, base_epoch)
                for client in selected_clients
            }

            self.scheduler.latest_epoch_assignment_reason_json = json.dumps(
                {
                    "policy": "amble_no_profile_fallback",
                    "round": int(round_idx),
                    "epoch_map": {str(k): int(v) for k, v in epoch_map.items()},
                    "batch_map": {str(k): int(v) for k, v in batch_map.items()},
                    "lr_map": {str(k): float(v) for k, v in lr_map.items()},
                },
                ensure_ascii=False,
            )

            return epoch_map, batch_map, lr_map

        # q=1.0 gives AMBLE's common target T*=max_i T_i_baseline. Other
        # quantiles are explicit adapted variants, rather than the paper rule.
        q = self.amble_target_time_quantile
        target_time = float(np.quantile(observed_times, q))
        target_cap = float(target_time * (1.0 + self.amble_target_time_slack))

        epoch_map = {}
        batch_map = {}
        lr_map = {}
        detail_map = {}

        for client in selected_clients:
            cid = str(client.id)
            n_i = max(1, int(getattr(client, "train_samples", 1)))

            if int(self.amble_batch_max) > 0:
                batch_upper = int(self.amble_batch_max)
            else:
                batch_upper = n_i

            batch_upper = max(batch_upper, self.amble_batch_min)

            if (
                cid not in self.amble_client_train_time
                or cid not in self.amble_client_step_time
            ):
                chosen_e = base_epoch
                chosen_b = min(
                    max(base_batch, self.amble_batch_min),
                    batch_upper,
                )

                epoch_map[client.id] = int(chosen_e)
                batch_map[client.id] = int(chosen_b)
                lr_map[client.id] = float(self._amble_lr(chosen_b, chosen_e))

                detail_map[cid] = {
                    "reason": "unseen_fallback",
                    "observed_train_time": None,
                    "observed_step_time": None,
                    "target_time": float(target_time),
                    "target_cap": float(target_cap),
                    "raw_epoch_float": None,
                    "chosen_epochs": int(chosen_e),
                    "chosen_batch": int(chosen_b),
                    "predicted_time": None,
                }
                continue

            observed_local_time = max(
                float(self.amble_client_train_time[cid]),
                1e-12,
            )
            observed_step_time = max(
                float(self.amble_client_step_time[cid]),
                1e-12,
            )

            raw_epoch_float = (
                target_time
                / observed_local_time
                * float(base_epoch)
            )

            chosen_e = int(math.floor(raw_epoch_float))
            chosen_e = max(epoch_min, min(epoch_max, chosen_e))
            chosen_e = max(1, chosen_e)

            # Adapted batch rule: use measured baseline seconds/optimizer step
            # to fit the target time. This is not the paper's regression model
            # for runtime as a function of batch size; the step cost is held
            # fixed even when B changes, so predicted time is only an estimate.
            total_steps_budget = int(math.floor(target_cap / observed_step_time))
            total_steps_budget = max(total_steps_budget, chosen_e)

            steps_per_epoch_budget = int(
                math.floor(total_steps_budget / chosen_e)
            )
            steps_per_epoch_budget = max(1, steps_per_epoch_budget)

            chosen_b = int(
                math.ceil(float(n_i) / float(steps_per_epoch_budget))
            )
            chosen_b = max(
                self.amble_batch_min,
                min(chosen_b, batch_upper),
            )

            predicted_steps_per_epoch = int(
                math.ceil(float(n_i) / float(chosen_b))
            )
            predicted_time = float(
                observed_step_time
                * predicted_steps_per_epoch
                * chosen_e
            )

            if predicted_time > target_cap:
                required_steps_per_epoch = int(
                    math.floor(
                        target_cap
                        / max(observed_step_time * chosen_e, 1e-12)
                    )
                )
                required_steps_per_epoch = max(1, required_steps_per_epoch)

                chosen_b = int(
                    math.ceil(float(n_i) / float(required_steps_per_epoch))
                )
                chosen_b = max(
                    self.amble_batch_min,
                    min(chosen_b, batch_upper),
                )

                predicted_steps_per_epoch = int(
                    math.ceil(float(n_i) / float(chosen_b))
                )
                predicted_time = float(
                    observed_step_time
                    * predicted_steps_per_epoch
                    * chosen_e
                )

            chosen_lr = float(self._amble_lr(chosen_b, chosen_e))

            epoch_map[client.id] = int(chosen_e)
            batch_map[client.id] = int(chosen_b)
            lr_map[client.id] = float(chosen_lr)

            detail_map[cid] = {
                "reason": "baseline_step_time_adapted_solve",
                "observed_train_time": float(observed_local_time),
                "observed_step_time": float(observed_step_time),
                "target_time": float(target_time),
                "target_cap": float(target_cap),
                "raw_epoch_float": float(raw_epoch_float),
                "chosen_epochs": int(chosen_e),
                "chosen_batch": int(chosen_b),
                "predicted_time": float(predicted_time),
                "predicted_steps_per_epoch": int(predicted_steps_per_epoch),
            }

        self.scheduler.latest_epoch_assignment_reason_json = json.dumps(
            {
                "policy": "amble_adapted_baseline_step_time",
                "round": int(round_idx),
                "target_time_quantile": float(q),
                "profile_frozen": True,
                "baseline_epochs": int(base_epoch),
                "batch_time_model": "constant_profiled_seconds_per_step",
                "target_time": float(target_time),
                "target_cap": float(target_cap),
                "epoch_map": {str(k): int(v) for k, v in epoch_map.items()},
                "batch_map": {str(k): int(v) for k, v in batch_map.items()},
                "lr_map": {str(k): float(v) for k, v in lr_map.items()},
                "detail_map": detail_map,
            },
            ensure_ascii=False,
        )

        return epoch_map, batch_map, lr_map

    def receive_protos(self, participants=None):
        participants = (
            participants
            if participants is not None
            else self.active_clients
        )

        assert len(participants) > 0

        self.uploaded_ids = []
        uploaded_protos = []
        uploaded_proto_map = {}

        for client in participants:
            self.uploaded_ids.append(client.id)

            protos = load_item(
                client.role,
                "protos",
                client.save_folder_name,
            )

            uploaded_protos.append(protos)
            uploaded_proto_map[str(client.id)] = protos

        global_protos = aggregate_proto_dicts(uploaded_protos)

        save_item(
            global_protos,
            self.role,
            "global_protos",
            self.save_folder_name,
        )

        return uploaded_proto_map, global_protos

    def _save_round_logs(self):
        if len(self.round_logs) == 0:
            return

        filename = f"roundlog_{self.algorithm}_seed{self.run_seed}.csv"
        save_path = os.path.join(self.save_folder_name, filename)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        staging_path = save_path + ".partial"
        with open(staging_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=self.round_logs[0].keys(),
            )
            writer.writeheader()
            writer.writerows(self.round_logs)
        os.replace(staging_path, save_path)

        print(f"Round logs saved to: {save_path}")

    def _compute_round_contribution_details(
        self,
        uploaded_proto_map,
        current_global_protos,
        client_stats,
    ):
        contribution_scores = {}
        local_scores = {}
        server_fit_scores = {}
        detail_map = {}

        for stat in client_stats:
            cid = str(stat["client_id"])

            local_profile = build_local_epoch_profile(
                stat,
                prev_global_protos=self.prev_global_protos,
                score_eps=self.score_eps,
                profile_mode="paper_eats" if self.local_epoch_policy == "ours" else "ours_raw_knee",
            )

            local_score = float(local_profile["final_local_score"])

            final_proto = uploaded_proto_map.get(cid, {})

            server_score = score_proto_dict_against_reference(
                final_proto,
                current_global_protos,
                eps=self.score_eps,
                signed=self.local_epoch_policy == "ours",
            )

            contribution_scores[cid] = local_score
            local_scores[cid] = local_score
            server_fit_scores[cid] = server_score

            detail_map[cid] = {
                "local_epoch_quality": [
                    float(x)
                    for x in local_profile["epoch_quality"]
                ],
                "local_epoch_marginal_gain": [
                    float(x)
                    for x in local_profile["marginal_gains"]
                ],
                "local_improvement_score": float(local_score),
                "server_fit_score": float(server_score),
                "combined_score": float(local_score),
            }

        return (
            contribution_scores,
            local_scores,
            server_fit_scores,
            detail_map,
        )

    def _print_round_participant_stats(
        self,
        round_idx,
        client_stats,
        contribution_scores,
        utility_scores,
    ):
        print(
            f"\n[Round {round_idx}] participant stats | "
            f"mode={self.local_epoch_policy}"
        )

        sorted_stats = sorted(
            client_stats,
            key=lambda x: int(x["client_id"]),
        )

        for stat in sorted_stats:
            cid = str(stat["client_id"])

            contrib = float(contribution_scores.get(cid, 0.0))
            utility = float(utility_scores.get(cid, 0.0))
            server_fit = float(
                self.scheduler.client_server_fit_scores.get(cid, 0.0)
            )

            energy_available = int(stat.get("energy_available", 0))
            energy_backend = str(stat.get("energy_backend", "disabled"))

            if energy_available == 1:
                energy_str = f'{float(stat.get("client_energy_j", 0.0)):.6f} J'
            else:
                energy_str = f"N/A ({energy_backend})"

            assigned_ep = int(
                stat.get(
                    "assigned_local_epochs",
                    stat.get("num_epochs", 0),
                )
            )
            completed_ep = int(
                stat.get(
                    "completed_local_epochs",
                    stat.get("num_epochs", assigned_ep),
                )
            )
            assigned_bs = int(
                stat.get("assigned_batch_size", self.fixed_batch_size)
            )
            assigned_lr = float(
                stat.get(
                    "assigned_learning_rate",
                    self.base_local_learning_rate,
                )
            )
            num_steps = int(stat.get("num_steps", 0))

            print(
                f"  client={cid} | "
                f"energy={energy_str} | "
                f"contribution={contrib:.6f} | "
                f"server_fit={server_fit:.6f} | "
                f"utility={utility:.6f} | "
                f"train_time={float(stat.get('train_time_sec', 0.0)):.4f}s | "
                f"epochs={completed_ep}/{assigned_ep} | "
                f"batch={assigned_bs} | "
                f"lr={assigned_lr:.6f} | "
                f"steps={num_steps}"
            )

    def _paper_stage_result(self, boundary):
        return {
            "status": "stage_complete",
            "completed_training_cycles": int(boundary["round"]),
            "evaluation_split": "validation",
            "validation_accuracy": boundary["accuracy"],
            "accuracy_cumulative_system_energy_j": boundary["energy_coordinate_j"],
            "cumulative_client_energy_j": float(self.cumulative_client_energy_j),
            "cumulative_system_total_energy_j": float(self.cumulative_system_total_energy_j),
            "cumulative_time_sec": float(self.cumulative_time),
            "evaluations": self._paper_evaluations,
            "epoch_ema_beta": self.scheduler.epoch_ema_beta,
            "knee_threshold": self.scheduler.knee_threshold,
            "local_epoch_policy": self.local_epoch_policy,
            "pruning_enabled": bool(getattr(self.args, "enable_proto_pruning", False)),
            "energy_scope": "measured GPU windows: local epoch training, enabled PASP pruning, and server scheduling, aggregation and validation; excludes initialization, disk checkpoints, CPU/network and unmetered client prototype postprocessing",
            "training_rows": len(self.round_logs),
            "endpoint_is_evaluation_only": True,
        }

    def _paper_final_test(self, checkpoint_path, boundary):
        if os.environ.get("EATS_EVAL_SPLIT") != "test":
            raise ValueError("Final-test mode requires EATS_EVAL_SPLIT=test before constructing clients")
        self._sync_cuda()
        self.server_energy_meter.begin("heldout_final_test")
        started = time.time()
        # Read metrics directly: the validation history/selection ledger is frozen.
        _, sample_counts, correct, _ = self.test_metrics()
        self._sync_cuda()
        measured = self.server_energy_meter.end("heldout_final_test")
        result = {
            "status": "final_test_complete", "evaluation_split": "test",
            "completed_training_cycles": int(boundary["round"]),
            "test_accuracy": float(sum(correct) / sum(sample_counts)),
            "test_samples": int(sum(sample_counts)),
            "final_test_gpu_energy_j": self._energy_total_j(measured),
            "final_test_energy_available": int(measured.get("available", 0)),
            "final_test_energy_backend": measured.get("backend", "disabled"),
            "final_test_time_sec": float(time.time() - started),
            "validation_accuracy": boundary["accuracy"],
            "training_and_validation_energy_j": float(self.cumulative_system_total_energy_j),
            "checkpoint": os.path.abspath(checkpoint_path),
            "note": "No training, parameter selection, scheduler update or validation-ledger mutation in this invocation",
        }
        path = os.environ.get("EATS_FINAL_TEST_OUTPUT", checkpoint_path + ".final_test.json")
        atomic_json(path, result)
        print(json.dumps(result, indent=2))

    def train(self):
        stage_text = os.environ.get("EATS_STAGE_END")
        stage_end = int(stage_text) if stage_text is not None else None
        resume_path = os.environ.get("EATS_RESUME_PATH")
        checkpoint_path = os.environ.get("EATS_CHECKPOINT_PATH")
        final_test = os.environ.get("EATS_FINAL_TEST", "0") == "1"
        start_round = 0
        if resume_path:
            self._paper_resume_boundary = restore_checkpoint(self, resume_path)
            start_round = int(self._paper_resume_boundary["round"])
        if final_test:
            if not resume_path:
                raise ValueError("Final-test mode requires a completed validation checkpoint")
            self._paper_final_test(resume_path, self._paper_resume_boundary)
            return
        if stage_end is not None:
            if os.environ.get("EATS_EVAL_SPLIT", "validation") != "validation":
                raise ValueError("Parameter-search training may evaluate validation only")
            if not checkpoint_path or not start_round < stage_end <= self.global_rounds:
                raise ValueError("Require a fresh EATS_CHECKPOINT_PATH and start_round < EATS_STAGE_END <= global_rounds")
        if not resume_path:
            initial_manifest(self)
        end_round = self.global_rounds if stage_end is None else stage_end
        for i in range(start_round, end_round + 1):
            self._current_round = i
            energy_before_round_j = float(self.cumulative_system_total_energy_j)
            self._sync_cuda()

            round_start = time.time()

            schedule_assign_mes = self._zero_energy_mes()
            schedule_update_mes = self._zero_energy_mes()
            agg_mes = self._zero_energy_mes()
            eval_mes = self._zero_energy_mes()

            schedule_assign_time = 0.0
            schedule_update_time = 0.0
            agg_time = 0.0
            eval_time = 0.0

            schedule_assign_energy_j = 0.0
            schedule_update_energy_j = 0.0
            agg_energy_j = 0.0
            eval_energy_j = 0.0

            test_acc = None
            train_loss = None

            # -------------------------------------------------
            # 0) Client selection
            # -------------------------------------------------
            cached_boundary = self._paper_resume_boundary if i == start_round else None
            if cached_boundary is not None:
                clients_by_id = {c.id: c for c in self.clients}
                self.selected_clients = [clients_by_id[cid] for cid in cached_boundary["selected_clients"]]
            else:
                self.selected_clients = self.select_clients()

            # -------------------------------------------------
            # 1) FedProto-style evaluation: before local training
            # -------------------------------------------------
            if cached_boundary is not None:
                test_acc = float(cached_boundary["accuracy"])
                # Terminal stage evaluation was charged at the previous boundary.
                # It is reused without a duplicate call, history entry, or joules.
                self._paper_resume_boundary = None
            elif i % self.eval_gap == 0 or i == stage_end:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate heterogeneous models")

                self._sync_cuda()
                eval_window = f"server_round_{i}_eval"
                eval_start = time.time()
                self.server_energy_meter.begin(eval_window)

                self.evaluate()

                self._sync_cuda()
                eval_time = float(time.time() - eval_start)
                eval_mes = self.server_energy_meter.end(eval_window)
                eval_energy_j = self._energy_total_j(eval_mes)

                if len(self.rs_test_acc) > 0:
                    test_acc = self.rs_test_acc[-1]
                if len(self.rs_train_loss) > 0:
                    train_loss = self.rs_train_loss[-1]
                self._paper_evaluations.append({
                    "completed_training_cycles": int(i),
                    "validation_accuracy": float(test_acc),
                    "accuracy_cumulative_system_energy_j": energy_before_round_j + float(eval_energy_j),
                    "evaluation_gpu_energy_j": float(eval_energy_j),
                    "evaluation_energy_available": int(eval_mes.get("available", 0)),
                })

            if stage_end is not None and i == stage_end:
                # Endpoint has no local-training cycle. Keep it separate from
                # training CSV rows rather than inventing zero-work client rows.
                self.cumulative_server_eval_energy_j += eval_energy_j
                self.cumulative_server_total_energy_j += eval_energy_j
                self.cumulative_system_total_energy_j += eval_energy_j
                self.cumulative_time += float(time.time() - round_start)
                boundary = {"round": int(i), "accuracy": float(test_acc),
                            "energy_coordinate_j": float(self.cumulative_system_total_energy_j),
                            "selected_clients": [int(c.id) for c in self.selected_clients]}
                saved = save_checkpoint(self, checkpoint_path, boundary)
                result = self._paper_stage_result(boundary)
                result["checkpoint"] = saved
                atomic_json(checkpoint_path + ".result.json", result)
                atomic_json(os.path.join(self.save_folder_name, "stage_result.json"), result)
                print(json.dumps(result, indent=2))
                break

            # -------------------------------------------------
            # 2) Local-epoch policy assignment
            # -------------------------------------------------
            self._sync_cuda()
            schedule_assign_window = f"server_round_{i}_schedule_assign"
            schedule_assign_start = time.time()
            self.server_energy_meter.begin(schedule_assign_window)

            if self.local_epoch_policy == "alt":
                alt_unbounded = int(self.alt_max_local_epochs) <= 0
                alt_threshold_for_round = (
                    float(self._alt_threshold(i)) if i > 0 else None
                )
                if alt_unbounded:
                    alt_epoch_budget = (
                        max(1, int(self.alt_min_local_epochs))
                        if alt_threshold_for_round is None
                        else int(self.alt_safety_local_epochs)
                    )
                else:
                    alt_epoch_budget = max(1, int(self.alt_max_local_epochs))
                assigned_epoch_map = {
                    client.id: int(alt_epoch_budget)
                    for client in self.selected_clients
                }
                assigned_batch_map = {
                    client.id: int(self.base_batch_size)
                    for client in self.selected_clients
                }
                assigned_lr_map = {
                    client.id: float(self.base_local_learning_rate)
                    for client in self.selected_clients
                }
                self.scheduler.latest_epoch_assignment_reason_json = json.dumps(
                    {
                        "policy": "alt_step_early_stop",
                        "round": int(i),
                        "alt_enabled": int(self.alt_enabled),
                        "alt_unbounded": int(alt_unbounded),
                        "alt_max_local_epochs": (
                            None
                            if alt_unbounded
                            else int(self.alt_max_local_epochs)
                        ),
                        "alt_safety_local_epochs": (
                            int(self.alt_safety_local_epochs)
                            if alt_unbounded
                            else None
                        ),
                        "alt_assigned_epoch_budget": int(alt_epoch_budget),
                        "alt_min_local_epochs": int(self.alt_min_local_epochs),
                        "alt_threshold": alt_threshold_for_round,
                        "threshold_formula": "alt_a + alt_b * min(round / alt_threshold_rounds, 1)",
                        "alt_threshold_rounds": int(
                            self.alt_threshold_rounds
                            if self.alt_threshold_rounds > 0
                            else self.global_rounds
                        ),
                    },
                    ensure_ascii=False,
                )
            elif self.local_epoch_policy == "fixed":
                assigned_epoch_map = {
                    client.id: int(self.local_epochs)
                    for client in self.selected_clients
                }
                assigned_batch_map = {
                    client.id: int(self.base_batch_size)
                    for client in self.selected_clients
                }
                assigned_lr_map = {
                    client.id: float(self.base_local_learning_rate)
                    for client in self.selected_clients
                }
                self.scheduler.latest_epoch_assignment_reason_json = json.dumps(
                    {
                        "policy": "fixed_local_epochs",
                        "round": int(i),
                        "fixed_local_epochs": int(self.local_epochs),
                    },
                    ensure_ascii=False,
                )
            elif self.local_epoch_policy == "amble":
                (
                    assigned_epoch_map,
                    assigned_batch_map,
                    assigned_lr_map,
                ) = self._assign_amble_epochs_and_batches(
                    self.selected_clients,
                    i,
                )
            else:
                assigned_epoch_map = self.scheduler.assign_epochs(
                    self.selected_clients,
                    i,
                )
                assigned_batch_map = {
                    client.id: int(self.base_batch_size)
                    for client in self.selected_clients
                }
                assigned_lr_map = {
                    client.id: float(self.base_local_learning_rate)
                    for client in self.selected_clients
                }

            self._sync_cuda()
            schedule_assign_time = float(time.time() - schedule_assign_start)
            schedule_assign_mes = self.server_energy_meter.end(
                schedule_assign_window
            )
            schedule_assign_energy_j = self._energy_total_j(
                schedule_assign_mes
            )

            # -------------------------------------------------
            # 3) Client local training
            # -------------------------------------------------
            client_stats = []
            self.active_clients = []
            current_alt_threshold = (
                self._alt_threshold(i)
                if (
                    self.local_epoch_policy == "alt"
                    and bool(self.alt_enabled)
                    and i > 0
                )
                else None
            )

            for client in self.selected_clients:
                local_ep = int(
                    assigned_epoch_map.get(client.id, 1)
                )
                local_bs = int(
                    assigned_batch_map.get(client.id, self.base_batch_size)
                )
                local_lr = float(
                    assigned_lr_map.get(
                        client.id,
                        self.base_local_learning_rate,
                    )
                )

                alt_mode = (
                    self.local_epoch_policy == "alt"
                    and bool(self.alt_enabled)
                    and i > 0
                )

                stat = client.train(
                    global_round=i,
                    local_epochs_override=local_ep,
                    batch_size_override=local_bs,
                    lr_override=local_lr,
                    alt_enabled=alt_mode,
                    alt_threshold=current_alt_threshold,
                )

                stat["global_round"] = i
                client_done(stat)
                client_stats.append(stat)
                self.active_clients.append(client)

            # Preserve auditable per-client pruning/epoch evidence for this
            # ablation; checkpoint boundaries never repeat a training cycle.
            os.makedirs(self.save_folder_name, exist_ok=True)
            with open(os.path.join(self.save_folder_name, "client_round_stats.jsonl"),
                      "a", encoding="utf-8") as ledger:
                for stat in client_stats:
                    ledger.write(json.dumps(stat, ensure_ascii=False) + "\n")

            print(f"[Round {i}] assigned_epoch_map = {assigned_epoch_map}")
            print(f"[Round {i}] active_clients = {[c.id for c in self.active_clients]}")

            if len(self.active_clients) == 0:
                print(f"[Round {i}] no active clients; skip aggregation/update")
                continue

            if self.local_epoch_policy == "amble":
                self._update_amble_profile(client_stats)

            # -------------------------------------------------
            # 4) Prototype aggregation
            # -------------------------------------------------
            self._sync_cuda()
            agg_window = f"server_round_{i}_aggregate"
            agg_start = time.time()
            self.server_energy_meter.begin(agg_window)

            uploaded_proto_map, current_global_protos = self.receive_protos(
                self.active_clients
            )

            self._sync_cuda()
            agg_time = float(time.time() - agg_start)
            agg_mes = self.server_energy_meter.end(agg_window)
            agg_energy_j = self._energy_total_j(agg_mes)

            # -------------------------------------------------
            # 5) Contribution details + scheduler state update
            # -------------------------------------------------
            contribution_scores = {}
            local_scores = {}
            server_fit_scores = {}
            contribution_detail_map = {}

            if self.local_epoch_policy == "ours":
                self._sync_cuda()
                schedule_update_window = f"server_round_{i}_schedule_update"
                schedule_update_start = time.time()
                self.server_energy_meter.begin(schedule_update_window)

                (
                    contribution_scores,
                    local_scores,
                    server_fit_scores,
                    contribution_detail_map,
                ) = self._compute_round_contribution_details(
                    uploaded_proto_map=uploaded_proto_map,
                    current_global_protos=current_global_protos,
                    client_stats=client_stats,
                )

                utility_scores = self.scheduler.update_after_round(
                    client_stats=client_stats,
                    contribution_detail_map=contribution_detail_map,
                    round_idx=i,
                )

                self._sync_cuda()
                schedule_update_time = float(time.time() - schedule_update_start)
                schedule_update_mes = self.server_energy_meter.end(
                    schedule_update_window
                )
                schedule_update_energy_j = self._energy_total_j(
                    schedule_update_mes
                )
            else:
                utility_scores = {
                    str(stat["client_id"]): 0.0
                    for stat in client_stats
                }

            self._print_round_participant_stats(
                round_idx=i,
                client_stats=client_stats,
                contribution_scores=contribution_scores,
                utility_scores=utility_scores,
            )

            round_time = float(time.time() - round_start)
            self.Budget.append(round_time)

            client_energy_j = float(
                sum(float(stat.get("client_energy_j", 0.0)) for stat in client_stats)
            )
            total_assigned_epochs = int(
                sum(
                    int(stat.get("assigned_local_epochs", 0))
                    for stat in client_stats
                )
            )
            total_completed_epochs = int(
                sum(
                    int(stat.get("completed_local_epochs", 0))
                    for stat in client_stats
                )
            )
            num_stopped_early = int(
                sum(
                    int(stat.get("stopped_early", 0))
                    for stat in client_stats
                )
            )

            schedule_energy_j = (
                float(schedule_assign_energy_j)
                + float(schedule_update_energy_j)
            )
            server_total_energy_j = (
                float(schedule_energy_j)
                + float(agg_energy_j)
                + float(eval_energy_j)
            )
            system_total_energy_j = server_total_energy_j + client_energy_j

            self.cumulative_time += round_time
            self.cumulative_client_energy_j += client_energy_j
            self.cumulative_server_schedule_assign_energy_j += schedule_assign_energy_j
            self.cumulative_server_schedule_update_energy_j += schedule_update_energy_j
            self.cumulative_server_schedule_energy_j += schedule_energy_j
            self.cumulative_server_agg_energy_j += agg_energy_j
            self.cumulative_server_eval_energy_j += eval_energy_j
            self.cumulative_server_total_energy_j += server_total_energy_j
            self.cumulative_system_total_energy_j += system_total_energy_j

            cumulative_target_energy_j = (
                self.cumulative_system_total_energy_j
                if self.target_energy_accounting == "system"
                else self.cumulative_client_energy_j
            )
            energy_budget_reached = (
                self.target_client_energy_j > 0.0
                and i >= self.min_rounds_before_energy_stop
                and cumulative_target_energy_j >= self.target_client_energy_j
            )

            round_log = {
                "round": int(i),
                "algorithm": str(self.algorithm),
                "policy": str(self.local_epoch_policy),
                "alt_threshold": (
                    float(current_alt_threshold)
                    if current_alt_threshold is not None
                    else None
                ),

                "round_time_sec": float(round_time),
                "schedule_assign_time_sec": float(schedule_assign_time),
                "schedule_update_time_sec": float(schedule_update_time),
                "schedule_time_sec": float(
                    schedule_assign_time + schedule_update_time
                ),
                "agg_time_sec": float(agg_time),
                "eval_time_sec": float(eval_time),

                "test_acc": test_acc,
                "validation_acc": test_acc,
                "evaluation_split": os.environ.get("EATS_EVAL_SPLIT", "validation"),
                "evaluation_reused_from_stage_boundary": int(cached_boundary is not None),
                "train_loss": train_loss,
                # Evaluation precedes this row's local training. Use this
                # explicit coordinate for energy-to-accuracy analysis.
                "accuracy_cumulative_system_energy_j": (
                    energy_before_round_j + float(eval_energy_j)
                ),
                "completed_training_cycles_at_evaluation": int(i),
                "client_steps_map": json.dumps({
                    str(stat["client_id"]): int(stat.get("num_steps", 0))
                    for stat in client_stats
                }),
                "client_stop_reason_map": json.dumps({
                    str(stat["client_id"]): str(stat.get("stop_reason", "completed"))
                    for stat in client_stats
                }),

                "client_energy_j": float(client_energy_j),
                "server_schedule_assign_energy_j": float(schedule_assign_energy_j),
                "server_schedule_update_energy_j": float(schedule_update_energy_j),
                "server_schedule_energy_j": float(schedule_energy_j),
                "server_agg_energy_j": float(agg_energy_j),
                "server_eval_energy_j": float(eval_energy_j),
                "server_total_energy_j": float(server_total_energy_j),
                "system_total_energy_j": float(system_total_energy_j),

                "cumulative_time_sec": float(self.cumulative_time),
                "cumulative_client_energy_j": float(
                    self.cumulative_client_energy_j
                ),
                "cumulative_server_total_energy_j": float(
                    self.cumulative_server_total_energy_j
                ),
                "cumulative_system_total_energy_j": float(
                    self.cumulative_system_total_energy_j
                ),
                "target_client_energy_j": float(self.target_client_energy_j),
                "target_energy_j": float(self.target_client_energy_j),
                "min_rounds_before_energy_stop": int(
                    self.min_rounds_before_energy_stop
                ),
                "target_energy_accounting": str(self.target_energy_accounting),
                "cumulative_target_energy_j": float(cumulative_target_energy_j),
                "client_energy_budget_reached": int(energy_budget_reached),
                "energy_budget_reached": int(energy_budget_reached),

                "selected_clients": json.dumps(
                    [int(c.id) for c in self.selected_clients],
                    ensure_ascii=False,
                ),
                "active_clients": json.dumps(
                    [int(c.id) for c in self.active_clients],
                    ensure_ascii=False,
                ),
                "assigned_epoch_map": json.dumps(
                    {
                        str(k): int(v)
                        for k, v in assigned_epoch_map.items()
                    },
                    ensure_ascii=False,
                ),
                "assigned_batch_map": json.dumps(
                    {
                        str(k): int(v)
                        for k, v in assigned_batch_map.items()
                    },
                    ensure_ascii=False,
                ),
                "assigned_lr_map": json.dumps(
                    {
                        str(k): float(v)
                        for k, v in assigned_lr_map.items()
                    },
                    ensure_ascii=False,
                ),
                "total_assigned_epochs": int(total_assigned_epochs),
                "total_completed_epochs": int(total_completed_epochs),
                "num_stopped_early": int(num_stopped_early),
                "num_pruned_clients": sum(int(s.get("pruned_this_round", 0)) for s in client_stats),
                "pruning_energy_j": sum(float(s.get("prune_energy_j", 0.0)) for s in client_stats),
                "prune_sparsity_map": json.dumps({str(s["client_id"]): float(s.get("prune_sparsity", 0.0)) for s in client_stats}),

                "contribution_scores": json.dumps(
                    contribution_scores,
                    ensure_ascii=False,
                ),
                "local_scores": json.dumps(
                    local_scores,
                    ensure_ascii=False,
                ),
                "server_fit_scores": json.dumps(
                    server_fit_scores,
                    ensure_ascii=False,
                ),
                "utility_scores": json.dumps(
                    utility_scores,
                    ensure_ascii=False,
                ),
                "contribution_detail_map": json.dumps(
                    contribution_detail_map,
                    ensure_ascii=False,
                ),

                "epoch_assignment_reason": self.scheduler.latest_epoch_assignment_reason_json,
                "epoch_quality_ema": self.scheduler.latest_epoch_quality_ema_json,
                "epoch_gain_ema": self.scheduler.latest_epoch_gain_ema_json,
                "epoch_cost_ema": self.scheduler.latest_epoch_cost_ema_json,
                "knee_debug": getattr(self.scheduler, "latest_knee_debug_json", "{}"),

                "schedule_assign_energy_backend": schedule_assign_mes.get(
                    "backend",
                    "disabled",
                ),
                "schedule_assign_energy_available": int(
                    schedule_assign_mes.get("available", 0)
                ),
                "schedule_assign_gpu_energy_j": self._energy_gpu_json(
                    schedule_assign_mes
                ),

                "schedule_update_energy_backend": schedule_update_mes.get(
                    "backend",
                    "disabled",
                ),
                "schedule_update_energy_available": int(
                    schedule_update_mes.get("available", 0)
                ),
                "schedule_update_gpu_energy_j": self._energy_gpu_json(
                    schedule_update_mes
                ),

                "agg_energy_backend": agg_mes.get("backend", "disabled"),
                "agg_energy_available": int(agg_mes.get("available", 0)),
                "agg_gpu_energy_j": self._energy_gpu_json(agg_mes),

                "eval_energy_backend": eval_mes.get("backend", "disabled"),
                "eval_energy_available": int(eval_mes.get("available", 0)),
                "eval_gpu_energy_j": self._energy_gpu_json(eval_mes),
            }

            self.round_logs.append(round_log)
            self._save_round_logs()

            # 다음 round에서 local/global 비교의 기준으로 사용
            self.prev_global_protos = clone_proto_dict(current_global_protos)

            print(
                f"[Round {i}] "
                f"round_time={round_time:.3f}s | "
                f"eval_time={eval_time:.3f}s | "
                f"agg_time={agg_time:.3f}s | "
                f"schedule_time={schedule_assign_time + schedule_update_time:.3f}s | "
                f"test_acc={test_acc} | "
                f"client_energy={client_energy_j:.6f}J | "
                f"server_energy={server_total_energy_j:.6f}J | "
                f"system_energy={system_total_energy_j:.6f}J | "
                f"cum_client_energy={self.cumulative_client_energy_j:.6f}J | "
                f"cum_system_energy={self.cumulative_system_total_energy_j:.6f}J"
            )

            print("-" * 50, round_time)

            if energy_budget_reached:
                print(
                    f"[Energy budget] accounting={self.target_energy_accounting} | "
                    f"cumulative_target_energy={cumulative_target_energy_j:.6f}J >= "
                    f"target_energy={self.target_client_energy_j:.6f}J; "
                    f"min_rounds_before_energy_stop="
                    f"{self.min_rounds_before_energy_stop}; "
                    f"stopping after round {i}."
                )
                break

            if self.auto_break and self.check_done(
                acc_lss=[self.rs_test_acc],
                top_cnt=self.top_cnt,
            ):
                break

        print("\nBest accuracy.")
        if len(self.rs_test_acc) > 0:
            print(max(self.rs_test_acc))
        else:
            print("No evaluation results.")

        if len(self.Budget) > 1:
            print(sum(self.Budget[1:]) / len(self.Budget[1:]))
        elif len(self.Budget) == 1:
            print(self.Budget[0])

        self._save_round_logs()
        self.save_results()

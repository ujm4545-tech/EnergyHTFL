import copy
import json
import math
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from flcore.clients.clientbase import Client, load_item, save_item
from flcore.pruner.prune_ProtoChannel import ProtoChannelPruner
from flcore.pruner.wrapper import ProtoPruneAdapter
from utils.energy_utils import EnergyMeter
from utils.proto_utils import (
    aggregate_proto_dicts,
    clone_proto_dict,
    score_proto_dict_against_reference,
)


class clientProtopru(Client):
    """
    Common FedProto client for all five ablation arms.

    Supports:
      - fixed local epochs
      - Ours server-side adaptive epoch assignment
      - optional ALT step-level early stopping
    """

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

        self.loss_mse = nn.MSELoss()
        self.lamda = args.lamda

        # Only EATS changes its diagnostic alignment metric to signed Eq. (9).
        # Task/prototype training losses and baseline ALT thresholds stay intact.
        self.paper_eats_alignment = (
            str(getattr(args, "local_epoch_policy", "ours")).lower() == "ours"
        )

        self.alt_enabled = bool(getattr(args, "alt_enabled", False))
        self.alt_min_local_epochs = max(
            0,
            int(getattr(args, "alt_min_local_epochs", 0)),
        )

        self.enable_energy_measurement = bool(
            getattr(args, "enable_energy_measurement", 0)
        )
        self.normalize_proto_loss = bool(
            getattr(args, "normalize_proto_loss", 0)
        )
        self.normalize_proto_eval = bool(
            getattr(args, "normalize_proto_eval", 0)
        )
        self.proto_loss_warmup_rounds = max(
            0,
            int(getattr(args, "proto_loss_warmup_rounds", 0)),
        )
        self.enable_finite_checks = bool(getattr(args, "enable_finite_checks", 0))

        self.enable_proto_pruning = bool(getattr(args, "enable_proto_pruning", 0))
        self.prune_start = int(getattr(args, "prune_start", 2))
        self.prune_interval = int(getattr(args, "prune_interval", 2))
        self.prune_ratio = float(getattr(args, "prune_ratio", 0.1))
        self.prune_max = float(getattr(args, "prune_max", 0.8))
        self.prune_arch = str(getattr(args, "prune_arch", "multi"))
        self.prune_criterion = str(getattr(args, "prune_criterion", "protochannel"))
        self.prune_batches = int(getattr(args, "prune_batches", 5))
        self.prune_when = str(getattr(args, "prune_when", "before"))
        self._round_counter = 0
        self.pruner = None
        if self.enable_proto_pruning:
            if self.prune_when != "before":
                raise ValueError("This controlled ablation supports PASP Before only")
            if self.prune_start < 1 or self.prune_interval < 1 or not 0 < self.prune_ratio < 1:
                raise ValueError("Invalid PASP schedule or pruning ratio")
            if self.prune_batches < 1:
                raise ValueError("PASP needs at least one importance batch")
            init_model = load_item(self.role, "model", self.save_folder_name)
            self.pruner = ProtoChannelPruner(
                ProtoPruneAdapter(init_model),
                proto_dim=int(args.feature_dim), arch=self.prune_arch,
                min_channels=8, min_channel_divisor=4,
                num_importance_batches=self.prune_batches,
            )
            # Clients persist full models on disk; retain only channel metadata
            # between calls so 50 clients do not pin 50 models in GPU memory.
            self.pruner.model = None

    def _apply_pasp_before_training(self, model, trainloader, global_protos):
        """Physical PASP; round numbers here are human 1-based (2, 4, ...).

        No-BN CNNs explicitly remain unchanged. The caller creates SGD after
        surgery, so its parameters refer to the new channel tensors.
        """
        n_before = int(sum(p.numel() for p in model.parameters()))
        stat = {
            "pruning_enabled": int(self.enable_proto_pruning),
            "pruning_supported": 0, "pruned_this_round": 0,
            "prune_sparsity": 0.0, "prune_energy_j": 0.0,
            "prune_time_sec": 0.0, "prune_energy_available": 0,
            "prune_energy_backend": "disabled", "prune_gpu_energy_j": {},
            "parameters_before_prune": n_before, "parameters_after_prune": n_before,
            "prune_group_count": 0, "prune_when": self.prune_when,
            "human_round": int(self._round_counter), "prune_log": [],
            "prune_status": "disabled",
        }
        if self.pruner is None:
            return stat
        self.pruner.model = ProtoPruneAdapter(model)
        groups = self.pruner.channel_summary()
        stat.update(pruning_supported=int(bool(groups)), prune_group_count=len(groups),
                    prune_sparsity=float(self.pruner.sparsity_ratio()))
        if not groups:
            # Original HtFE-img-4 FedAvgCNN has no BN; do not silently insert BN.
            stat["prune_status"] = "no_supported_bn_groups"
            self.pruner.model = None
            return stat
        if (self._round_counter < self.prune_start or
                (self._round_counter - self.prune_start) % self.prune_interval):
            stat["prune_status"] = "not_scheduled"
            self.pruner.model = None
            return stat
        # Historical PASP uses an average-sparsity pre-step threshold.
        # The pruner itself retains max(8, original_channels // 4) channels.
        if self.pruner.sparsity_ratio() >= self.prune_max:
            stat["prune_status"] = "at_mean_sparsity_limit"
            self.pruner.model = None
            return stat
        if not global_protos:
            raise RuntimeError("Scheduled PASP requires aggregated global prototypes")

        meter = EnergyMeter(device=self.device, enabled=self.enable_energy_measurement)
        window = f"client_{self.id}_round_{self._round_counter}_pasp"
        self._sync_cuda()
        started = time.time()
        meter.begin(window)
        try:
            logs = self.pruner.step(
                dataloader=trainloader, device=torch.device(self.device),
                global_protos=global_protos, criterion=self.prune_criterion,
                prune_ratio=self.prune_ratio,
            )
            self._sync_cuda()
        except Exception:
            # An actual pruning error must not turn a PASP run into a baseline.
            meter.end(window)
            raise
        measured = meter.end(window)
        energy = float(measured.get("total_energy_j", 0.0))
        available = int(measured.get("available", 0))
        if self.enable_energy_measurement and (
                available != 1 or not math.isfinite(energy) or energy <= 0):
            raise RuntimeError(f"Invalid PASP energy measurement: {measured}")
        n_after = int(sum(p.numel() for p in model.parameters()))
        stat.update(
            pruned_this_round=int(n_after < n_before),
            prune_sparsity=float(self.pruner.sparsity_ratio()),
            prune_energy_j=energy if available else 0.0,
            prune_time_sec=float(time.time() - started),
            prune_energy_available=available,
            prune_energy_backend=measured.get("backend", "disabled"),
            prune_gpu_energy_j={str(k): float(v) for k, v in measured.get("gpu_energy_j", {}).items()},
            parameters_after_prune=n_after,
            prune_log=[{"name": x.name, "channels_before": int(x.channels_before),
                        "channels_after": int(x.channels_after)} for x in logs],
            prune_status="pruned" if n_after < n_before else "at_channel_floor",
        )
        self.pruner.model = None
        return stat

    def _sync_cuda(self):
        if torch.cuda.is_available() and "cuda" in str(self.device):
            torch.cuda.synchronize()

    def _log_invalid_epoch_profile(self, global_round, epoch, quality,
                                   epoch_time_sec, measurement, stage):
        """Print actual failed observations; never repair or replace them.

        Called only on an invalid observation, outside the energy window.
        Nonfinite floats are represented as strings to keep the log valid JSON.
        """
        def json_safe(value):
            if isinstance(value, float) and not math.isfinite(value):
                return repr(value)
            if isinstance(value, dict):
                return {str(key): json_safe(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [json_safe(item) for item in value]
            return value

        record = {
            "event": "invalid_epoch_profile",
            "stage": stage,
            "client_id": int(self.id),
            "round": None if global_round is None else int(global_round),
            "epoch": int(epoch),
            "q": quality,
            "c_j": measurement.get("total_energy_j"),
            "epoch_time_before_meter_end_sec": float(epoch_time_sec),
            "measurement": measurement,
        }
        print("[EATS_INVALID_EPOCH_PROFILE] " +
              json.dumps(json_safe(record), allow_nan=False, sort_keys=True),
              flush=True)

    def _safe_load_item(self, role, item_name):
        try:
            return load_item(role, item_name, self.save_folder_name)
        except Exception:
            return None

    def _load_train_data_with_override(self, batch_size_override=None):
        if batch_size_override is None:
            return self.load_train_data()

        old_bs = self.batch_size
        self.batch_size = int(batch_size_override)
        trainloader = self.load_train_data()
        self.batch_size = old_bs
        return trainloader

    def _move_proto_dict_to_device(self, proto_dict):
        if proto_dict is None:
            return None

        out = {}
        for label, proto in proto_dict.items():
            if isinstance(proto, list):
                out[label] = proto
            else:
                if (
                    not self.enable_finite_checks
                    or torch.isfinite(proto).all().item()
                ):
                    out[label] = proto.to(self.device)
        return out

    def _model_state_is_finite(self, model):
        if not self.enable_finite_checks:
            return True

        for value in model.state_dict().values():
            if (
                torch.is_tensor(value)
                and torch.is_floating_point(value)
                and not torch.isfinite(value).all().item()
            ):
                return False
        return True

    def _proto_alignment_loss(self, rep, proto_new):
        if self.normalize_proto_loss:
            return self.loss_mse(
                F.normalize(rep, p=2, dim=1, eps=1e-12),
                F.normalize(proto_new, p=2, dim=1, eps=1e-12),
            )

        return self.loss_mse(proto_new, rep)

    def _proto_distance(self, rep, proto):
        if self.normalize_proto_eval:
            rep = F.normalize(rep.flatten(), p=2, dim=0, eps=1e-12)
            proto = F.normalize(proto.flatten(), p=2, dim=0, eps=1e-12)

        return self.loss_mse(rep, proto)

    def _expand_singleton_batch_for_batchnorm(self, x, y):
        if int(y.shape[0]) != 1:
            return x, y

        y = y.repeat(2)

        if isinstance(x, list):
            x = list(x)
            x[0] = x[0].repeat((2,) + (1,) * (x[0].dim() - 1))
            return x, y

        x = x.repeat((2,) + (1,) * (x.dim() - 1))
        return x, y

    def train(
        self,
        global_round=None,
        local_epochs_override=None,
        batch_size_override=None,
        lr_override=None,
        alt_enabled=False,
        alt_threshold=None,
    ):
        trainloader = self._load_train_data_with_override(batch_size_override)

        assigned_batch_size = (
            int(batch_size_override)
            if batch_size_override is not None
            else int(self.batch_size)
        )

        model = load_item(self.role, "model", self.save_folder_name)
        model = model.to(self.device)

        # Important:
        # round 0에서는 이전 실험에서 남은 stale global_protos를 사용하지 않음.
        if (
            global_round is None
            or int(global_round) == 0
            or int(global_round) <= self.proto_loss_warmup_rounds
        ):
            global_protos = None
        else:
            global_protos = self._safe_load_item("Server", "global_protos")

        global_protos = self._move_proto_dict_to_device(global_protos)

        self._round_counter = (int(global_round) + 1 if global_round is not None
                               else self._round_counter + 1)
        prune_stat = self._apply_pasp_before_training(model, trainloader, global_protos)

        assigned_learning_rate = (
            float(lr_override)
            if lr_override is not None
            else float(self.learning_rate)
        )

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=assigned_learning_rate,
        )

        alt_active = bool(alt_enabled) or bool(self.alt_enabled)

        model.train()

        energy_meter = EnergyMeter(
            device=self.device,
            enabled=self.enable_energy_measurement,
        )

        protos = defaultdict(list)

        epoch_time_history_sec = []
        epoch_energy_history_j = []
        epoch_energy_available_history = []
        epoch_flops_history_gflops = []
        epoch_alignment_history = []
        epoch_alignment_valid_history = []
        epoch_marginal_alignment_gain = []
        epoch_trace = []

        assigned_local_epochs = int(
            local_epochs_override
            if local_epochs_override is not None
            else self.local_epochs
        )
        assigned_local_epochs = max(1, assigned_local_epochs)

        if self.train_slow:
            upper = max(2, assigned_local_epochs // 2 + 1)
            assigned_local_epochs = np.random.randint(1, upper)

        self._sync_cuda()
        start_time = time.time()

        completed_local_epochs = 0
        actual_local_steps = 0

        stopped_early = 0
        stop_reason = "completed"
        stop_epoch = None
        stop_step = None
        stop_alignment = None
        stop_threshold = (
            float(alt_threshold) if alt_threshold is not None else None
        )

        train_pred_loss_weighted_sum = 0.0
        train_pred_loss_sq_weighted_sum = 0.0
        train_pred_sample_count = 0

        energy_backend = "disabled"
        energy_available = 0
        client_energy_by_gpu_j = defaultdict(float)
        trainable_param_count = float(
            sum(p.numel() for p in model.parameters() if p.requires_grad)
        )

        for ep in range(assigned_local_epochs):
            epoch_start = time.time()
            epoch_protos = defaultdict(list)
            epoch_sample_count = 0

            epoch_window = f"client_{self.id}_round_{global_round}_ep_{ep + 1}"
            energy_meter.begin(epoch_window)

            should_stop_training = False

            for x, y in trainloader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)
                x, y = self._expand_singleton_batch_for_batchnorm(x, y)

                if self.train_slow:
                    time.sleep(0.1 * np.abs(np.random.rand()))

                rep = model.base(x)

                if (
                    self.enable_finite_checks
                    and not torch.isfinite(rep).all().item()
                ):
                    stopped_early = 1
                    stop_reason = "nonfinite_representation"
                    stop_epoch = int(ep + 1)
                    stop_step = int(actual_local_steps + 1)
                    should_stop_training = True
                    break

                output = model.head(rep)

                if (
                    self.enable_finite_checks
                    and not torch.isfinite(output).all().item()
                ):
                    stopped_early = 1
                    stop_reason = "nonfinite_output"
                    stop_epoch = int(ep + 1)
                    stop_step = int(actual_local_steps + 1)
                    should_stop_training = True
                    break

                pred_loss = self.loss(output, y)
                loss = pred_loss

                batch_size_now = int(y.shape[0])
                epoch_sample_count += batch_size_now
                pred_loss_scalar = float(pred_loss.detach().item())

                train_pred_loss_weighted_sum += pred_loss_scalar * batch_size_now
                train_pred_loss_sq_weighted_sum += (
                    pred_loss_scalar ** 2
                ) * batch_size_now
                train_pred_sample_count += batch_size_now

                if global_protos is not None:
                    proto_new = copy.deepcopy(rep.detach())

                    for idx, yy in enumerate(y):
                        y_c = yy.item()
                        if y_c in global_protos and not isinstance(global_protos[y_c], list):
                            proto_new[idx, :] = global_protos[y_c].data

                    loss += self._proto_alignment_loss(rep, proto_new) * self.lamda

                if (
                    self.enable_finite_checks
                    and not torch.isfinite(loss).all().item()
                ):
                    stopped_early = 1
                    stop_reason = "nonfinite_loss"
                    stop_epoch = int(ep + 1)
                    stop_step = int(actual_local_steps + 1)
                    should_stop_training = True
                    break

                for idx, yy in enumerate(y):
                    y_c = yy.item()
                    proto_vec = rep[idx, :].detach().data
                    if (
                        not self.enable_finite_checks
                        or torch.isfinite(proto_vec).all().item()
                    ):
                        protos[y_c].append(proto_vec)
                        epoch_protos[y_c].append(proto_vec)

                optimizer.zero_grad()
                loss.backward()

                bad_grad = False
                if self.enable_finite_checks:
                    for param in model.parameters():
                        if (
                            param.grad is not None
                            and not torch.isfinite(param.grad).all().item()
                        ):
                            bad_grad = True
                            break

                if bad_grad:
                    stopped_early = 1
                    stop_reason = "nonfinite_gradient"
                    stop_epoch = int(ep + 1)
                    stop_step = int(actual_local_steps + 1)
                    should_stop_training = True
                    break

                optimizer.step()

                actual_local_steps += 1

                if (
                    self.enable_finite_checks
                    and not self._model_state_is_finite(model)
                ):
                    stopped_early = 1
                    stop_reason = "nonfinite_model_state"
                    stop_epoch = int(ep + 1)
                    stop_step = int(actual_local_steps)
                    should_stop_training = True
                    break

                alt_can_stop = (
                    alt_active
                    and global_protos is not None
                    and alt_threshold is not None
                    and int(ep) >= int(self.alt_min_local_epochs)
                )

                if alt_can_stop:
                    was_training = model.training
                    model.eval()
                    with torch.no_grad():
                        post_step_rep = model.base(x)
                    if was_training:
                        model.train()

                    if (
                        self.enable_finite_checks
                        and not torch.isfinite(post_step_rep).all().item()
                    ):
                        stopped_early = 1
                        stop_reason = "nonfinite_post_step_representation"
                        stop_epoch = int(ep + 1)
                        stop_step = int(actual_local_steps)
                        should_stop_training = True
                        break

                    step_align_score = self._score_step_proto_alignment(
                        rep=post_step_rep,
                        y=y,
                        global_protos=global_protos,
                    )

                    if step_align_score is not None and float(step_align_score) < float(alt_threshold):
                        stopped_early = 1
                        stop_reason = "alt_similarity_below_threshold"
                        stop_epoch = int(ep + 1)
                        stop_step = int(actual_local_steps)
                        stop_alignment = float(step_align_score)
                        stop_threshold = float(alt_threshold)
                        should_stop_training = True
                        break

            epoch_time_sec = float(time.time() - epoch_start)
            epoch_time_history_sec.append(epoch_time_sec)

            epoch_mes = energy_meter.end(epoch_window)
            energy_backend = epoch_mes["backend"]
            energy_available = int(epoch_mes["available"])
            epoch_energy_available_history.append(energy_available)

            if energy_available == 1:
                epoch_energy_j = float(epoch_mes["total_energy_j"])
                epoch_energy_history_j.append(epoch_energy_j)

                for gpu_idx, e_j in epoch_mes.get("gpu_energy_j", {}).items():
                    client_energy_by_gpu_j[gpu_idx] += float(e_j)
            else:
                epoch_energy_j = 0.0
                epoch_energy_history_j.append(epoch_energy_j)

            invalid_epoch_energy = self.paper_eats_alignment and (
                energy_available != 1
                or not math.isfinite(epoch_energy_j)
                or epoch_energy_j <= 0
            )
            if invalid_epoch_energy:
                # Alignment has not been computed yet. Preserve the raw meter
                # result (including time/padding/error) before later validation.
                self._log_invalid_epoch_profile(
                    global_round, ep + 1, None, epoch_time_sec, epoch_mes,
                    stage="energy_before_alignment",
                )

            # Lightweight FLOPs proxy for scheduler ablation: parameter touches
            # scale by model size and processed samples without adding profiling passes.
            epoch_flops_history_gflops.append(
                float(2.0 * trainable_param_count * float(epoch_sample_count) / 1e9)
            )

            if should_stop_training:
                completed_local_epochs = int(ep + 1)
                epoch_trace.append(
                    {
                        "epoch": int(ep + 1),
                        "alignment": None,
                        "epoch_similarity": None,
                        "delta_alignment": None,
                        "delta_energy_j": float(epoch_energy_j),
                        "delta_time_sec": float(epoch_time_sec),
                        "partial_epoch": 1,
                        "stop_reason": stop_reason,
                        "stop_step": stop_step,
                    }
                )
                break

            epoch_proto_dict = clone_proto_dict(
                aggregate_proto_dicts([epoch_protos])
            )

            if global_protos is not None and epoch_proto_dict is not None and len(epoch_proto_dict) > 0:
                align_score = score_proto_dict_against_reference(
                    epoch_proto_dict,
                    global_protos,
                    signed=self.paper_eats_alignment,
                )
            else:
                # The first round has no global reference. Record q=0 as an
                # explicit bootstrap convention, not a measured correspondence.
                align_score = 0.0

            alignment_has_reference = bool(
                global_protos and epoch_proto_dict
                and set(epoch_proto_dict).intersection(global_protos)
            )
            epoch_alignment_valid_history.append(alignment_has_reference)
            epoch_similarity = float(align_score) if self.paper_eats_alignment else float(max(0.0, align_score))

            if self.paper_eats_alignment and (
                invalid_epoch_energy or not math.isfinite(epoch_similarity)
            ):
                self._log_invalid_epoch_profile(
                    global_round, ep + 1, epoch_similarity, epoch_time_sec,
                    epoch_mes, stage="completed_epoch_profile",
                )

            epoch_alignment_history.append(epoch_similarity)

            # 이름은 기존 logging 호환성을 위해 유지.
            # 현재 의미는 "epoch별 prototype similarity"임.
            epoch_marginal_alignment_gain.append(epoch_similarity)

            epoch_trace.append(
                {
                    "epoch": int(ep + 1),
                    "alignment": float(epoch_similarity),
                    "epoch_similarity": float(epoch_similarity),
                    "delta_alignment": None,
                    "delta_energy_j": float(epoch_energy_j),
                    "delta_time_sec": float(epoch_time_sec),
                    "partial_epoch": 0,
                    "alignment_has_reference": alignment_has_reference,
                    "alignment_bootstrap_zero": not alignment_has_reference,
                }
            )

            completed_local_epochs = int(ep + 1)

        self._sync_cuda()
        local_train_time = float(time.time() - start_time)

        if self.paper_eats_alignment:
            # Do not report a complete measured profile if an earlier epoch's
            # meter failed but the final epoch's meter happened to succeed.
            energy_available = int(bool(epoch_energy_available_history) and all(epoch_energy_available_history))

        if energy_available == 1:
            client_energy_j = float(np.sum(epoch_energy_history_j))
        else:
            client_energy_j = 0.0

        training_energy_j = client_energy_j
        client_energy_j += float(prune_stat["prune_energy_j"])
        client_energy_by_gpu_j = defaultdict(float, {
            str(k): float(v) for k, v in client_energy_by_gpu_j.items()
        })
        for gpu_idx, energy in prune_stat["prune_gpu_energy_j"].items():
            client_energy_by_gpu_j[gpu_idx] += float(energy)
        client_energy_by_gpu_j = dict(client_energy_by_gpu_j)

        if train_pred_sample_count > 0:
            train_pred_loss_mean = float(
                train_pred_loss_weighted_sum / max(train_pred_sample_count, 1)
            )
            train_pred_loss_rms = float(
                np.sqrt(
                    train_pred_loss_sq_weighted_sum
                    / max(train_pred_sample_count, 1)
                )
            )
        else:
            train_pred_loss_mean = 0.0
            train_pred_loss_rms = 0.0

        save_item(
            aggregate_proto_dicts([protos]),
            self.role,
            "protos",
            self.save_folder_name,
        )
        model_state_finite = self._model_state_is_finite(model)
        if model_state_finite:
            save_item(model, self.role, "model", self.save_folder_name)
        else:
            stopped_early = 1
            stop_reason = "nonfinite_model_state_not_saved"

        self.train_time_cost["num_rounds"] += 1
        self.train_time_cost["total_cost"] += local_train_time + prune_stat["prune_time_sec"]

        return {
            **prune_stat,
            "client_id": self.id,
            "train_time_sec": local_train_time,
            "local_total_time_sec": local_train_time + prune_stat["prune_time_sec"],
            "training_energy_j": training_energy_j,
            "client_energy_j": client_energy_j,
            "client_energy_by_gpu_j": client_energy_by_gpu_j,
            "energy_backend": energy_backend,
            "energy_available": energy_available,

            "train_samples": self.train_samples,
            "assigned_local_epochs": assigned_local_epochs,
            "completed_local_epochs": completed_local_epochs,
            "assigned_batch_size": assigned_batch_size,
            "assigned_learning_rate": assigned_learning_rate,
            "num_epochs": completed_local_epochs,
            "num_steps": actual_local_steps,
            "train_mode": "epochs",

            "stopped_early": int(stopped_early),
            "stop_reason": stop_reason,
            "stop_epoch": stop_epoch,
            "stop_step": stop_step,
            "stop_alignment": stop_alignment,
            "stop_threshold": stop_threshold,
            "alt_min_local_epochs": int(self.alt_min_local_epochs),

            "epoch_time_history_sec": epoch_time_history_sec,
            "epoch_energy_history_j": epoch_energy_history_j,
            "epoch_energy_available_history": epoch_energy_available_history,
            "epoch_flops_history_gflops": epoch_flops_history_gflops,
            "epoch_alignment_history": epoch_alignment_history,
            "epoch_alignment_valid_history": epoch_alignment_valid_history,
            "epoch_alignment_definition": "signed_cosine_over_one_plus_distance" if self.paper_eats_alignment else "legacy_shifted_cosine_over_one_plus_distance",
            "epoch_marginal_alignment_gain": epoch_marginal_alignment_gain,
            "epoch_trace": epoch_trace,

            "train_pred_loss_mean": train_pred_loss_mean,
            "train_pred_loss_rms": train_pred_loss_rms,
            "train_pred_sample_count": int(train_pred_sample_count),
            "model_state_finite": int(model_state_finite),
        }

    def test_metrics(self):
        testloader = self.load_test_data()

        model = load_item(self.role, "model", self.save_folder_name)
        model = model.to(self.device)

        global_protos = self._safe_load_item("Server", "global_protos")
        global_protos = self._move_proto_dict_to_device(global_protos)

        model.eval()

        test_acc = 0
        test_num = 0

        if global_protos is not None:
            with torch.no_grad():
                for x, y in testloader:
                    if isinstance(x, list):
                        x[0] = x[0].to(self.device)
                    else:
                        x = x.to(self.device)
                    y = y.to(self.device)

                    rep = model.base(x)

                    output = float("inf") * torch.ones(
                        y.shape[0],
                        self.num_classes,
                    ).to(self.device)

                    for idx, r in enumerate(rep):
                        for label, proto in global_protos.items():
                            if not isinstance(proto, list):
                                output[idx, label] = self._proto_distance(r, proto)

                    test_acc += (
                        torch.sum(torch.argmin(output, dim=1) == y)
                    ).item()
                    test_num += y.shape[0]

            return test_acc, test_num, 0

        return 0, 1e-5, 0

    def _score_step_proto_alignment(self, rep, y, global_protos):
        if global_protos is None:
            return None

        batch_protos = defaultdict(list)

        for idx, yy in enumerate(y):
            label = yy.item()
            if label in global_protos and not isinstance(global_protos[label], list):
                batch_protos[label].append(rep[idx, :].detach())

        if len(batch_protos) == 0:
            return None

        batch_proto_dict = clone_proto_dict(aggregate_proto_dicts([batch_protos]))
        if batch_proto_dict is None or len(batch_proto_dict) == 0:
            return None

        return float(
            score_proto_dict_against_reference(
                batch_proto_dict,
                global_protos,
            )
        )

    def train_metrics(self):
        trainloader = self.load_train_data()

        model = load_item(self.role, "model", self.save_folder_name)
        model = model.to(self.device)

        global_protos = self._safe_load_item("Server", "global_protos")
        global_protos = self._move_proto_dict_to_device(global_protos)

        model.eval()

        train_num = 0
        losses = 0.0

        with torch.no_grad():
            for x, y in trainloader:
                if isinstance(x, list):
                    x[0] = x[0].to(self.device)
                else:
                    x = x.to(self.device)
                y = y.to(self.device)

                rep = model.base(x)
                output = model.head(rep)
                loss = self.loss(output, y)

                if global_protos is not None:
                    proto_new = copy.deepcopy(rep.detach())

                    for idx, yy in enumerate(y):
                        y_c = yy.item()
                        if y_c in global_protos and not isinstance(global_protos[y_c], list):
                            proto_new[idx, :] = global_protos[y_c].data

                    loss += self.loss_mse(proto_new, rep) * self.lamda

                train_num += y.shape[0]
                losses += loss.item() * y.shape[0]

        return losses, train_num

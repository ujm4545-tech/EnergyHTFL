# utils/energy_utils.py
import os
import time
import warnings
import json
import math
from pathlib import Path
import torch
from utils.gpu_identity import verify_gpu_identity


def _parse_first_gpu_index(value):
    if value is None:
        return None
    value = str(value).strip()
    if not value or value.lower() in {"all", "none", "void"}:
        return None
    first = value.split(",")[0].strip()
    if first.isdigit():
        return int(first)
    return None


def _select_zeus_gpu_index():
    explicit = _parse_first_gpu_index(os.environ.get("ZEUS_GPU_INDEX"))
    if explicit is not None:
        return explicit, "ZEUS_GPU_INDEX"

    # Zeus already remaps CUDA_VISIBLE_DEVICES; its index is CUDA-logical.
    return int(torch.cuda.current_device()), "torch.current_device"


class EnergyMeter:
    """
    GPU energy meter wrapper.
    - preferred backend: ZeusMonitor
    - logs GPU energy in Joules
    """
    def __init__(self, device, enabled=False):
        self.device = str(device)
        self.enabled = bool(enabled) and torch.cuda.is_available() and ("cuda" in self.device)
        self.available = False
        self.backend = "disabled"
        self.monitor = None
        self.error = ""
        self._window_start_time = {}
        self.strict = os.environ.get("HTFL_ENERGY_STRICT", "0") == "1"
        self.window_log_path = os.environ.get("HTFL_ENERGY_WINDOW_LOG", "").strip()
        try:
            self.min_window_sec = max(
                0.0,
                float(os.environ.get("ENERGY_METER_MIN_WINDOW_SEC", "0.0")),
            )
        except Exception:
            self.min_window_sec = 0.0

        if not self.enabled:
            if enabled:
                raise RuntimeError("GPU energy was requested but the training CUDA device is unavailable")
            return

        try:
            from zeus.monitor import ZeusMonitor
            gpu_idx, gpu_idx_source = _select_zeus_gpu_index()
            self.monitor = ZeusMonitor(gpu_indices=[gpu_idx])
            self.available = True
            self.backend = "zeus"
            print(
                f"[EnergyMeter] enabled: backend=zeus, gpu={gpu_idx}, "
                f"source={gpu_idx_source}, torch_device={torch.cuda.current_device()}, "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '')}, "
                f"min_window_sec={self.min_window_sec}"
            )
        except Exception as e:
            self.error = str(e)
            self.backend = "unavailable"
            warnings.warn(
                f"[EnergyMeter] ZeusMonitor init failed. Energy logging disabled. Error: {self.error}"
            )
        if not self.available:
            raise RuntimeError(f"Required training energy backend unavailable: {self.error}")
        # Verify in the actual training process: main.py or another module may
        # have changed visibility after a separate launcher preflight passed.
        import pynvml
        expected_uuid = os.environ.get("HTFL_EXPECTED_GPU_UUID")
        if expected_uuid is None:
            # Standalone invocations still require Torch/Zeus UUID agreement.
            pynvml.nvmlInit()
            try:
                expected_uuid = pynvml.nvmlDeviceGetUUID(self.monitor.gpus.gpus[0].handle)
            finally:
                pynvml.nvmlShutdown()
        self.gpu_identity = verify_gpu_identity(torch, pynvml, self.monitor, expected_uuid)

    def begin(self, name: str):
        if not self.available or self.monitor is None:
            if getattr(self, "strict", False):
                error = self.error or "Energy meter is unavailable"
                self._write_window_log(name, "begin_failed", self._unavailable_result(error))
                raise RuntimeError(f"Required energy window '{name}' cannot begin: {error}")
            return
        try:
            self.monitor.begin_window(name)
            # QPC on Windows; monotonic() uses the much coarser GetTickCount64
            # in Python 3.11. This clock controls padding, never joules.
            self._window_start_time[str(name)] = time.perf_counter()
        except Exception as e:
            self.available = False
            self.error = str(e)
            self._window_start_time.pop(str(name), None)
            self._write_window_log(name, "begin_failed", self._unavailable_result(self.error))
            if getattr(self, "strict", False):
                raise RuntimeError(f"Required energy begin_window('{name}') failed: {self.error}") from e
            warnings.warn(
                f"[EnergyMeter] begin_window('{name}') failed. Energy logging disabled. Error: {self.error}"
            )

    def _unavailable_result(self, error):
        return {
            "available": 0,
            "backend": self.backend,
            "time_sec": 0.0,
            "total_energy_j": 0.0,
            "gpu_energy_j": {},
            "padded_time_sec": 0.0,
            "padding_requested_sec": 0.0,
            "padding_actual_sec": 0.0,
            "raw_elapsed_sec": None,
            "error": str(error),
        }

    def _write_window_log(self, name, event, result):
        """Append after closing the meter window, so logging is not measured."""
        path = getattr(self, "window_log_path", "")
        if not path:
            return
        record = {
            "schema_version": 1,
            "event": event,
            "window_name": str(name),
            "pid": os.getpid(),
            "wall_timestamp_sec": time.time(),
            "device": self.device,
            "gpu_identity": getattr(self, "gpu_identity", None),
            "minimum_window_sec": self.min_window_sec,
            "strict": getattr(self, "strict", False),
            **result,
        }

        def json_safe(value):
            if isinstance(value, float) and not math.isfinite(value):
                return repr(value)  # Retain invalid readings without invalid JSON.
            if isinstance(value, dict):
                return {str(k): json_safe(v) for k, v in value.items()}
            if isinstance(value, (list, tuple)):
                return [json_safe(v) for v in value]
            return value

        try:
            destination = Path(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(json_safe(record), ensure_ascii=False, allow_nan=False) + "\n")
        except Exception as exc:
            if getattr(self, "strict", False):
                raise RuntimeError(f"Required energy-window log failed: {destination}") from exc
            warnings.warn(f"[EnergyMeter] Could not append energy-window log: {exc}")

    def end(self, name: str):
        """
        Returns:
            {
                "available": 0/1,
                "backend": str,
                "time_sec": float,
                "total_energy_j": float,
                "gpu_energy_j": {gpu_idx: joules, ...},
                "padded_time_sec": float,  # Compatibility alias: requested sleep.
                "padding_requested_sec": float,
                "padding_actual_sec": float,
                "raw_elapsed_sec": float or None,  # Synchronized, before padding.
                "error": str,
            }
        """
        if not self.available or self.monitor is None:
            result = self._unavailable_result(self.error or "Energy meter is unavailable")
            self._write_window_log(name, "end_failed", result)
            if getattr(self, "strict", False):
                raise RuntimeError(f"Required energy window '{name}' cannot end: {result['error']}")
            return result

        result = self._unavailable_result("")
        failure = None
        try:
            start_time = self._window_start_time.pop(str(name), None)
            if start_time is None:
                raise RuntimeError(f"Energy window '{name}' has no matching successful begin")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = max(0.0, time.perf_counter() - start_time)
            result["raw_elapsed_sec"] = elapsed
            if elapsed < self.min_window_sec:
                requested = float(self.min_window_sec - elapsed)
                result["padded_time_sec"] = requested
                result["padding_requested_sec"] = requested
                sleep_start = time.perf_counter()
                time.sleep(requested)
                result["padding_actual_sec"] = max(0.0, time.perf_counter() - sleep_start)

            mes = self.monitor.end_window(name)
            gpu_energy = getattr(mes, "gpu_energy", {}) or {}
            gpu_energy = {int(k): float(v) for k, v in gpu_energy.items()}
            total_energy_j = float(getattr(mes, "total_energy", sum(gpu_energy.values())))
            time_sec = float(getattr(mes, "time", 0.0))

            result.update({
                "available": 1,
                "backend": self.backend,
                "time_sec": time_sec,
                "total_energy_j": total_energy_j,
                "gpu_energy_j": gpu_energy,
                "error": "",
            })
            if not math.isfinite(total_energy_j) or total_energy_j < 0 or not math.isfinite(time_sec) or time_sec < 0:
                raise ValueError(f"Invalid measured GPU energy/time: {total_energy_j} J, {time_sec} s")
            if any(not math.isfinite(value) or value < 0 for value in gpu_energy.values()):
                raise ValueError(f"Invalid per-GPU measured energy: {gpu_energy}")
            if getattr(self, "strict", False) and (total_energy_j <= 0 or time_sec <= 0):
                raise ValueError(f"Required positive measured GPU energy/time: {total_energy_j} J, {time_sec} s")
        except Exception as e:
            failure = e
            self.available = False
            self.error = str(e)
            self._window_start_time.pop(str(name), None)
            # Keep any obtained counter readings in the audit record, including
            # zero/invalid readings. Do not manufacture positive joules.
            result.update(available=0, error=self.error)
        self._write_window_log(name, "end_failed" if failure else "end", result)
        if failure is not None:
            if getattr(self, "strict", False):
                raise RuntimeError(f"Required energy end_window('{name}') failed: {self.error}") from failure
            warnings.warn(f"[EnergyMeter] end_window('{name}') failed. Energy logging disabled. Error: {self.error}")
        return result

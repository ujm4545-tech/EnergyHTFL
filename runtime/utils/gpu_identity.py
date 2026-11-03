"""Verify CUDA and Zeus measure the same physical GPU before training."""
import ctypes
import ctypes.util
from pathlib import Path
import uuid as uuid_module


def canonical_gpu_uuid(value):
    if value is None:
        raise RuntimeError("GPU UUID is unavailable; cannot verify energy-device identity")
    if isinstance(value, bytes):
        if len(value) == 16:
            return str(uuid_module.UUID(bytes=value))
        value = value.decode("ascii")
    text = str(value).strip()
    if text.upper().startswith("GPU-"):
        text = text[4:]
    try:
        return str(uuid_module.UUID(text))
    except ValueError as exc:
        raise RuntimeError(f"Invalid GPU UUID representation: {value!r}") from exc


def torch_logical_uuid(torch_module):
    value = getattr(torch_module.cuda.get_device_properties(0), "uuid", None)
    if value is not None:
        return canonical_gpu_uuid(value)
    # Torch 2.5 builds may lack the UUID property. Ask the already initialized
    # CUDA runtime about its logical device 0, independently of NVML numbering.
    class CudaUUID(ctypes.Structure):
        _fields_ = [("value", ctypes.c_ubyte * 16)]

    package = Path(torch_module.__file__).resolve().parent
    candidates = [ctypes.util.find_library("cudart"), "libcudart.so.12", "libcudart.so",
                  "/usr/local/cuda/lib64/libcudart.so"]
    candidates += [str(path) for directory in (
        package / "lib", package.parent / "nvidia/cuda_runtime/lib"
    ) for path in directory.glob("libcudart.so*")]
    failures = []
    for name in dict.fromkeys(name for name in candidates if name):
        try:
            runtime = ctypes.CDLL(name)
            function = runtime.cudaDeviceGetUuid
            function.argtypes = [ctypes.POINTER(CudaUUID), ctypes.c_int]
            function.restype = ctypes.c_int
            result = CudaUUID()
            code = function(ctypes.byref(result), 0)
            if code != 0:
                raise RuntimeError(f"CUDA error {code}")
            return canonical_gpu_uuid(bytes(result.value))
        except (OSError, AttributeError, RuntimeError) as exc:
            failures.append(f"{name}: {exc}")
    raise RuntimeError("Cannot independently resolve CUDA logical GPU UUID: " + "; ".join(failures))


def verify_gpu_identity(torch_module, pynvml_module, monitor, requested_uuid):
    expected = canonical_gpu_uuid(requested_uuid)
    torch_uuid = torch_logical_uuid(torch_module)
    indices = list(getattr(monitor, "gpu_indices", []))
    if indices != [0]:
        raise RuntimeError(f"Zeus must monitor only logical GPU 0, got {indices}")
    # Inspect the actual installed Zeus mapping, rather than assuming that the
    # environment variable was interpreted the same way by CUDA and NVML.
    devices = getattr(getattr(monitor, "gpus", None), "gpus", None)
    if devices is None or len(devices) != 1 or not hasattr(devices[0], "handle"):
        raise RuntimeError("Cannot verify installed Zeus logical-to-NVML GPU mapping")
    pynvml_module.nvmlInit()
    try:
        zeus_uuid = canonical_gpu_uuid(pynvml_module.nvmlDeviceGetUUID(devices[0].handle))
    finally:
        pynvml_module.nvmlShutdown()
    if expected != torch_uuid or expected != zeus_uuid:
        raise RuntimeError(
            f"GPU identity mismatch: requested NVML={expected}, CUDA logical 0={torch_uuid}, Zeus={zeus_uuid}"
        )
    return {"requested_nvml_uuid": expected, "torch_uuid": torch_uuid,
            "zeus_uuid": zeus_uuid, "zeus_nvml_index": int(devices[0].gpu_index),
            "zeus_logical_indices": indices, "verified": True}



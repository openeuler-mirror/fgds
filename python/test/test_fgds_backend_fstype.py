# SPDX-License-Identifier: Apache-2.0

"""Regression tests for FgdsBackend filesystem type detection."""

import importlib.util
import io
import logging
import sys
import types
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
BACKEND_PATH = ROOT / "python" / "fgds_backend" / "fgds_backend.py"


def _install_module(name: str, **attrs):
    if name in sys.modules:
        return sys.modules[name]
    parts = name.split(".")
    for i in range(1, len(parts)):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            pkg = types.ModuleType(parent)
            pkg.__path__ = []
            sys.modules[parent] = pkg
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    sys.modules[name] = mod
    return mod


def _install_stubs():
    if "torch" not in sys.modules:
        torch = _install_module("torch")

        class Size(tuple):
            def __new__(cls, iterable=()):
                return super().__new__(cls, iterable)

        class Tensor:
            pass

        class Device:
            def __init__(self, value):
                self.value = value

        torch.half = "F16"
        torch.bfloat16 = "BF16"
        torch.float32 = "F32"
        torch.float64 = "F64"
        torch.uint8 = "U8"
        torch.uint16 = "U16"
        torch.uint32 = "U32"
        torch.uint64 = "U64"
        torch.int8 = "I8"
        torch.int16 = "I16"
        torch.int32 = "I32"
        torch.int64 = "I64"
        torch.float8_e4m3fn = "F8E4M3FN"
        torch.float8_e5m2 = "F8E5M2"
        torch.Size = Size
        torch.Tensor = Tensor
        torch.dtype = type("dtype", (), {})
        torch.device = Device
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            current_device=lambda: 0,
        )

        def inference_mode():
            def decorator(fn):
                return fn

            return decorator

        torch.inference_mode = inference_mode

    if "aiofile" not in sys.modules:
        _install_module("aiofile", async_open=None)

    class MemoryFormat:
        KV_2LTD = "KV_2LTD"

        def __init__(self, value):
            self.value = value

    class AllocatorBackendInterface:
        def __init__(self, *args, **kwargs):
            pass

    if "lmcache" not in sys.modules:
        _install_module(
            "lmcache.logging",
            init_logger=lambda name: logging.getLogger(name),
        )
        _install_module(
            "lmcache.utils",
            CacheEngineKey=type("CacheEngineKey", (), {}),
            DiskCacheMetadata=type("DiskCacheMetadata", (), {}),
            _lmcache_nvtx_annotate=lambda fn: fn,
            parse_cache_key=lambda value: value,
        )
        _install_module("lmcache.v1.config", LMCacheEngineConfig=type("LMCacheEngineConfig", (), {}))
        _install_module(
            "lmcache.v1.memory_allocators.gpu_memory_allocator",
            GPUMemoryAllocator=type("GPUMemoryAllocator", (), {}),
        )
        _install_module(
            "lmcache.v1.memory_management",
            MemoryFormat=MemoryFormat,
            MemoryObj=type("MemoryObj", (), {}),
        )
        _install_module(
            "lmcache.v1.metadata",
            LMCacheMetadata=type("LMCacheMetadata", (), {}),
        )
        _install_module(
            "lmcache.v1.storage_backend.abstract_backend",
            AllocatorBackendInterface=AllocatorBackendInterface,
        )


def _load_backend_module():
    _install_stubs()
    spec = importlib.util.spec_from_file_location(
        "fgds_backend_fstype_under_test", BACKEND_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_get_fstype_respects_mount_point_boundary():
    module = _load_backend_module()
    mounts = "\n".join(
        [
            "/dev/sda1 / ext4 rw,relatime 0 0",
            "tmpfs /data tmpfs rw,nosuid,nodev 0 0",
        ]
    )
    with mock.patch("builtins.open", side_effect=lambda *a, **k: io.StringIO(mounts)):
        assert module.get_fstype("/") == "ext4"
        assert module.get_fstype("/data") == "tmpfs"
        assert module.get_fstype("/data/cache") == "tmpfs"
        assert module.get_fstype("/data2/cache") == "ext4"
        assert module.get_fstype("/database") == "ext4"


def test_overlay_fstype_auto_disables_fgds(tmp_path, monkeypatch):
    module = _load_backend_module()
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    mounts = "\n".join(
        [
            "/dev/sda1 / ext4 rw,relatime 0 0",
            f"overlay {tmp_path} overlay rw,nosuid,nodev 0 0",
        ]
    )

    class Config:
        fgds_path = str(cache_dir)
        extra_config = {}

        def get_extra_config_value(self, key, default=None):
            return default

    class DummyFuture:
        def result(self, timeout=None):
            return None

    def fake_run_coroutine_threadsafe(coro, loop):
        coro.close()
        return DummyFuture()

    class FakeFgdsDriver:
        def __init__(self, device_id):
            self.device_id = device_id

    fake_fgds = types.ModuleType("fgds")
    fake_fgds.FgdsDriver = FakeFgdsDriver
    monkeypatch.setitem(sys.modules, "fgds", fake_fgds)
    monkeypatch.setattr(module, "_load_gpu_memcpy", lambda: object())
    monkeypatch.setattr(
        module.FgdsBackend,
        "initialize_allocator",
        lambda self, config, metadata: types.SimpleNamespace(base_pointer=None),
    )
    monkeypatch.setattr(
        module.asyncio, "run_coroutine_threadsafe", fake_run_coroutine_threadsafe
    )

    with mock.patch("builtins.open", side_effect=lambda *a, **k: io.StringIO(mounts)):
        backend = module.FgdsBackend(
            config=Config(), metadata=object(), loop=object(), dst_device="cuda:0"
        )
    try:
        assert backend.fstype == "overlay"
        assert backend.use_fgds is False
    finally:
        if backend._thread_pool is not None:
            backend._thread_pool.shutdown(wait=True)

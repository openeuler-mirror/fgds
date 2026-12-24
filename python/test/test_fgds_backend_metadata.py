# SPDX-License-Identifier: Apache-2.0

"""Regression tests for FgdsBackend metadata persistence lookup."""

from collections import OrderedDict
import importlib.util
import json
import os
import struct
import sys
import threading
import types
from pathlib import Path

import logging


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

    class CacheEngineKey:
        def __init__(self, chunk_hash, key_str):
            self.chunk_hash = chunk_hash
            self.key_str = key_str

        def to_string(self):
            return self.key_str

    class DiskCacheMetadata:
        def __init__(
            self, filename, size, shape, dtype, extra_metadata, fmt
        ):
            self.filename = filename
            self.size = size
            self.shape = shape
            self.dtype = dtype
            self.extra_metadata = extra_metadata
            self.fmt = fmt

    class MemoryFormat:
        KV_2LTD = "KV_2LTD"

        def __init__(self, value):
            self.value = value

    if "lmcache" not in sys.modules:
        _install_module(
            "lmcache.logging",
            init_logger=lambda name: logging.getLogger(name),
        )
        _install_module(
            "lmcache.utils",
            CacheEngineKey=CacheEngineKey,
            DiskCacheMetadata=DiskCacheMetadata,
            _lmcache_nvtx_annotate=lambda fn: fn,
            parse_cache_key=lambda value: CacheEngineKey(value, value),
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
            AllocatorBackendInterface=type("AllocatorBackendInterface", (), {}),
        )


def _load_backend_module():
    _install_stubs()
    spec = importlib.util.spec_from_file_location(
        "fgds_backend_under_test", BACKEND_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_metadata(path: Path):
    meta = {
        "kvcache": {
            "dtype": "F16",
            "shape": [4],
            "data_offsets": [0, 8],
            "fmt": "KV_2LTD",
            "__metadata__": {"lmcache_version": "1"},
        }
    }
    payload = json.dumps(meta).encode("utf-8")
    max_meta = 4096 - 8
    payload += b" " * (max_meta - len(payload))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(payload)) + payload)


def test_contains_reads_persisted_metadata(tmp_path):
    module = _load_backend_module()
    backend = module.FgdsBackend.__new__(module.FgdsBackend)
    backend.fgds_path = str(tmp_path)
    backend.data_suffix = module._DATA_FILE_SUFFIX
    backend.hot_lock = threading.Lock()
    backend.hot_cache = OrderedDict()
    backend.metadata_dirs = set()
    backend._use_noatime = False

    key = module.CacheEngineKey("abcd1234", "vllm@test@key")
    data_path, subdir_key, _, _ = backend._key_to_path(key)
    _write_metadata(Path(data_path + module._METADATA_FILE_SUFFIX))

    assert backend.contains(key) is True
    assert key in backend.hot_cache
    assert subdir_key in backend.metadata_dirs
    assert backend.hot_cache[key].size == 8

import contextlib
import gc
import warnings
import weakref
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

import comfy_aimdo.control as aimdo
from comfy.cli_args import args as cli_args

if torch.cuda.is_available():
    if aimdo.lib is None:
        aimdo.init("cuda")
    if aimdo.lib is not None and not aimdo.devctxs:
        aimdo.init_device(0)
else:
    cli_args.cpu = True

import comfy_aimdo.host_buffer
import comfy_aimdo.model_vbar
import comfy.memory_management as memory_management
import comfy.model_management as model_management
import comfy.model_patcher as model_patcher
import comfy.model_prefetch as model_prefetch


def _make_mock_dynamic_loaded(
    device,
    vbar_size=0,
    non_vbar_size=0,
    model_size=1024**3,
    active=False,
    has_graph=False,
    on_detach=None,
):
    inner = nn.Module()
    inner.linear = nn.Linear(4, 4)
    inner.dynamic_pins = {device: {"active": active}}
    if has_graph:
        inner.linear._comfy_graph = {"graph": Mock(), "signatures": []}

    patcher = Mock()
    patcher.model = inner
    patcher.is_dynamic.return_value = True
    patcher.reclaimable_dynamic_size.return_value = vbar_size
    patcher.loaded_size.return_value = vbar_size + non_vbar_size
    patcher.model_size.return_value = model_size
    patcher.has_cuda_graphs.side_effect = lambda: model_prefetch.has_model_graphs(inner)
    patcher.load_device = device
    patcher.offload_device = torch.device("cpu")
    patcher.parent = None

    def detach(unpatch_all=True):
        if unpatch_all:
            for m in inner.modules():
                model_prefetch._drop_graph(m)
            if on_detach is not None:
                on_detach(patcher, unpatch_all)
        return inner

    patcher.detach.side_effect = detach

    loaded = model_management.LoadedModel(patcher)
    loaded.device = device
    loaded.real_model = weakref.ref(inner)
    loaded.model_finalizer = Mock()
    return loaded, patcher, inner


def test_get_free_memory_excludes_private_pool_unallocated_only(monkeypatch):
    device = torch.device("cuda:0")
    gib = 1024**3
    stats = {
        "active_bytes.all.current": 3 * gib,
        "reserved_bytes.all.current": 8 * gib,
        "reserved_bytes_by_private_pools.1_0.all.current": 4 * gib,
    }
    snapshot = [
        {"device": 0, "segment_pool_id": (0, 0), "total_size": 4 * gib, "active_size": 1 * gib},
        {"device": 0, "segment_pool_id": (1, 0), "total_size": 4 * gib, "active_size": 2 * gib},
        {"device": 1, "segment_pool_id": (2, 0), "total_size": 6 * gib, "active_size": 0},
    ]
    monkeypatch.setattr(model_management, "is_intel_xpu", lambda: False)
    monkeypatch.setattr(model_management, "is_ascend_npu", lambda: False)
    monkeypatch.setattr(model_management, "is_mlu", lambda: False)
    monkeypatch.setattr(model_management.torch.cuda, "memory_stats", lambda dev: stats)
    monkeypatch.setattr(model_management.torch.cuda, "memory_snapshot", lambda: snapshot)
    monkeypatch.setattr(model_management.torch.cuda, "mem_get_info", lambda dev: (10 * gib, 22 * gib))

    free_total, free_torch = model_management.get_free_memory(device, torch_free_too=True)
    assert free_torch == 3 * gib
    assert free_total == 13 * gib

    # Missing private segments in snapshot must return 0 unallocated (never double-subtract active bytes).
    monkeypatch.setattr(model_management.torch.cuda, "memory_snapshot", lambda: [])
    free_total_empty, free_torch_empty = model_management.get_free_memory(device, torch_free_too=True)
    assert free_torch_empty == 5 * gib
    assert free_total_empty == 15 * gib

    # Fast path without private-pool counters must not invoke memory_snapshot.
    stats_no_private = {"active_bytes.all.current": 2 * gib, "reserved_bytes.all.current": 6 * gib}
    monkeypatch.setattr(model_management.torch.cuda, "memory_stats", lambda dev: stats_no_private)
    monkeypatch.setattr(
        model_management.torch.cuda,
        "memory_snapshot",
        lambda: (_ for _ in ()).throw(AssertionError("memory_snapshot must not run without private pools")),
    )
    free_total_plain, free_torch_plain = model_management.get_free_memory(device, torch_free_too=True)
    assert free_torch_plain == 4 * gib
    assert free_total_plain == 14 * gib


def test_free_memory_for_dynamic_defers_graph_scan_and_evicts_graph_holders_only(monkeypatch):
    device = torch.device("cuda:0")
    gib = 1024**3
    state = {"free": 2 * gib, "emptied": 0, "free_queries": 0}

    def get_free(dev=None, torch_free_too=False):
        state["free_queries"] += 1
        return (state["free"], 0) if torch_free_too else state["free"]

    def release_graph_a(patcher, unpatch_all):
        state["free"] += 4 * gib

    def release_graph_b(patcher, unpatch_all):
        state["free"] += 8 * gib

    # Graphless models sort BEFORE graph holders under original (-offloaded_memory, refcount, model_memory).
    loaded_plain, patcher_plain, _ = _make_mock_dynamic_loaded(device, vbar_size=2 * gib, model_size=12 * gib)
    loaded_non_vbar, patcher_non_vbar, _ = _make_mock_dynamic_loaded(
        device, vbar_size=0, non_vbar_size=1 * gib, model_size=12 * gib,
    )
    loaded_graph_a, patcher_graph_a, inner_a = _make_mock_dynamic_loaded(
        device, vbar_size=3 * gib, model_size=8 * gib, has_graph=True, on_detach=release_graph_a,
    )
    loaded_graph_b, patcher_graph_b, inner_b = _make_mock_dynamic_loaded(
        device, vbar_size=1 * gib, model_size=4 * gib, has_graph=True, on_detach=release_graph_b,
    )
    loaded_graph_c, patcher_graph_c, inner_c = _make_mock_dynamic_loaded(
        device, vbar_size=1 * gib, model_size=2 * gib, has_graph=True,
    )

    monkeypatch.setattr(
        model_management,
        "current_loaded_models",
        [loaded_plain, loaded_non_vbar, loaded_graph_a, loaded_graph_b, loaded_graph_c],
    )
    monkeypatch.setattr(model_management, "DISABLE_SMART_MEMORY", False)
    monkeypatch.setattr(model_management, "get_free_memory", get_free)
    monkeypatch.setattr(model_management, "soft_empty_cache", lambda *a, **kw: state.__setitem__("emptied", state["emptied"] + 1))

    # When memory_required <= free after VBAR credit, has_cuda_graphs() must not be scanned at all.
    unloaded_fast = model_management.free_memory(8 * gib, device, for_dynamic=True)
    assert unloaded_fast == []
    assert patcher_plain.has_cuda_graphs.call_count == 0
    assert patcher_graph_a.has_cuda_graphs.call_count == 0

    state["free_queries"] = 0
    # Pass 1 credits VBAR only: 13 - (2 + 0 + 3 + 1 + 1) = 6 GiB > 2 GiB free.
    # Evicting graph_a frees +4 GiB (free=6 GiB), restoring 3 GiB VBAR credit makes memory_required=9 GiB > 6 GiB,
    # so graph_b also evicts (free=14 GiB, memory_required=10 GiB <= 14 GiB). graph_c, non_vbar, and plain stay loaded.
    unloaded = model_management.free_memory(13 * gib, device, for_dynamic=True)
    assert unloaded == [loaded_graph_a, loaded_graph_b]
    assert model_management.current_loaded_models == [loaded_plain, loaded_non_vbar, loaded_graph_c]
    assert not hasattr(inner_a.linear, "_comfy_graph")
    assert not hasattr(inner_b.linear, "_comfy_graph")
    assert hasattr(inner_c.linear, "_comfy_graph")
    patcher_plain.detach.assert_not_called()
    patcher_non_vbar.detach.assert_not_called()
    patcher_graph_c.detach.assert_not_called()
    assert state["emptied"] == 2
    # Only initial check + 2 post-eviction refreshes (zero Pass-1 queries and zero queries on graphless models).
    assert state["free_queries"] == 3


def test_free_memory_for_dynamic_protected_owner_never_evicts_unrelated_idle_model(monkeypatch):
    device = torch.device("cuda:0")
    gib = 1024**3
    loaded_kept, patcher_kept, _ = _make_mock_dynamic_loaded(device, vbar_size=0, has_graph=True)
    loaded_active, patcher_active, _ = _make_mock_dynamic_loaded(device, vbar_size=0, active=True, has_graph=True)
    loaded_idle, patcher_idle, _ = _make_mock_dynamic_loaded(device, vbar_size=4 * gib, model_size=10 * gib)

    monkeypatch.setattr(model_management, "current_loaded_models", [loaded_kept, loaded_active, loaded_idle])
    monkeypatch.setattr(model_management, "DISABLE_SMART_MEMORY", False)
    monkeypatch.setattr(model_management, "get_free_memory", lambda dev=None, torch_free_too=False: (1 * gib, 0) if torch_free_too else 1 * gib)
    monkeypatch.setattr(model_management, "soft_empty_cache", lambda *a, **kw: None)

    unloaded = model_management.free_memory(30 * gib, device, keep_loaded=[loaded_kept], for_dynamic=True)
    assert unloaded == []
    assert model_management.current_loaded_models == [loaded_kept, loaded_active, loaded_idle]
    patcher_kept.detach.assert_not_called()
    patcher_active.detach.assert_not_called()
    patcher_idle.detach.assert_not_called()


def test_free_memory_for_dynamic_does_not_credit_non_vbar_loaded_weights(monkeypatch):
    device = torch.device("cuda:0")
    gib = 1024**3
    state = {"free": 2 * gib}

    def release_non_vbar(patcher, unpatch_all):
        state["free"] += 6 * gib

    loaded_forced, patcher_forced, _ = _make_mock_dynamic_loaded(
        device, vbar_size=0, non_vbar_size=6 * gib, model_size=6 * gib, has_graph=True, on_detach=release_non_vbar,
    )
    loaded_idle, patcher_idle, _ = _make_mock_dynamic_loaded(
        device, vbar_size=0, non_vbar_size=512 * 1024, model_size=6 * gib, has_graph=False,
    )
    monkeypatch.setattr(model_management, "current_loaded_models", [loaded_idle, loaded_forced])
    monkeypatch.setattr(model_management, "DISABLE_SMART_MEMORY", False)
    monkeypatch.setattr(model_management, "get_free_memory", lambda dev=None, torch_free_too=False: (state["free"], 0) if torch_free_too else state["free"])
    monkeypatch.setattr(model_management, "soft_empty_cache", lambda *a, **kw: None)

    unloaded = model_management.free_memory(6 * gib, device, for_dynamic=True)
    assert unloaded == [loaded_forced]
    assert model_management.current_loaded_models == [loaded_idle]
    patcher_forced.detach.assert_called_once_with(True)
    patcher_idle.detach.assert_not_called()


def test_unpatch_sync_failure_preserves_storage_and_reset_failure_preserves_bookkeeping(monkeypatch):
    device = torch.device("cuda:1")
    monkeypatch.setattr(comfy_aimdo.host_buffer, "HostBuffer", lambda *args, **kwargs: SimpleNamespace(size=0))

    # 1. Sync failure must propagate before dropping graphs or releasing VBAR/RAM storage.
    m_sync = nn.Module()
    m_sync.a = nn.Linear(4, 4)
    m_sync.device = torch.device("cpu")
    m_sync.model_loaded_weight_memory = 0
    p_sync = model_patcher.ModelPatcherDynamic(m_sync, load_device=device, offload_device=torch.device("cpu"))
    monkeypatch.setattr(p_sync, "_vbar_get", lambda create=False: None)
    sync_events = []

    @contextlib.contextmanager
    def fake_ctx_sync(dev):
        sync_events.append(("ctx_enter", dev))
        try:
            yield
        finally:
            sync_events.append(("ctx_exit", dev))

    monkeypatch.setattr(model_management, "cuda_device_context", fake_ctx_sync)
    monkeypatch.setattr(model_management, "synchronize", lambda: (_ for _ in ()).throw(RuntimeError("sync boom")))
    monkeypatch.setattr(p_sync, "partially_unload", lambda dev, mem: sync_events.append(("unload_vbar",)) or 0)
    monkeypatch.setattr(p_sync, "partially_unload_ram", lambda mem: sync_events.append(("unload_ram",)) or 0)
    g_sync = Mock()
    m_sync.a._comfy_graph = {"graph": g_sync, "signatures": []}

    with pytest.raises(RuntimeError, match="sync boom"):
        p_sync.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=True)
    assert hasattr(m_sync.a, "_comfy_graph")
    g_sync.reset.assert_not_called()
    assert sync_events == [("ctx_enter", device), ("ctx_exit", device)]

    # 2. Reset failure: drop remaining graphs + unload VBAR/RAM before re-raising, and keep unpatch_weights=False untouched.
    model = nn.Module()
    model.a = nn.Linear(4, 4)
    model.b = nn.Linear(4, 4)
    model.device = torch.device("cpu")
    model.model_loaded_weight_memory = 0
    patcher = model_patcher.ModelPatcherDynamic(model, load_device=device, offload_device=torch.device("cpu"))
    monkeypatch.setattr(patcher, "_vbar_get", lambda create=False: None)

    events = []
    monkeypatch.setattr(model_management, "cuda_device_context", fake_ctx_sync)
    sync_events.clear()
    monkeypatch.setattr(model_management, "synchronize", lambda: events.append(("sync",)))
    monkeypatch.setattr(patcher, "partially_unload", lambda dev, mem: events.append(("unload_vbar",)) or 0)
    monkeypatch.setattr(patcher, "partially_unload_ram", lambda mem: events.append(("unload_ram",)) or 0)

    g1, g2 = Mock(), Mock()
    g1.reset.side_effect = lambda: (events.append(("reset_a",)), (_ for _ in ()).throw(RuntimeError("reset boom")))
    g2.reset.side_effect = lambda: events.append(("reset_b",))
    model.a._comfy_graph = {"graph": g1, "signatures": []}
    model.b._comfy_graph = {"graph": g2, "signatures": []}

    patcher.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=False)
    assert hasattr(model.a, "_comfy_graph") and hasattr(model.b, "_comfy_graph")
    assert events == []

    with pytest.raises(RuntimeError, match="reset boom"):
        patcher.unpatch_model(device_to=torch.device("cpu"), unpatch_weights=True)
    assert not hasattr(model.a, "_comfy_graph") and not hasattr(model.b, "_comfy_graph")
    assert sync_events == [("ctx_enter", device), ("ctx_exit", device)]
    assert events == [("sync",), ("reset_a",), ("reset_b",), ("unload_vbar",), ("unload_ram",)]

    # 3. Two-model unload failure in free_memory(for_dynamic=False) must still pop the earlier unloaded model.
    loaded_ok, _, _ = _make_mock_dynamic_loaded(device, vbar_size=0, model_size=4 * 1024**3)
    loaded_fail, patcher_fail, _ = _make_mock_dynamic_loaded(device, vbar_size=0, model_size=1 * 1024**3)
    patcher_fail.detach.side_effect = RuntimeError("second unload boom")

    monkeypatch.setattr(model_management, "current_loaded_models", [loaded_ok, loaded_fail])
    monkeypatch.setattr(model_management, "DISABLE_SMART_MEMORY", True)
    monkeypatch.setattr(model_management, "soft_empty_cache", lambda *a, **kw: None)

    with pytest.raises(RuntimeError, match="second unload boom"):
        model_management.free_memory(1e30, device, for_dynamic=False)
    # loaded_ok (larger model_offloaded_memory) unloaded first and must be popped so cleanup_models_gc() stays valid.
    assert model_management.current_loaded_models == [loaded_fail]
    model_management.cleanup_models_gc()


class _TinyDynamicModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(512, 512, dtype=torch.bfloat16)
        self.device = torch.device("cpu")
        self.model_loaded_weight_memory = 0


def _capture_graph(device, mib=512, retain_output=True):
    stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        warm = torch.empty(1, device=device)
        del warm
    torch.cuda.current_stream(device).wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    elems = (mib * 1024 * 1024) // 4
    retained = None
    with torch.cuda.graph(graph, stream=stream):
        if retain_output:
            tmp = torch.empty(elems // 2, device=device, dtype=torch.float32)
            tmp.fill_(1.0)
            retained = torch.empty(elems // 2, device=device, dtype=torch.float32)
            retained.copy_(tmp)
            del tmp
        else:
            tmp = torch.empty(elems, device=device, dtype=torch.float32)
            tmp.fill_(1.0)
            del tmp
    torch.cuda.synchronize()
    return graph, retained


@pytest.fixture
def cuda_aimdo_dynamic_models(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    native_aimdo = (
        aimdo.lib is not None
        and bool(aimdo.devctxs)
        and comfy_aimdo.host_buffer.lib is not None
        and comfy_aimdo.model_vbar.lib is not None
    )
    if not native_aimdo:
        pytest.skip("Native comfy-aimdo DynamicVRAM required")

    device = torch.device("cuda:0")
    monkeypatch.setattr(memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(model_management, "current_loaded_models", [])
    monkeypatch.setattr(model_management, "DISABLE_SMART_MEMORY", False)
    created = []

    def factory():
        model = _TinyDynamicModel()
        patcher = model_patcher.ModelPatcherDynamic(model, load_device=device, offload_device=torch.device("cpu"))
        model_management.load_models_gpu([patcher])
        loaded = model_management.current_loaded_models[0]
        model.dynamic_pins[device]["active"] = False
        created.append((patcher, model))
        return loaded, patcher, model

    try:
        yield device, factory
    finally:
        model_management.current_loaded_models.clear()
        for patcher, model in created:
            for m in model.modules():
                model_prefetch._drop_graph(m)
            patcher.detach(True)
            vbar = getattr(model, "dynamic_vbars", {}).pop(device, None)
            if vbar is not None:
                vbar.close()
        created.clear()
        gc.collect()
        model_management.soft_empty_cache()


def test_cuda_get_free_memory_keeps_default_cache_with_active_private_pool(cuda_aimdo_dynamic_models):
    device, _ = cuda_aimdo_dynamic_models
    if torch.cuda.get_allocator_backend() != "native":
        pytest.skip("Private pool stats require native CUDA caching allocator")

    mib = 1024**2
    model_management.soft_empty_cache()
    graph, out = _capture_graph(device, mib=512, retain_output=True)
    default_active = None
    try:
        default_active = torch.empty((64 * mib) // 4, device=device, dtype=torch.float32)
        default_cached = torch.empty((512 * mib) // 4, device=device, dtype=torch.float32)
        del default_cached
        _, free_torch = model_management.get_free_memory(device, torch_free_too=True)
        assert 480 * mib <= free_torch <= 544 * mib
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            graph.reset()
        del graph, out, default_active
        gc.collect()
        model_management.soft_empty_cache()


def test_cuda_graph_evicted_after_async_replay_and_vram_recovered(cuda_aimdo_dynamic_models):
    device, make_model = cuda_aimdo_dynamic_models
    backend = torch.cuda.get_allocator_backend()
    _, patcher_a, model_a = make_model()
    loaded_idle, _, model_idle = make_model()
    model_management.soft_empty_cache()

    free_before, _ = torch.cuda.mem_get_info(device)
    graph, out = _capture_graph(device, mib=512, retain_output=(backend == "native"))
    entry = {"graph": graph, "signatures": []}
    if out is not None:
        entry["out"] = out
    model_a.linear._comfy_graph = entry
    del graph, out, entry
    model_management.soft_empty_cache()

    free_with_graph, _ = torch.cuda.mem_get_info(device)
    if backend == "native":
        assert free_before - free_with_graph >= 450 * 1024**2
        assert free_before - model_management.get_free_memory(device) >= 450 * 1024**2

    # Replay asynchronously immediately before free_memory() (no intermediate synchronize/empty_cache).
    model_a.linear._comfy_graph["graph"].replay()
    need_bytes = free_before + 128 * 1024**2 if backend != "native" else free_before - 128 * 1024**2
    unloaded = model_management.free_memory(need_bytes, device, for_dynamic=True)
    torch.cuda.synchronize()
    free_after, _ = torch.cuda.mem_get_info(device)

    assert len(unloaded) == 1
    assert unloaded[0].model is patcher_a
    assert model_management.current_loaded_models == [loaded_idle]
    assert not hasattr(model_a.linear, "_comfy_graph")
    assert not hasattr(model_idle.linear, "_comfy_graph")
    if backend == "native":
        stats = torch.cuda.memory_stats(device)
        priv_bytes = sum(v for k, v in stats.items() if k.startswith("reserved_bytes_by_private_pools.") and k.endswith(".all.current"))
        assert priv_bytes == 0
        assert free_after - free_with_graph >= 450 * 1024**2

    model_management.load_models_gpu([patcher_a])
    assert len(model_management.current_loaded_models) == 2


def test_cuda_keep_loaded_graph_owner_protects_both_self_and_unrelated_idle(cuda_aimdo_dynamic_models):
    device, make_model = cuda_aimdo_dynamic_models
    backend = torch.cuda.get_allocator_backend()
    loaded_kept, _, model_kept = make_model()
    loaded_idle, _, _ = make_model()
    model_management.soft_empty_cache()

    free_before, _ = torch.cuda.mem_get_info(device)
    graph, out = _capture_graph(device, mib=512, retain_output=(backend == "native"))
    entry = {"graph": graph, "signatures": []}
    if out is not None:
        entry["out"] = out
    model_kept.linear._comfy_graph = entry
    del graph, out, entry
    model_management.soft_empty_cache()

    unloaded = model_management.free_memory(free_before + 128 * 1024**2, device, keep_loaded=[loaded_kept], for_dynamic=True)
    assert unloaded == []
    assert {id(m) for m in model_management.current_loaded_models} == {id(loaded_kept), id(loaded_idle)}
    assert hasattr(model_kept.linear, "_comfy_graph")

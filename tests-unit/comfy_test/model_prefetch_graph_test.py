import contextlib
import threading
import weakref
from types import SimpleNamespace

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

import comfy.model_prefetch as prefetch
from comfy.text_encoders.llama import get_graph_owner


class _AllocationGraph:
    def __init__(self, physical_bytes=0, rogue_count=0):
        self.physical_bytes = physical_bytes
        self.rogue_count = rogue_count
        self.pushes = 0

    def push(self):
        self.pushes += 1

    def pop(self):
        return False


def test_dummy_owners_share_one_allocation_recorder(monkeypatch):
    created, released = [], []

    def record(*_args):
        graph = _AllocationGraph()
        created.append(graph)
        return graph

    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {})
    monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda device: SimpleNamespace(device=torch.device("cuda", 0)))
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(prefetch.comfy_aimdo.malloc_graph, "record", record)
    module = torch.nn.Module()
    owners = {key: {} for key in (8, 16)}
    for key in (8, 16, 8, 16):
        with prefetch.malloc_graph_scope(torch.device("cuda")):
            graph = prefetch.MALLOC_GRAPHS[threading.get_ident()]
            owner = get_graph_owner(module, owners[key])
            if not hasattr(owner, "_comfy_graph"):
                owner._comfy_graph = {
                    "graph": SimpleNamespace(reset=lambda key=key: released.append(key))}
                graph._comfy_cuda_graph_modules.add(owner)
    assert len(created) == 1
    assert created[0].pushes == 3
    prefetch.cleanup_malloc_graph()
    assert sorted(released) == [8, 16]
    assert all(not hasattr(owners[key][module], "_comfy_graph") for key in owners)
    assert prefetch.MALLOC_GRAPHS == {}


def test_dummy_owner_tracks_real_allocation_without_registering_weights():
    module = torch.nn.Linear(2, 2)
    owners = {}
    owner = get_graph_owner(module, owners)
    assert owner._v_block is None
    module._v_block = object()
    assert get_graph_owner(module, owners) is owner
    assert owner._v_block is module._v_block
    module._v_block = object()
    assert get_graph_owner(module, owners)._v_block is module._v_block
    assert list(owner.parameters()) == []
    assert list(owner.children()) == []
    assert get_graph_owner(module, None) is module
    assert get_graph_owner(module, {}) is not owner


@pytest.mark.parametrize("active", [False, True])
def test_dummy_owners_warm_replay_invalidate_and_cleanup_independently(monkeypatch, active):
    device = torch.device("cuda")
    module = torch.nn.Module()
    module._v_block = "weights"
    owners = {key: get_graph_owner(module, {}) for key in (8, 16)}
    captured, executed, released = [], [], []
    residency = ["original"]
    stream = SimpleNamespace(wait_stream=lambda other: None)
    allocation = SimpleNamespace(
        _comfy_active=True, _comfy_cuda_graph_modules=weakref.WeakSet(), rogue_count=0, abort=lambda: None,
        iterate=lambda scope: False, pause=lambda **kwargs: None, resume=lambda **kwargs: None,
        use_stream=lambda stream: contextlib.nullcontext())

    def capture():
        graph = SimpleNamespace(replays=0, resets=0)

        def replay():
            graph.replays += 1

        def reset():
            graph.resets += 1

        graph.replay, graph.reset = replay, reset
        captured.append(graph)
        return graph

    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {threading.get_ident(): allocation})
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(prefetch, "PREFETCH_QUEUES", [])
    monkeypatch.setattr(prefetch, "GRAPH_WARMED_MODULES", weakref.WeakSet())
    monkeypatch.setattr(prefetch, "GRAPH_CAPTURE_STREAMS", {device: stream})
    monkeypatch.setattr(prefetch.args, "disable_cuda_graphs", False)
    monkeypatch.setattr(prefetch.comfy.model_management, "is_device_cuda", lambda device: True)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda device: stream)
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: None)
    monkeypatch.setattr(prefetch.comfy.model_management, "cleanup_vbar_casts", lambda: None)
    monkeypatch.setattr(prefetch, "pin_modules", lambda *args: (None, True))
    monkeypatch.setattr(prefetch.torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "graph", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(prefetch.torch.cuda, "CUDAGraph", capture)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_fault", lambda block: residency[0])
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(prefetch.comfy_aimdo.model_vbar, "vbar_unpin", released.append)

    def run(key):
        queue = [None, module, None]
        prefetch.prefetch_queue_pop(queue, device, owners[key], core=lambda: executed.append(key),
                                   enable_graph=True, malloc_scope="block")
        prefetch.prefetch_queue_pop(queue, device, None, malloc_scope="block")
        assert not hasattr(owners[key], "_v_block_faulted")

    for key in (8, 16):
        run(key)
        assert len(captured) == 0
    assert set(prefetch.GRAPH_WARMED_MODULES) == set(owners.values())
    for key in (8, 16, 8, 16):
        run(key)
    assert executed == [8, 16, 8, 16]
    assert [graph.replays for graph in captured] == [2, 2]

    residency[0] = "changed"
    run(16)
    assert [graph.resets for graph in captured] == [0, 1, 0]
    assert owners[8]._comfy_graph["graph"] is captured[0]
    assert owners[16]._comfy_graph["graph"] is captured[2]
    run(8)
    assert [graph.resets for graph in captured] == [1, 1, 0, 0]
    assert released == ["weights"] * 6
    allocation._comfy_active = active
    prefetch.cleanup_prefetch_queues()
    assert [graph.resets for graph in captured] == [1, 1, 1, 1]
    assert all(not hasattr(owner, "_comfy_graph") for owner in owners.values())
    assert not prefetch.GRAPH_WARMED_MODULES
    assert not prefetch.MALLOC_GRAPHS


@pytest.mark.parametrize(
    "free_cuda,free_torch,vbar_pages,vbar_watermark,physical_bytes,vram_headroom,captured_cuda_graph,expect_released",
    [
        (32 << 20, 0, (), 0, 256 << 20, 0, False, True),
        (256 << 20, 1 << 30, (), 0, 256 << 20, 0, False, False),
        (256 << 20, 0, [1] * 32, 32, 256 << 20, 0, False, False),
        # 16 pages = 512 MiB; counting the cloned patcher twice would cross the 1 GiB threshold.
        (256 << 20, 0, [1] * 16, 16, 256 << 20, 0, False, True),
        (256 << 20, 0, [3] * 32, 32, 256 << 20, 0, False, True),
        (256 << 20, 0, [1] * 32, 8, 256 << 20, 0, False, True),
        (4 << 30, 0, (), 0, 256 << 20, 0, False, False),
        (1536 << 20, 0, (), 0, 256 << 20, 1.5, False, True),
        (32 << 20, 0, (), 0, 256 << 20, 0, True, False),
        (32 << 20, 0, (), 0, 0, 0, False, False),
    ],
)
def test_malloc_graph_end_headroom_release(
    monkeypatch,
    free_cuda,
    free_torch,
    vbar_pages,
    vbar_watermark,
    physical_bytes,
    vram_headroom,
    captured_cuda_graph,
    expect_released,
):
    refs = []
    synced_devices = []
    mem_devices = []
    vbar_queries = []
    current_device = [0]
    stream_device = torch.device("cuda", 3)

    def record(*_args):
        graph = _AllocationGraph(physical_bytes=physical_bytes, rogue_count=2)
        refs.append(weakref.ref(graph))
        return graph

    def set_device(dev):
        current_device[0] = dev.index if isinstance(dev, torch.device) else dev

    vbar = SimpleNamespace(
        device=3,
        get_watermark=lambda: vbar_watermark,
        get_residency=lambda: (vbar_queries.append(3) or list(vbar_pages)),
    )
    other_device_vbar = SimpleNamespace(
        device=0,
        get_watermark=lambda: 64,
        get_residency=lambda: (vbar_queries.append(0) or [1] * 64),
    )
    loaded = [
        SimpleNamespace(
            is_dynamic=lambda: True,
            model=SimpleNamespace(dynamic_vbars={stream_device: vbar, torch.device("cuda", 0): other_device_vbar}),
        ),
        SimpleNamespace(
            is_dynamic=lambda: True,
            model=SimpleNamespace(dynamic_vbars={stream_device: vbar}),
        ),
        None,
    ]

    monkeypatch.setattr(prefetch, "MALLOC_GRAPHS", {})
    monkeypatch.setattr(prefetch, "MALLOC_GRAPH_ROGUES", 0)
    monkeypatch.setattr(prefetch, "MALLOC_GRAPH_USED", False)
    monkeypatch.setattr(prefetch, "malloc_graph_enabled", lambda device: True)
    monkeypatch.setattr(prefetch, "_warmup_blas", lambda device: None)
    monkeypatch.setattr(prefetch.ck, "set_allocation_context", lambda context: None, raising=False)
    monkeypatch.setattr(prefetch.comfy.memory_management, "aimdo_enabled", True)
    monkeypatch.setattr(prefetch.comfy.model_management, "current_stream", lambda device: SimpleNamespace(device=stream_device))
    monkeypatch.setattr(prefetch.comfy.model_management, "synchronize", lambda: synced_devices.append(current_device[0]))
    monkeypatch.setattr(prefetch.comfy.model_management, "minimum_inference_memory", lambda: 1 << 30)
    monkeypatch.setattr(prefetch.comfy.model_management, "get_free_memory", lambda device: (mem_devices.append(device) or free_cuda + free_torch))
    monkeypatch.setattr(prefetch.comfy.model_management, "loaded_models", lambda: loaded)
    monkeypatch.setattr(prefetch.args, "vram_headroom", vram_headroom)
    monkeypatch.setattr(prefetch.torch.cuda, "mem_get_info", lambda device: (mem_devices.append(device) or (free_cuda, 12 << 30)))
    monkeypatch.setattr(prefetch.torch.cuda, "current_device", lambda: current_device[0])
    monkeypatch.setattr(prefetch.torch.cuda, "set_device", set_device)
    monkeypatch.setattr(prefetch.comfy_aimdo.malloc_graph, "record", record)

    device = torch.device("cuda")
    module = torch.nn.Module()
    module._comfy_graph = {"graph": SimpleNamespace(reset=lambda: None)}

    prefetch.malloc_graph_begin(device)
    if captured_cuda_graph:
        prefetch.MALLOC_GRAPHS[threading.get_ident()]._comfy_cuda_graph_modules.add(module)
    prefetch.malloc_graph_end()

    assert all(d == stream_device for d in mem_devices)
    assert all(idx == 3 for idx in vbar_queries)
    assert current_device == [0]
    if expect_released:
        assert prefetch.MALLOC_GRAPHS == {}
        assert refs[0]() is None
        assert synced_devices == [3]
        assert prefetch.MALLOC_GRAPH_ROGUES == 2
    else:
        assert threading.get_ident() in prefetch.MALLOC_GRAPHS
        assert refs[0]() is not None
        assert synced_devices == []
        assert prefetch.MALLOC_GRAPH_ROGUES == 0
        headroom = prefetch.comfy.model_management.minimum_inference_memory() + int(vram_headroom * 1024 ** 3)
        if free_cuda + free_torch >= headroom or captured_cuda_graph or not physical_bytes:
            assert vbar_queries == []

    prefetch.malloc_graph_begin(device)
    prefetch.malloc_graph_end()
    if expect_released:
        assert len(refs) == 2
        assert refs[1]() is None
        assert synced_devices == [3, 3]
    else:
        assert len(refs) == 1
        assert refs[0]().pushes == 1

    prefetch.cleanup_malloc_graph()

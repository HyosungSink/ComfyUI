"""Malloc-graph headroom release checks; run on a disposable CUDA host."""
import os
from pathlib import Path
import sys
import threading
import weakref
from unittest.mock import patch

os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import comfy_aimdo.control as aimdo

assert aimdo.init("cuda") and aimdo.init_device(0)
from comfy import memory_management, model_management, model_patcher, model_prefetch
from comfy.ldm.minimax.model import MiniMaxH3Model
from comfy_aimdo import model_vbar


def main():
    assert torch.cuda.get_allocator_backend() == "cudaMallocAsync"
    memory_management.aimdo_enabled = True
    device = torch.device("cuda", 0)
    model_prefetch.args.disable_comfy_compiler = False
    model_prefetch.args.vram_headroom = 0

    torch.manual_seed(17701)
    model = MiniMaxH3Model(
        hidden_size=512,
        num_layers=2,
        token_refiner_num_layers=1,
        num_attention_heads=4,
        attention_head_dim=128,
        ffn_hidden_size=1024,
        latents_dim=24,
        audio_latents_dim=32,
        patch_size=(1, 2, 2),
        text_dim=512,
        dtype=torch.bfloat16,
        device=device,
        operations=torch.nn,
    )
    for param in model.parameters():
        param.data.normal_(0, 0.01)
    for buf in model.buffers():
        buf.data.fill_(0.01)
    model.requires_grad_(False).eval()

    video_x = torch.randn(1, 24, 8, 16, 16, device=device, dtype=torch.bfloat16)
    audio_x = torch.randn(1, 32, 2, 32, device=device, dtype=torch.bfloat16)
    context = torch.randn(1, 16, 512, device=device, dtype=torch.bfloat16)

    def run_step(sigma):
        return model([video_x, audio_x], torch.tensor([sigma * 1000.0], device=device), context, transformer_options={})

    vbar_model = torch.nn.Sequential(torch.nn.Linear(4096, 4096, bias=False, dtype=torch.float32))
    vbar_patcher = model_patcher.ModelPatcherDynamic(vbar_model, device, torch.device("cpu"))
    vbar = None
    pinned_alloc = None

    try:
        # 1. Ample headroom: graph stays resident and is reused across steps.
        kept_outputs = []
        first_graph_ref = None
        graph_phys = 0
        for sigma in (1.0, 0.8):
            out = run_step(sigma)
            graph = model_prefetch.MALLOC_GRAPHS.get(threading.get_ident())
            assert graph is not None and graph.physical_bytes > 0
            graph_phys = graph.physical_bytes
            if first_graph_ref is None:
                first_graph_ref = weakref.ref(graph)
            else:
                assert graph is first_graph_ref()
            kept_outputs.append((out[0].cpu(), out[1].cpu()))
            del graph, out
        torch.cuda.synchronize(device)
        free_with_graph = model_management.get_free_memory(device)
        model_prefetch.cleanup_prefetch_queues()
        assert first_graph_ref() is None

        # 2. Tight headroom: each step releases the parked graph immediately with bit-exact outputs.
        tight_headroom = free_with_graph + (256 << 20)
        with patch.object(model_management, "minimum_inference_memory", return_value=tight_headroom):
            for step_idx, sigma in enumerate((1.0, 0.8)):
                out = run_step(sigma)
                assert threading.get_ident() not in model_prefetch.MALLOC_GRAPHS
                assert torch.equal(out[0].cpu(), kept_outputs[step_idx][0])
                assert torch.equal(out[1].cpu(), kept_outputs[step_idx][1])
                del out

        # 3. Loaded dynamic VBAR: unpinned below-watermark pages keep the graph; pinned or watermarked pages do not.
        model_management.load_models_gpu([vbar_patcher])
        vbar = vbar_patcher._vbar_get(create=True)
        vbar.prioritize()
        vbar_bytes = 256 << 20
        alloc = vbar.alloc(vbar_bytes)
        assert model_vbar.vbar_fault(alloc) is not None
        pinned_alloc = alloc
        model_vbar.vbar_unpin(alloc)
        pinned_alloc = None
        assert model_prefetch._reclaimable_vbar_bytes(0) == vbar_bytes

        torch.cuda.synchronize(device)
        free_before_step = model_management.get_free_memory(device)
        vbar_headroom = free_before_step - graph_phys + (64 << 20)
        with patch.object(model_management, "minimum_inference_memory", return_value=vbar_headroom):
            out = run_step(1.0)
            del out
            torch.cuda.synchronize(device)
            assert model_management.get_free_memory(device) < vbar_headroom
            assert threading.get_ident() in model_prefetch.MALLOC_GRAPHS
        model_prefetch.cleanup_prefetch_queues()

        # Re-pin the VBAR pages: pages remain resident, but none are reclaimable.
        assert model_vbar.vbar_fault(alloc) is not None
        pinned_alloc = alloc
        assert vbar.loaded_size() >= vbar_bytes
        assert model_prefetch._reclaimable_vbar_bytes(0) == 0
        with patch.object(model_management, "minimum_inference_memory", return_value=vbar_headroom):
            out = run_step(1.0)
            del out
            assert threading.get_ident() not in model_prefetch.MALLOC_GRAPHS

        # Lowering watermark to 0 while pinned leaves resident pages above watermark; still not reclaimable.
        vbar.set_watermark(0)
        assert vbar.get_watermark() == 0
        assert vbar.loaded_size() >= vbar_bytes
        assert model_prefetch._reclaimable_vbar_bytes(0) == 0
        with patch.object(model_management, "minimum_inference_memory", return_value=vbar_headroom):
            out = run_step(1.0)
            del out
            assert threading.get_ident() not in model_prefetch.MALLOC_GRAPHS
        model_vbar.vbar_unpin(alloc)
        pinned_alloc = None

        # 4. Escaping (rogue) allocations remain valid when malloc_graph_end() releases the graph.
        rogues_before = model_prefetch.MALLOC_GRAPH_ROGUES
        with patch.object(model_management, "minimum_inference_memory", return_value=tight_headroom):
            with model_prefetch.malloc_graph_scope(device):
                escaped = torch.full((4 << 20,), 3.25, device=device, dtype=torch.float32)
        assert threading.get_ident() not in model_prefetch.MALLOC_GRAPHS
        assert model_prefetch.MALLOC_GRAPH_ROGUES > rogues_before
        torch.cuda.synchronize(device)
        assert torch.all(escaped.cpu() == 3.25)
        del escaped
    finally:
        if pinned_alloc is not None:
            model_vbar.vbar_unpin(pinned_alloc)
        model_prefetch.cleanup_prefetch_queues()
        model_management.unload_all_models()
        if vbar is not None and device in vbar_model.dynamic_vbars:
            vbar_model.dynamic_vbars.pop(device).close()
        torch.cuda.synchronize(device)


if __name__ == "__main__":
    main()

import math

import pytest
import torch

from comfy.cli_args import args

if not torch.cuda.is_available():
    args.cpu = True

from comfy import model_management, ops, sampler_helpers, supported_models
from comfy.model_detection import model_config_from_unet


def _build_zimage_model():
    sd = {
        "cap_embedder.1.weight": torch.empty(3840, 2560, device="meta"),
        "noise_refiner.0.attention.k_norm.weight": torch.empty(128, device="meta"),
        "cap_pad_token": torch.empty(1, 3840, device="meta"),
    }
    for i in range(30):
        sd[f"layers.{i}.attention.qkv.weight"] = torch.empty(1, 1, device="meta")
    cfg = model_config_from_unet(sd, "")
    assert type(cfg) is supported_models.ZImage
    cfg.set_inference_dtype(torch.bfloat16, None)
    cfg.custom_operations = ops.manual_cast
    return cfg.get_model(sd, "", device="meta")


def _build_ming_image_model():
    sd = {
        "cap_embedder.1.weight": torch.empty(3840, 2560, device="meta"),
        "noise_refiner.0.attention.k_norm.weight": torch.empty(128, device="meta"),
        "__ming_image__": torch.empty(0, device="meta"),
    }
    for i in range(30):
        sd[f"layers.{i}.attention.qkv.weight"] = torch.empty(1, 1, device="meta")
    cfg = model_config_from_unet(sd, "")
    assert type(cfg) is supported_models.MingImage
    cfg.set_inference_dtype(torch.bfloat16, None)
    cfg.custom_operations = ops.manual_cast
    return cfg.get_model(sd, "", device="meta")


def _build_zimage_pixel_model():
    cfg = supported_models.ZImagePixelSpace(dict(supported_models.ZImagePixelSpace.unet_config))
    cfg.set_inference_dtype(torch.bfloat16, None)
    cfg.custom_operations = ops.manual_cast
    return cfg.get_model({}, "", device="meta")


class _FakeModelPatcher:
    def __init__(self, model, size_bytes, load_device, num_chunks=32):
        self.model = model
        self._size = size_bytes
        self._loaded = 0
        self._chunk = max(1, math.ceil(size_bytes / num_chunks))
        self.load_device = load_device
        self.offload_device = torch.device("cpu")
        self.parent = None

    def is_dynamic(self):
        return False

    def model_patches_models(self):
        return []

    def is_clone(self, other):
        return self is other

    def model_size(self):
        return self._size

    def loaded_size(self):
        return self._loaded

    def loaded_ram_size(self):
        return 0

    def current_loaded_device(self):
        return self.load_device if self._loaded > 0 else self.offload_device

    def model_patches_to(self, device):
        pass

    def model_dtype(self):
        return torch.bfloat16

    def lowvram_patch_counter(self):
        return 0

    def partially_load(self, device, extra_memory, force_patch_weights=False):
        if extra_memory < 0:
            self.partially_unload(self.offload_device, -extra_memory, force_patch_weights=force_patch_weights)
            return 0
        if extra_memory >= self._size - self._loaded:
            self._loaded = self._size
        else:
            steps = int(extra_memory // self._chunk)
            self._loaded = min(self._size, self._loaded + steps * self._chunk)
        return self._loaded

    def partially_unload(self, device, memory_to_free, force_patch_weights=False):
        target = max(0, float(memory_to_free))
        freed = 0
        while freed < target and self._loaded > 0:
            step = min(self._loaded, self._chunk)
            self._loaded -= step
            freed += step
        return freed

    def detach(self, unpatch_all=True):
        if unpatch_all:
            self._loaded = 0


def _configure_vram_env(monkeypatch, loaded_models, total_vram, patchers, flash_attn=True):
    def fake_get_free_memory(dev=None, torch_free_too=False):
        used = sum(p.loaded_size() for p in patchers)
        free = total_vram - used
        if torch_free_too:
            return free, 0
        return free

    monkeypatch.setattr(model_management, "current_loaded_models", loaded_models)
    monkeypatch.setattr(model_management, "get_free_memory", fake_get_free_memory)
    monkeypatch.setattr(model_management, "soft_empty_cache", lambda force=False: None)
    monkeypatch.setattr(model_management, "cleanup_models_gc", lambda: None)
    monkeypatch.setattr(model_management, "pytorch_attention_flash_attention", lambda: flash_attn)
    monkeypatch.setattr(model_management, "xformers_enabled", lambda: False)
    monkeypatch.setattr(model_management, "DISABLE_SMART_MEMORY", False)
    monkeypatch.setattr(model_management, "MIN_WEIGHT_MEMORY_RATIO", 0.0)
    monkeypatch.setattr(model_management, "EXTRA_RESERVED_VRAM", 400 * 1024 * 1024)
    monkeypatch.setattr(model_management, "vram_state", model_management.VRAMState.NORMAL_VRAM)
    return fake_get_free_memory


def test_zimage_memory_usage_factor_and_sibling_isolation():
    assert supported_models.ZImage.memory_usage_factor == 5.0
    assert supported_models.ZImage.memory_usage_factor_fallback == 2.8
    assert supported_models.Lumina2.memory_usage_factor == 1.4
    assert supported_models.Lumina2.memory_usage_factor_fallback is None
    assert supported_models.ZImagePixelSpace.memory_usage_factor == 0.03
    assert supported_models.ZImagePixelSpace.memory_usage_factor_fallback is None
    assert supported_models.MingImage.memory_usage_factor == 5.0
    assert supported_models.MingImage.memory_usage_factor_fallback == 2.8


@pytest.mark.parametrize(
    "batch,height_lat,width_lat,expected_mib",
    [
        (1, 128, 128, 1638.4),  # 1024x1024
        (1, 192, 192, 3686.4),  # 1536x1536
        (1, 256, 256, 6553.6),  # 2048x2048
        (2, 96, 96, 1843.2),    # 768x768 batch 2
        (2, 128, 128, 3276.8),  # 1024x1024 batch 2
    ],
)
def test_zimage_memory_required_resolutions(monkeypatch, batch, height_lat, width_lat, expected_mib):
    monkeypatch.setattr(model_management, "pytorch_attention_flash_attention", lambda: True)
    monkeypatch.setattr(model_management, "xformers_enabled", lambda: False)

    model = _build_zimage_model()
    estimated_mib = model.memory_required([batch, 16, height_lat, width_lat]) / (1024 * 1024)
    assert estimated_mib == pytest.approx(expected_mib)


def test_zimage_fallback_attention_preserves_calibration(monkeypatch):
    monkeypatch.setattr(model_management, "pytorch_attention_flash_attention", lambda: False)
    monkeypatch.setattr(model_management, "xformers_enabled", lambda: False)

    zimage_model = _build_zimage_model()
    # 1024x1024 batch 2: area=32768 -> 32768 * 0.15 * 2.8 = 13762.56 MiB (not 24576 MiB)
    fallback_mib = zimage_model.memory_required([2, 16, 128, 128]) / (1024 * 1024)
    assert fallback_mib == pytest.approx(13762.56)

    pixel_model = _build_zimage_pixel_model()
    pixel_fallback_mib = pixel_model.memory_required([1, 3, 64, 64]) / (1024 * 1024)
    assert pixel_fallback_mib == pytest.approx(4096 * 0.15 * 0.03)


def test_zimage_fallback_attention_does_not_starve_24gb_weights(monkeypatch):
    device = torch.device("cuda:0")
    total_vram = int(23.98 * (1024 ** 3))
    te_bytes = int(7672.25 * (1024 ** 2))
    dit_bytes = int(11739.54 * (1024 ** 2))

    zimage_model = _build_zimage_model()
    te_patcher = _FakeModelPatcher(torch.nn.Module(), te_bytes, device)
    dit_patcher = _FakeModelPatcher(zimage_model, dit_bytes, device)
    loaded_te = model_management.LoadedModel(te_patcher)
    loaded_dit = model_management.LoadedModel(dit_patcher)
    loaded_te.model_load()
    loaded_dit.model_load()

    free_fn = _configure_vram_env(
        monkeypatch,
        [loaded_dit, loaded_te],
        total_vram,
        [te_patcher, dit_patcher],
        flash_attn=False,
    )

    mem_req, min_mem_req = sampler_helpers.estimate_memory(dit_patcher, [2, 16, 128, 128], {})
    model_management.load_models_gpu(
        [dit_patcher],
        memory_required=mem_req,
        minimum_memory_required=min_mem_req,
    )

    assert te_patcher.loaded_size() == 0
    assert dit_patcher.loaded_size() > 10 * (1024 ** 3)
    assert free_fn() >= min_mem_req + model_management.extra_reserved_memory()


@pytest.mark.parametrize(
    "batch,height_lat,width_lat,expect_te_offloaded",
    [
        (1, 128, 128, False),  # 1024x1024 b=1: fits alongside resident text encoder
        (2, 96, 96, False),    # 768x768 b=2: fits alongside resident text encoder
        (2, 128, 128, True),   # 1024x1024 b=2: must offload text encoder on 24 GB
        (1, 192, 192, True),   # 1536x1536 b=1: must offload text encoder on 24 GB
        (1, 256, 256, True),   # 2048x2048 b=1: must offload text encoder on 24 GB
    ],
)
def test_zimage_load_models_gpu_offloads_text_encoder_on_24gb(
    monkeypatch, batch, height_lat, width_lat, expect_te_offloaded
):
    device = torch.device("cuda:0")
    total_vram = int(23.98 * (1024 ** 3))
    te_bytes = int(7672.25 * (1024 ** 2))
    dit_bytes = int(11739.54 * (1024 ** 2))

    zimage_model = _build_zimage_model()
    te_patcher = _FakeModelPatcher(torch.nn.Module(), te_bytes, device)
    dit_patcher = _FakeModelPatcher(zimage_model, dit_bytes, device)

    loaded_te = model_management.LoadedModel(te_patcher)
    loaded_dit = model_management.LoadedModel(dit_patcher)
    loaded_te.model_load()
    loaded_dit.model_load()

    free_fn = _configure_vram_env(
        monkeypatch,
        [loaded_dit, loaded_te],
        total_vram,
        [te_patcher, dit_patcher],
        flash_attn=True,
    )

    initial_free = free_fn()
    mem_req, min_mem_req = sampler_helpers.estimate_memory(
        dit_patcher, [batch, 16, height_lat, width_lat], {}
    )
    required_headroom = mem_req + model_management.extra_reserved_memory()

    model_management.load_models_gpu(
        [dit_patcher],
        memory_required=mem_req,
        minimum_memory_required=min_mem_req,
    )

    freed_te_bytes = te_bytes - te_patcher.loaded_size()
    if expect_te_offloaded:
        needed = required_headroom - initial_free
        assert freed_te_bytes >= min(te_bytes, needed)
        if needed >= te_bytes:
            assert te_patcher.loaded_size() == 0
            assert loaded_te not in model_management.current_loaded_models
        else:
            assert free_fn() >= required_headroom
        assert free_fn() >= min_mem_req + model_management.extra_reserved_memory()
    else:
        assert freed_te_bytes == 0
        assert te_patcher.loaded_size() == te_bytes
    assert dit_patcher.loaded_size() == dit_bytes


def test_zimage_16gb_residency_and_negative_extra_memory_unload(monkeypatch):
    device = torch.device("cuda:0")
    total_vram = 16 * (1024 ** 3)
    dit_bytes = int(11739.54 * (1024 ** 2))

    zimage_model = _build_zimage_model()
    dit_patcher = _FakeModelPatcher(zimage_model, dit_bytes, device)
    loaded_dit = model_management.LoadedModel(dit_patcher)
    loaded_dit.model_load()

    free_fn = _configure_vram_env(
        monkeypatch,
        [loaded_dit],
        total_vram,
        [dit_patcher],
        flash_attn=True,
    )

    # 1536x1536 b=1 on 16 GB: ZImage fits completely (~11.46 GiB <= ~12.01 GiB usable).
    mem_req_1536, min_mem_req_1536 = sampler_helpers.estimate_memory(dit_patcher, [1, 16, 192, 192], {})
    model_management.load_models_gpu(
        [dit_patcher],
        memory_required=mem_req_1536,
        minimum_memory_required=min_mem_req_1536,
    )
    assert dit_patcher.loaded_size() == dit_bytes
    assert free_fn() >= min_mem_req_1536 + model_management.extra_reserved_memory()

    # 2048x2048 b=1 on 16 GB: already-loaded DiT receives negative extra_memory and partially unloads.
    mem_req_2048, min_mem_req_2048 = sampler_helpers.estimate_memory(dit_patcher, [1, 16, 256, 256], {})
    model_management.load_models_gpu(
        [dit_patcher],
        memory_required=mem_req_2048,
        minimum_memory_required=min_mem_req_2048,
    )
    assert 0 < dit_patcher.loaded_size() < dit_bytes
    assert free_fn() >= min_mem_req_2048 + model_management.extra_reserved_memory()


def test_ming_image_5d_latent_and_reference_conditioning(monkeypatch):
    monkeypatch.setattr(model_management, "pytorch_attention_flash_attention", lambda: True)
    monkeypatch.setattr(model_management, "xformers_enabled", lambda: False)

    ming_model = _build_ming_image_model()
    ref_latent = torch.empty(1, 16, 1, 128, 128, device="meta")
    cond_shapes_raw = ming_model.extra_conds_shapes(reference_latents=[ref_latent])
    cond_shapes = {k: [v] for k, v in cond_shapes_raw.items()}

    # 5D target [1, 16, 2, 128, 128] (area 32768) + reference [1, 16, 16384] (area 16384) = 49152
    # 49152 * 2 * 0.01 * 5.0 = 4915.2 MiB
    estimated_mib = ming_model.memory_required([1, 16, 2, 128, 128], cond_shapes=cond_shapes) / (1024 * 1024)
    assert estimated_mib == pytest.approx(4915.2)

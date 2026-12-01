"""Tiered CPU/GPU KV Cache Pool with 100% GPU-resident page tables & zero-copy UVA gather."""

from __future__ import annotations

import torch

from .config import OasisConfig
from .selector import quest_score_blocks
from .sphere_index_cuda import (
    _use_cuda_kernel as _use_sphere_cuda,
    get_sphere_extension,
    make_randomized_wht_signs,
    sphere_score_blocks,
    sphere_seal_blocks,
    sphere_seal_single_blocks,
)
from .uva_gather import get_uva_extension


def _quantize_int8_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # Store per-token scales in FP32 so BF16 magnitudes (>8.32e6) never overflow FP16
    # and near-zero tokens never underflow scale to 0.
    absmax = x.float().abs().amax(dim=-1, keepdim=True)
    scale = (absmax / 127.0).clamp(min=1e-7)
    q = torch.clamp(torch.round(x.float() / scale), -127, 127).to(torch.int8)
    return q, scale


def _quantize_index_int8(
    k_min: torch.Tensor, k_max: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Conservatively quantize Quest summaries `(..., D)` to INT8 with one FP32 scale per vector.

    k_min rounds toward -inf and k_max toward +inf, so `dequant(q_min) <= k_min` and
    `dequant(q_max) >= k_max` per channel (up to fp32 rounding). The Quest score computed from the
    dequantized box therefore stays an upper bound on every token's q.k in the block.
    """
    out = []
    for x, rnd in ((k_min, torch.floor), (k_max, torch.ceil)):
        xf = x.float()
        # (1 + 2^-20) margin keeps |x / scale| strictly below 127 so ceil/floor never clip.
        scale = (xf.abs().amax(dim=-1, keepdim=True) * ((1.0 + 2.0**-20) / 127.0)).clamp(min=1e-30)
        q = rnd(xf / scale).clamp_(-127, 127).to(torch.int8)
        out += [q, scale]
    return out[0], out[1], out[2], out[3]


def _dequantize_int8_per_token(
    q: torch.Tensor, scale: torch.Tensor, out_dtype: torch.dtype
) -> torch.Tensor:
    return (q.float() * scale.float()).to(out_dtype)


class TieredKVPool:
    """Full pinned CPU KV storage + bounded GPU working set + GPU-resident head-wise page tables.

    All metadata (`gpu_to_cpu`, `cpu_to_gpu`, `last_selected_step`) lives on `self.device` so
    prediction, delta eviction, valid masking, and CUDA UVA PCIe gather run with ZERO CPU-GPU
    synchronization in the decode hot path.
    """

    def __init__(self, cfg: OasisConfig, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        pin = self.device.type == "cuda"

        L = cfg.num_layers
        H = cfg.total_kv_heads  # batch_size * num_kv_heads
        B = cfg.block_size
        D = cfg.head_dim
        M = cfg.max_blocks
        W = cfg.resident_blocks

        self._pin = pin
        # Lazy mode: [layer][req] -> {chunk_idx: (k, v, k_scale | None, v_scale | None)}, each
        # (H_kv, cpu_chunk_blocks, B, D) allocated on the first write to that chunk.
        self._cpu_chunks: list[list[dict[int, tuple[torch.Tensor, ...]]]] | None = None

        if cfg.pcie_quant == "wht_int4":
            raise NotImplementedError(
                "Standalone TieredKVPool does not implement pcie_quant='wht_int4'; "
                "use pcie_quant='int8' or 'none', or use the SGLang/llama.cpp/vLLM pools."
            )
        # Full KV cache in pinned host RAM (Batch*Head - Block - Token - Dim layout)
        if cfg.lazy_cpu_alloc:
            self.cpu_k = None
            self.cpu_v = None
            self.cpu_k_scale = None
            self.cpu_v_scale = None
            self._cpu_chunks = [[{} for _ in range(cfg.batch_size)] for _ in range(L)]
        elif cfg.pcie_quant == "int8":
            self.cpu_k = torch.empty((L, H, M, B, D), dtype=torch.int8, pin_memory=pin)
            self.cpu_v = torch.empty((L, H, M, B, D), dtype=torch.int8, pin_memory=pin)
            self.cpu_k_scale = torch.empty((L, H, M, B, 1), dtype=torch.float32, pin_memory=pin)
            self.cpu_v_scale = torch.empty((L, H, M, B, 1), dtype=torch.float32, pin_memory=pin)
        else:
            self.cpu_k = torch.empty((L, H, M, B, D), dtype=cfg.kv_dtype, pin_memory=pin)
            self.cpu_v = torch.empty((L, H, M, B, D), dtype=cfg.kv_dtype, pin_memory=pin)
            self.cpu_k_scale = None
            self.cpu_v_scale = None

        # Bounded sparse working set in GPU HBM
        self.gpu_k = torch.zeros((L, H, W, B, D), dtype=cfg.kv_dtype, device=self.device)
        self.gpu_v = torch.zeros((L, H, W, B, D), dtype=cfg.kv_dtype, device=self.device)

        # Page-index compressed key summaries in GPU HBM
        if cfg.index_quant == "sphere_int4":
            self.k_min = None
            self.k_max = None
            self.k_min_scale = None
            self.k_max_scale = None
            self._idx_tail_min = None
            self._idx_tail_max = None
            self.sphere_packed = torch.zeros((L, H, M, D // 2), dtype=torch.uint8, device=self.device)
            self.sphere_scale = torch.zeros((L, H, M), dtype=torch.float32, device=self.device)
            self.sphere_radii = torch.zeros((L, H, M, 2), dtype=torch.float16, device=self.device)
            self.sphere_signs = make_randomized_wht_signs(D, seed=2026, device=self.device)
            if _use_sphere_cuda(self.device):
                get_sphere_extension(self.device)
        elif cfg.index_quant == "int8":
            self.k_min = torch.zeros((L, H, M, D), dtype=torch.int8, device=self.device)
            self.k_max = torch.zeros((L, H, M, D), dtype=torch.int8, device=self.device)
            self.k_min_scale = torch.zeros((L, H, M, 1), dtype=torch.float32, device=self.device)
            self.k_max_scale = torch.zeros((L, H, M, 1), dtype=torch.float32, device=self.device)
            # Exact running min/max of each request's open tail block, so appends re-quantize from
            # exact values instead of compounding rounding error across B tokens.
            self._idx_tail_min = torch.zeros((L, H, D), dtype=torch.float32, device=self.device)
            self._idx_tail_max = torch.zeros((L, H, D), dtype=torch.float32, device=self.device)
            self.sphere_packed = None
            self.sphere_scale = None
            self.sphere_radii = None
            self.sphere_signs = None
        else:
            self.k_min = torch.zeros((L, H, M, D), dtype=cfg.kv_dtype, device=self.device)
            self.k_max = torch.zeros((L, H, M, D), dtype=cfg.kv_dtype, device=self.device)
            self.k_min_scale = None
            self.k_max_scale = None
            self._idx_tail_min = None
            self._idx_tail_max = None
            self.sphere_packed = None
            self.sphere_scale = None
            self.sphere_radii = None
            self.sphere_signs = None

        # GPU-resident head-wise logical-to-logical mapping tables (zero CPU sync!)
        self.gpu_to_cpu = torch.full((L, H, W), -1, dtype=torch.int64, device=self.device)
        self.cpu_to_gpu = torch.full((L, H, M), -1, dtype=torch.int64, device=self.device)
        self.last_selected_step = torch.zeros((L, H, W), dtype=torch.int64, device=self.device)
        self._token_arange = torch.arange(B, dtype=torch.int64, device=self.device).view(1, 1, B)

        self.req_layer_seq_len: list[list[int]] = [[0] * L for _ in range(cfg.batch_size)]
        self.decode_step: int = 0
        self._uva_ext = get_uva_extension() if self.device.type == "cuda" else None

        # Pre-map pinned host RAM to CUDA UVA device pointers once (100% CUDA-Graph capture safe!)
        if self.device.type == "cuda" and self._uva_ext is not None and not cfg.lazy_cpu_alloc:
            self._dev_cpu_k = [self._uva_ext.host_to_device_ptr(self.cpu_k[l]) for l in range(L)]
            self._dev_cpu_v = [self._uva_ext.host_to_device_ptr(self.cpu_v[l]) for l in range(L)]
            if self.cpu_k_scale is not None and self.cpu_v_scale is not None:
                self._dev_cpu_ks = [self._uva_ext.host_to_device_ptr(self.cpu_k_scale[l]) for l in range(L)]
                self._dev_cpu_vs = [self._uva_ext.host_to_device_ptr(self.cpu_v_scale[l]) for l in range(L)]
            else:
                self._dev_cpu_ks = None
                self._dev_cpu_vs = None
        else:
            self._dev_cpu_k = []
            self._dev_cpu_v = []
            self._dev_cpu_ks = None
            self._dev_cpu_vs = None

    def _req_head_slice(self, req_idx: int) -> slice:
        if req_idx < 0 or req_idx >= self.cfg.batch_size:
            raise IndexError(f"req_idx {req_idx} out of range for batch_size={self.cfg.batch_size}")
        h = self.cfg.num_kv_heads
        return slice(req_idx * h, (req_idx + 1) * h)

    # ------------------------------------------------------------------ Quest index helpers

    def quest_scores(
        self, q: torch.Tensor, layer: int, num_valid_blocks: int, hs: slice | None = None
    ) -> torch.Tensor:
        """Block scores for layer `layer` over heads `hs` (Quest or SphereIndex INT4 WHT)."""
        hs = slice(None) if hs is None else hs
        if self.cfg.index_quant == "sphere_int4":
            assert (
                self.sphere_packed is not None
                and self.sphere_scale is not None
                and self.sphere_radii is not None
                and self.sphere_signs is not None
            )
            p_sl = self.sphere_packed[layer, hs]
            if num_valid_blocks <= 0:
                return torch.empty((p_sl.shape[0], 0), dtype=torch.float32, device=q.device)
            s_sl = self.sphere_scale[layer, hs]
            r_sl = self.sphere_radii[layer, hs]
            return sphere_score_blocks(
                q,
                p_sl if p_sl.is_contiguous() else p_sl.contiguous(),
                s_sl if s_sl.is_contiguous() else s_sl.contiguous(),
                r_sl if r_sl.is_contiguous() else r_sl.contiguous(),
                self.sphere_signs,
                num_valid=num_valid_blocks,
                rope_dim=self.cfg.resolved_sphere_rope_dim,
                beta=self.cfg.sphere_beta,
            )
        assert self.k_min is not None and self.k_max is not None
        kmn_s = self.k_min_scale[layer, hs] if self.k_min_scale is not None else None
        kmx_s = self.k_max_scale[layer, hs] if self.k_max_scale is not None else None
        return quest_score_blocks(
            q,
            self.k_min[layer, hs],
            self.k_max[layer, hs],
            num_valid_blocks=num_valid_blocks,
            gqa_reduce=self.cfg.gqa_reduce,
            k_min_scale=kmn_s,
            k_max_scale=kmx_s,
            quest_alpha=self.cfg.quest_alpha,
        )

    def dequantized_index(self, layer: int, hs: slice | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(k_min, k_max)` for `layer` as float32 `(H, M, D)` regardless of `index_quant`."""
        if self.cfg.index_quant == "sphere_int4":
            raise NotImplementedError(
                "dequantized_index is only defined for Quest k_min/k_max indices, not index_quant='sphere_int4'"
            )
        assert self.k_min is not None and self.k_max is not None
        hs = slice(None) if hs is None else hs
        kmn = self.k_min[layer, hs].float()
        kmx = self.k_max[layer, hs].float()
        if self.k_min_scale is not None and self.k_max_scale is not None:
            kmn = kmn * self.k_min_scale[layer, hs]
            kmx = kmx * self.k_max_scale[layer, hs]
        return kmn, kmx

    @property
    def index_bytes(self) -> int:
        """Exact device bytes held by the page index (Quest summaries + scales, or SphereIndex buffers)."""
        if self.cfg.index_quant == "sphere_int4":
            assert (
                self.sphere_packed is not None
                and self.sphere_scale is not None
                and self.sphere_radii is not None
                and self.sphere_signs is not None
            )
            return (
                self.sphere_packed.nbytes
                + self.sphere_scale.nbytes
                + self.sphere_radii.nbytes
                + self.sphere_signs.nbytes
            )
        assert self.k_min is not None and self.k_max is not None
        n = self.k_min.nbytes + self.k_max.nbytes
        if self.k_min_scale is not None and self.k_max_scale is not None:
            n += self.k_min_scale.nbytes + self.k_max_scale.nbytes
        return n

    def _write_index_blocks(
        self, layer: int, hs: slice, start: int, blk_min: torch.Tensor, blk_max: torch.Tensor
    ) -> None:
        """Write per-block summaries `(H, n, D)` for blocks `[start, start + n)` of heads `hs`."""
        n = blk_min.shape[1]
        if self.k_min_scale is None or self.k_max_scale is None:
            self.k_min[layer, hs, start : start + n] = blk_min
            self.k_max[layer, hs, start : start + n] = blk_max
            return
        qmn, smn, qmx, smx = _quantize_index_int8(blk_min, blk_max)
        self.k_min[layer, hs, start : start + n] = qmn
        self.k_max[layer, hs, start : start + n] = qmx
        self.k_min_scale[layer, hs, start : start + n] = smn
        self.k_max_scale[layer, hs, start : start + n] = smx

    # ------------------------------------------------------------------ host KV storage helpers

    def _alloc_chunk(self) -> tuple[torch.Tensor, ...]:
        cfg = self.cfg
        shape = (cfg.num_kv_heads, cfg.cpu_chunk_blocks, cfg.block_size, cfg.head_dim)
        sshape = (cfg.num_kv_heads, cfg.cpu_chunk_blocks, cfg.block_size, 1)
        if cfg.pcie_quant == "int8":
            return (
                torch.empty(shape, dtype=torch.int8, pin_memory=self._pin),
                torch.empty(shape, dtype=torch.int8, pin_memory=self._pin),
                torch.empty(sshape, dtype=torch.float32, pin_memory=self._pin),
                torch.empty(sshape, dtype=torch.float32, pin_memory=self._pin),
            )
        return (
            torch.empty(shape, dtype=cfg.kv_dtype, pin_memory=self._pin),
            torch.empty(shape, dtype=cfg.kv_dtype, pin_memory=self._pin),
        )

    def _chunk(self, layer: int, req_idx: int, c: int, allocate: bool) -> tuple[torch.Tensor, ...] | None:
        assert self._cpu_chunks is not None
        chunks = self._cpu_chunks[layer][req_idx]
        ch = chunks.get(c)
        if ch is None and allocate:
            ch = self._alloc_chunk()
            chunks[c] = ch
        return ch

    def _host_block_target(
        self, layer: int, req_idx: int, blk: int, allocate: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
        """Host storage `(k, v, k_scale, v_scale)` as `(H_kv, M_cpu, B, ...)` plus the block index in it."""
        if self._cpu_chunks is None:
            hs = self._req_head_slice(req_idx)
            assert self.cpu_k is not None and self.cpu_v is not None
            ks = self.cpu_k_scale[layer, hs] if self.cpu_k_scale is not None else None
            vs = self.cpu_v_scale[layer, hs] if self.cpu_v_scale is not None else None
            return self.cpu_k[layer, hs], self.cpu_v[layer, hs], ks, vs, blk
        cb = self.cfg.cpu_chunk_blocks
        ch = self._chunk(layer, req_idx, blk // cb, allocate=allocate)
        if ch is None:
            raise RuntimeError(f"Host KV block {blk} (layer {layer}, req {req_idx}) was never written")
        if len(ch) == 4:
            return ch[0], ch[1], ch[2], ch[3], blk % cb
        return ch[0], ch[1], None, None, blk % cb

    @property
    def cpu_kv_bytes(self) -> int:
        """Host bytes currently held for KV storage (eager: full pool; lazy: allocated chunks)."""
        if self._cpu_chunks is None:
            return sum(t.nbytes for t in (self.cpu_k, self.cpu_v, self.cpu_k_scale, self.cpu_v_scale) if t is not None)
        return sum(t.nbytes for per_l in self._cpu_chunks for per_r in per_l for ch in per_r.values() for t in ch)

    @torch.no_grad()
    def read_cpu_block(self, layer: int, blk: int, req_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Return host block `blk` as `(k, v)` of shape `(H_kv, B, D)` in `kv_dtype` (debug/tests)."""
        if self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()
        ck, cv, cks, cvs, i = self._host_block_target(layer, req_idx, blk, allocate=False)
        k, v = ck[:, i], cv[:, i]
        if cks is not None and cvs is not None:
            k = _dequantize_int8_per_token(k, cks[:, i], self.cfg.kv_dtype)
            v = _dequantize_int8_per_token(v, cvs[:, i], self.cfg.kv_dtype)
        return k.clone(), v.clone()

    @torch.no_grad()
    def free_request(self, req_idx: int) -> None:
        """Reset request `req_idx`'s slot: page tables, Quest index, lengths, and (lazy) host chunks.

        In lazy mode the host chunks are dropped. On CUDA the pinned blocks go back to PyTorch's
        caching host allocator, where the next request's chunks reuse them. Raw UVA kernels are not
        tracked by that allocator, so this does a full device sync first (request end is rare).
        """
        hs = self._req_head_slice(req_idx)
        if self.device.type == "cuda":
            # Drain pending UVA stores/gathers on any stream before resetting GPU tables or recycling host chunks.
            torch.cuda.synchronize(self.device)
        self.gpu_to_cpu[:, hs].fill_(-1)
        self.cpu_to_gpu[:, hs].fill_(-1)
        self.last_selected_step[:, hs].zero_()
        self.gpu_k[:, hs].zero_()
        self.gpu_v[:, hs].zero_()
        if self.sphere_packed is not None:
            assert self.sphere_scale is not None and self.sphere_radii is not None
            self.sphere_packed[:, hs].zero_()
            self.sphere_scale[:, hs].zero_()
            self.sphere_radii[:, hs].zero_()
        if self.k_min is not None and self.k_max is not None:
            self.k_min[:, hs].zero_()
            self.k_max[:, hs].zero_()
        if self.k_min_scale is not None and self.k_max_scale is not None:
            assert self._idx_tail_min is not None and self._idx_tail_max is not None
            self.k_min_scale[:, hs].zero_()
            self.k_max_scale[:, hs].zero_()
            self._idx_tail_min[:, hs].zero_()
            self._idx_tail_max[:, hs].zero_()
        self.req_layer_seq_len[req_idx] = [0] * self.cfg.num_layers
        if self._cpu_chunks is not None:
            for per_l in self._cpu_chunks:
                per_l[req_idx].clear()

    @property
    def layer_seq_len(self) -> list[int]:
        return self.req_layer_seq_len[0]

    @layer_seq_len.setter
    def layer_seq_len(self, value: list[int]) -> None:
        self.req_layer_seq_len[0] = value

    @property
    def seq_len(self) -> int:
        return self.req_layer_seq_len[0][-1]

    def num_logical_blocks_for_layer(self, layer: int, req_idx: int = 0) -> int:
        s = self.req_layer_seq_len[req_idx][layer]
        if s == 0:
            return 0
        return (s + self.cfg.block_size - 1) // self.cfg.block_size

    @property
    def num_logical_blocks(self) -> int:
        return self.num_logical_blocks_for_layer(self.cfg.num_layers - 1, req_idx=0)

    def is_sparse_active_for_layer(self, layer: int, req_idx: int = 0) -> bool:
        return self.num_logical_blocks_for_layer(layer, req_idx=req_idx) > self.cfg.resident_blocks

    @property
    def is_sparse_active(self) -> bool:
        return self.is_sparse_active_for_layer(self.cfg.num_layers - 1, req_idx=0)

    def local_window_start_block(self, layer: int, req_idx: int = 0) -> int:
        n = self.num_logical_blocks_for_layer(layer, req_idx=req_idx)
        if n <= self.cfg.sink_blocks:
            return n
        return max(self.cfg.sink_blocks, n - self.cfg.local_blocks)

    def local_window_cpu_blocks(self, layer: int | None = None, req_idx: int = 0) -> list[int]:
        l = self.cfg.num_layers - 1 if layer is None else layer
        n = self.num_logical_blocks_for_layer(l, req_idx=req_idx)
        start = self.local_window_start_block(l, req_idx=req_idx)
        return list(range(start, n))

    def _local_ring_slots(self) -> int:
        # Reserve the very last slot (W_res - 1) exclusively for the active partial tail block
        # so that in sparse mode all valid tokens form ONE contiguous slice [0 .. (W-1)*B + last_valid)
        # enabling attn_mask=None (FlashAttention fast path) on EVERY decode step!
        return max(1, self.cfg.local_blocks - 1)

    def _local_slot_for(self, cpu_blk: int) -> int:
        if self.cfg.local_blocks == 1:
            return self.cfg.resident_blocks - 1
        return self.cfg.local_slot_start + (cpu_blk % (self.cfg.local_blocks - 1))

    @property
    def tail_slot(self) -> int:
        return self.cfg.resident_blocks - 1

    def _bind_slot_all_heads(self, layer: int, gpu_slot: int, new_cpu_blk: int, req_idx: int = 0) -> None:
        """Vectorized on-device rebinding of `gpu_slot` -> `new_cpu_blk` across request `req_idx`'s KV heads."""
        H = self.cfg.num_kv_heads
        M = self.cfg.max_blocks
        dev = self.device
        hs = self._req_head_slice(req_idx)
        old_cpu = self.gpu_to_cpu[layer, hs, gpu_slot]  # (H,)
        # Clear old reverse entries where cpu_to_gpu[old_cpu] == gpu_slot
        valid_old = old_cpu >= 0
        safe_old = torch.where(valid_old, old_cpu, M)
        c2g_pad = torch.cat([self.cpu_to_gpu[layer, hs], torch.full((H, 1), -1, dtype=torch.int64, device=dev)], dim=1)
        cur_inv = c2g_pad.gather(1, safe_old.unsqueeze(1)).squeeze(1)
        should_clear = valid_old & (cur_inv == gpu_slot)
        c2g_pad.scatter_(1, torch.where(should_clear, old_cpu, M).unsqueeze(1), -1)

        if new_cpu_blk >= 0:
            # Clear any previous slot holding new_cpu_blk
            prev_slot = c2g_pad[:, new_cpu_blk]
            has_prev = (prev_slot >= 0) & (prev_slot != gpu_slot)
            W = self.cfg.resident_blocks
            g2c_pad = torch.cat([self.gpu_to_cpu[layer, hs], torch.full((H, 1), -1, dtype=torch.int64, device=dev)], dim=1)
            g2c_pad.scatter_(1, torch.where(has_prev, prev_slot, W).unsqueeze(1), -1)
            self.gpu_to_cpu[layer, hs].copy_(g2c_pad[:, :W])
            c2g_pad[:, new_cpu_blk] = gpu_slot

        self.cpu_to_gpu[layer, hs].copy_(c2g_pad[:, :M])
        self.gpu_to_cpu[layer, hs, gpu_slot] = new_cpu_blk

    def verify_invariants(self) -> None:
        """Assert strict bijection between `gpu_to_cpu` and `cpu_to_gpu` across all layers/heads."""
        g2c_cpu = self.gpu_to_cpu.detach().cpu()
        c2g_cpu = self.cpu_to_gpu.detach().cpu()
        L, H, W = g2c_cpu.shape
        for l in range(L):
            for h in range(H):
                seen_cpu: set[int] = set()
                for s in range(W):
                    c = int(g2c_cpu[l, h, s].item())
                    if c >= 0:
                        assert c not in seen_cpu, f"Duplicate CPU block {c} in layer {l} head {h}"
                        seen_cpu.add(c)
                        inv = int(c2g_cpu[l, h, c].item())
                        assert inv == s, f"Inverse mismatch: cpu_to_gpu[{l},{h},{c}]={inv} != {s}"
                nz = (c2g_cpu[l, h] >= 0).nonzero(as_tuple=False).flatten().tolist()
                assert set(nz) == seen_cpu, f"Dangling cpu_to_gpu entries in layer {l} head {h}"

    @torch.no_grad()
    def prefill_layer(self, layer: int, k: torch.Tensor, v: torch.Tensor, req_idx: int = 0) -> None:
        cfg = self.cfg
        H, S, D = k.shape
        B = cfg.block_size
        if S > cfg.max_seq_len:
            raise ValueError(f"seq_len {S} exceeds max_seq_len {cfg.max_seq_len}")
        if H != cfg.num_kv_heads or D != cfg.head_dim:
            raise ValueError(f"Shape mismatch: got {(H, S, D)}, expected {(cfg.num_kv_heads, S, cfg.head_dim)}")
        hs = self._req_head_slice(req_idx)

        k_dev = k.to(device=self.device, dtype=cfg.kv_dtype)
        v_dev = v.to(device=self.device, dtype=cfg.kv_dtype)

        num_blocks = (S + B - 1) // B
        padded_len = num_blocks * B
        if padded_len > S:
            pad_k = torch.zeros((H, padded_len - S, D), dtype=cfg.kv_dtype, device=self.device)
            pad_v = torch.zeros((H, padded_len - S, D), dtype=cfg.kv_dtype, device=self.device)
            k_pad = torch.cat([k_dev, pad_k], dim=1)
            v_pad = torch.cat([v_dev, pad_v], dim=1)
        else:
            k_pad, v_pad = k_dev, v_dev

        k_blks = k_pad.view(H, num_blocks, B, D)
        v_blks = v_pad.view(H, num_blocks, B, D)

        last_valid = S - (num_blocks - 1) * B
        if cfg.index_quant == "sphere_int4":
            assert (
                self.sphere_packed is not None
                and self.sphere_scale is not None
                and self.sphere_radii is not None
                and self.sphere_signs is not None
            )
            rope_dim = cfg.resolved_sphere_rope_dim
            if last_valid == B:
                p_out, s_out, r_out = sphere_seal_blocks(k_blks, self.sphere_signs, rope_dim)
                self.sphere_packed[layer, hs, :num_blocks] = p_out
                self.sphere_scale[layer, hs, :num_blocks] = s_out
                self.sphere_radii[layer, hs, :num_blocks] = r_out
            else:
                if num_blocks > 1:
                    p_out, s_out, r_out = sphere_seal_blocks(k_blks[:, : num_blocks - 1], self.sphere_signs, rope_dim)
                    self.sphere_packed[layer, hs, : num_blocks - 1] = p_out
                    self.sphere_scale[layer, hs, : num_blocks - 1] = s_out
                    self.sphere_radii[layer, hs, : num_blocks - 1] = r_out
                p_last, s_last, r_last = sphere_seal_blocks(
                    k_blks[:, num_blocks - 1, :last_valid], self.sphere_signs, rope_dim
                )
                self.sphere_packed[layer, hs, num_blocks - 1] = p_last
                self.sphere_scale[layer, hs, num_blocks - 1] = s_last
                self.sphere_radii[layer, hs, num_blocks - 1] = r_last
        elif cfg.index_quant == "none":
            assert self.k_min is not None and self.k_max is not None
            if num_blocks > 1:
                self.k_min[layer, hs, : num_blocks - 1] = k_blks[:, : num_blocks - 1].amin(dim=2)
                self.k_max[layer, hs, : num_blocks - 1] = k_blks[:, : num_blocks - 1].amax(dim=2)
            self.k_min[layer, hs, num_blocks - 1] = k_blks[:, num_blocks - 1, :last_valid].amin(dim=1)
            self.k_max[layer, hs, num_blocks - 1] = k_blks[:, num_blocks - 1, :last_valid].amax(dim=1)
        else:
            assert self._idx_tail_min is not None and self._idx_tail_max is not None
            blk_min = k_blks.amin(dim=2)
            blk_max = k_blks.amax(dim=2)
            # Last block excludes zero padding
            blk_min[:, -1] = k_blks[:, -1, :last_valid].amin(dim=1)
            blk_max[:, -1] = k_blks[:, -1, :last_valid].amax(dim=1)
            self._write_index_blocks(layer, hs, 0, blk_min, blk_max)
            self._idx_tail_min[layer, hs] = blk_min[:, -1].float()
            self._idx_tail_max[layer, hs] = blk_max[:, -1].float()

        if self._cpu_chunks is not None:
            self._prefill_host_lazy(layer, req_idx, k_blks, v_blks)
        elif cfg.pcie_quant == "int8":
            qk, sk = _quantize_int8_per_token(k_blks)
            qv, sv = _quantize_int8_per_token(v_blks)
            self.cpu_k[layer, hs, :num_blocks].copy_(qk.cpu(), non_blocking=False)
            self.cpu_v[layer, hs, :num_blocks].copy_(qv.cpu(), non_blocking=False)
            self.cpu_k_scale[layer, hs, :num_blocks].copy_(sk.cpu(), non_blocking=False)
            self.cpu_v_scale[layer, hs, :num_blocks].copy_(sv.cpu(), non_blocking=False)
        else:
            self.cpu_k[layer, hs, :num_blocks].copy_(k_blks.cpu(), non_blocking=False)
            self.cpu_v[layer, hs, :num_blocks].copy_(v_blks.cpu(), non_blocking=False)

        self.gpu_to_cpu[layer, hs].fill_(-1)
        self.cpu_to_gpu[layer, hs].fill_(-1)
        self.last_selected_step[layer, hs].zero_()

        if num_blocks <= cfg.resident_blocks:
            local_start_blk = max(cfg.sink_blocks, num_blocks - cfg.local_blocks)
            last_blk = num_blocks - 1
            for b in range(num_blocks):
                if b < cfg.sink_blocks:
                    slot = b
                elif b == last_blk:
                    slot = self.tail_slot
                elif b >= local_start_blk:
                    slot = self._local_slot_for(b)
                else:
                    slot = b
                self.gpu_k[layer, hs, slot].copy_(k_blks[:, b])
                self.gpu_v[layer, hs, slot].copy_(v_blks[:, b])
                self._bind_slot_all_heads(layer, slot, b, req_idx=req_idx)
        else:
            for b in range(cfg.sink_blocks):
                self.gpu_k[layer, hs, b].copy_(k_blks[:, b])
                self.gpu_v[layer, hs, b].copy_(v_blks[:, b])
                self._bind_slot_all_heads(layer, b, b, req_idx=req_idx)

            local_start_blk = num_blocks - cfg.local_blocks
            last_blk = num_blocks - 1
            for b in range(local_start_blk, num_blocks):
                slot = self.tail_slot if b == last_blk else self._local_slot_for(b)
                self.gpu_k[layer, hs, slot].copy_(k_blks[:, b])
                self.gpu_v[layer, hs, slot].copy_(v_blks[:, b])
                self._bind_slot_all_heads(layer, slot, b, req_idx=req_idx)

            sparse_seed_start = max(cfg.sink_blocks, local_start_blk - cfg.sparse_slots)
            for idx, b in enumerate(range(sparse_seed_start, local_start_blk)):
                slot = cfg.sparse_slot_start + idx
                self.gpu_k[layer, hs, slot].copy_(k_blks[:, b])
                self.gpu_v[layer, hs, slot].copy_(v_blks[:, b])
                self._bind_slot_all_heads(layer, slot, b, req_idx=req_idx)

        self.req_layer_seq_len[req_idx][layer] = S

    @torch.no_grad()
    def _prefill_host_lazy(self, layer: int, req_idx: int, k_blks: torch.Tensor, v_blks: torch.Tensor) -> None:
        """Write prefill blocks `(H, n, B, D)` into lazily allocated host chunks; drop stale chunks."""
        assert self._cpu_chunks is not None
        cfg = self.cfg
        cb = cfg.cpu_chunk_blocks
        n = k_blks.shape[1]
        n_chunks = (n + cb - 1) // cb
        chunks = self._cpu_chunks[layer][req_idx]
        stale = [c for c in chunks if c >= n_chunks]
        if stale and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)  # see free_request: raw UVA use is untracked
        for c in stale:
            del chunks[c]
        if cfg.pcie_quant == "int8":
            qk, sk = _quantize_int8_per_token(k_blks)
            qv, sv = _quantize_int8_per_token(v_blks)
            srcs = (qk, qv, sk, sv)
        else:
            srcs = (k_blks, v_blks)
        for c in range(n_chunks):
            lo, hi = c * cb, min(n, (c + 1) * cb)
            ch = self._chunk(layer, req_idx, c, allocate=True)
            assert ch is not None
            for dst, src in zip(ch, srcs):
                dst[:, : hi - lo].copy_(src[:, lo:hi].cpu())

    @torch.no_grad()
    def _flush_block_to_cpu(self, layer: int, src_slot: int, dst_blk: int, req_idx: int = 0) -> None:
        """Flush one GPU KV slot `(H_kv, B, D)` for request `req_idx` to pinned CPU RAM (zero sync on CUDA)."""
        cfg = self.cfg
        hs = self._req_head_slice(req_idx)
        # Eager: views of the full pool with dst = dst_blk. Lazy: one chunk with dst = dst_blk % chunk.
        ck, cv, cks, cvs, dst = self._host_block_target(layer, req_idx, dst_blk, allocate=True)
        if self.device.type == "cuda" and self._uva_ext is not None:
            if cfg.pcie_quant == "int8":
                assert cks is not None and cvs is not None
                if cfg.kv_dtype in (torch.float16, torch.bfloat16):
                    self._uva_ext.uva_store_block_int8_fp16(
                        self.gpu_k[layer, hs],
                        self.gpu_v[layer, hs],
                        ck,
                        cv,
                        cks.squeeze(-1),
                        cvs.squeeze(-1),
                        src_slot,
                        dst,
                    )
                    return
                qk, sk = _quantize_int8_per_token(self.gpu_k[layer, hs, src_slot])
                qv, sv = _quantize_int8_per_token(self.gpu_v[layer, hs, src_slot])
                ck[:, dst].copy_(qk.cpu())
                cv[:, dst].copy_(qv.cpu())
                cks[:, dst].copy_(sk.cpu())
                cvs[:, dst].copy_(sv.cpu())
            else:
                self._uva_ext.uva_store_block_raw(
                    self.gpu_k[layer, hs],
                    self.gpu_v[layer, hs],
                    ck,
                    cv,
                    src_slot,
                    dst,
                )
        else:
            if cfg.pcie_quant == "int8":
                assert cks is not None and cvs is not None
                qk, sk = _quantize_int8_per_token(self.gpu_k[layer, hs, src_slot])
                qv, sv = _quantize_int8_per_token(self.gpu_v[layer, hs, src_slot])
                ck[:, dst].copy_(qk)
                cv[:, dst].copy_(qv)
                cks[:, dst].copy_(sk)
                cvs[:, dst].copy_(sv)
            else:
                ck[:, dst].copy_(self.gpu_k[layer, hs, src_slot])
                cv[:, dst].copy_(self.gpu_v[layer, hs, src_slot])

    @torch.no_grad()
    def flush_tail_to_cpu(self, layer: int | None = None, sync: bool = True, req_idx: int | None = None) -> None:
        """Explicitly flush any partially filled active tail block(s) to pinned CPU RAM.

        When `sync=True` (default), synchronizes the current CUDA stream so host readers
        immediately see the flushed bytes in `self.cpu_k` / `self.cpu_v`.
        """
        layers = [layer] if layer is not None else list(range(self.cfg.num_layers))
        reqs = [req_idx] if req_idx is not None else list(range(self.cfg.batch_size))
        for r in reqs:
            for l_idx in layers:
                s = self.req_layer_seq_len[r][l_idx]
                if s == 0:
                    continue
                blk = (s - 1) // self.cfg.block_size
                slot = blk if blk < self.cfg.sink_blocks else self.tail_slot
                self._flush_block_to_cpu(l_idx, slot, blk, req_idx=r)
        if sync and self.device.type == "cuda":
            torch.cuda.current_stream(self.device).synchronize()

    @torch.no_grad()
    def prepare_new_tail_block(self, layer: int, blk: int, req_idx: int = 0) -> None:
        """Rotate previous tail block into local ring and bind `tail_slot` (or sink slot) to `blk`."""
        cfg = self.cfg
        hs = self._req_head_slice(req_idx)
        h0 = hs.start
        slot = blk if blk < cfg.sink_blocks else self.tail_slot
        if slot == self.tail_slot:
            prev_tail_cpu = (blk - 1) if (blk > cfg.sink_blocks) else -1
            if prev_tail_cpu >= cfg.sink_blocks and cfg.local_blocks > 1:
                ring_slot = self._local_slot_for(prev_tail_cpu)
                if not self.is_sparse_active_for_layer(layer, req_idx=req_idx):
                    displaced = int(self.gpu_to_cpu[layer, h0, ring_slot].item())
                    if displaced >= 0:
                        sparse_row = self.gpu_to_cpu[layer, h0, cfg.sparse_slot_start : cfg.sparse_slot_end]
                        empties = (sparse_row < 0).nonzero(as_tuple=False)
                        if empties.numel() > 0:
                            empty_sparse = cfg.sparse_slot_start + int(empties[0].item())
                            self.gpu_k[layer, hs, empty_sparse].copy_(self.gpu_k[layer, hs, ring_slot])
                            self.gpu_v[layer, hs, empty_sparse].copy_(self.gpu_v[layer, hs, ring_slot])
                            self._bind_slot_all_heads(layer, empty_sparse, displaced, req_idx=req_idx)
                self.gpu_k[layer, hs, ring_slot].copy_(self.gpu_k[layer, hs, self.tail_slot])
                self.gpu_v[layer, hs, ring_slot].copy_(self.gpu_v[layer, hs, self.tail_slot])
                self._bind_slot_all_heads(layer, ring_slot, prev_tail_cpu, req_idx=req_idx)
            elif (
                prev_tail_cpu >= cfg.sink_blocks
                and cfg.local_blocks == 1
                and not self.is_sparse_active_for_layer(layer, req_idx=req_idx)
            ):
                # Preserve the closed tail block in an empty sparse slot while still inside the dense budget.
                sparse_row = self.gpu_to_cpu[layer, h0, cfg.sparse_slot_start : cfg.sparse_slot_end]
                empties = (sparse_row < 0).nonzero(as_tuple=False)
                if empties.numel() > 0:
                    empty_sparse = cfg.sparse_slot_start + int(empties[0].item())
                    self.gpu_k[layer, hs, empty_sparse].copy_(self.gpu_k[layer, hs, self.tail_slot])
                    self.gpu_v[layer, hs, empty_sparse].copy_(self.gpu_v[layer, hs, self.tail_slot])
                    self._bind_slot_all_heads(layer, empty_sparse, prev_tail_cpu, req_idx=req_idx)

        self.gpu_k[layer, hs, slot].zero_()
        self.gpu_v[layer, hs, slot].zero_()
        self._bind_slot_all_heads(layer, slot, blk, req_idx=req_idx)

    @torch.no_grad()
    def append_token_graph_safe(
        self, layer: int, k_new: torch.Tensor, v_new: torch.Tensor, pos_buf: torch.Tensor
    ) -> None:
        """100% CUDA-Graph-safe token append + Quest k_min/k_max update across all `batch_size` requests."""
        if self.cfg.index_quant != "none":
            # The fused kernel updates k_min/k_max in kv_dtype; it has no INT8 + scale variant yet.
            raise NotImplementedError(
                "append_token_graph_safe supports index_quant='none' only; use append_token_layer"
            )
        assert self._uva_ext is not None
        self._uva_ext.append_token_inplace(
            self.gpu_k[layer],
            self.gpu_v[layer],
            self.k_min[layer],
            self.k_max[layer],
            k_new.contiguous(),
            v_new.contiguous(),
            pos_buf,
            self.cfg.sink_blocks,
            self.tail_slot,
            h_per_req=self.cfg.num_kv_heads,
        )

    @torch.no_grad()
    def append_token_layer(
        self, layer: int, k_new: torch.Tensor, v_new: torch.Tensor, req_idx: int = 0
    ) -> None:
        cfg = self.cfg
        pos = self.req_layer_seq_len[req_idx][layer]
        if pos >= cfg.max_seq_len:
            raise RuntimeError(f"Exceeded max_seq_len ({cfg.max_seq_len})")

        hs = self._req_head_slice(req_idx)
        blk = pos // cfg.block_size
        off = pos % cfg.block_size

        expected_shape = (cfg.num_kv_heads, cfg.head_dim)
        if tuple(k_new.shape) != expected_shape or tuple(v_new.shape) != expected_shape:
            raise ValueError(
                f"Expected k_new/v_new shape {expected_shape}, got {tuple(k_new.shape)} / {tuple(v_new.shape)}"
            )
        k_dev = k_new.to(device=self.device, dtype=cfg.kv_dtype)
        v_dev = v_new.to(device=self.device, dtype=cfg.kv_dtype)
        slot = blk if blk < cfg.sink_blocks else self.tail_slot

        if off == 0:
            self.prepare_new_tail_block(layer, blk, req_idx=req_idx)
        if cfg.index_quant == "none":
            assert self.k_min is not None and self.k_max is not None
            if off == 0:
                self.k_min[layer, hs, blk] = k_dev
                self.k_max[layer, hs, blk] = k_dev
            else:
                self.k_min[layer, hs, blk] = torch.minimum(self.k_min[layer, hs, blk], k_dev)
                self.k_max[layer, hs, blk] = torch.maximum(self.k_max[layer, hs, blk], k_dev)
        elif cfg.index_quant == "int8":
            assert self._idx_tail_min is not None and self._idx_tail_max is not None
            kf = k_dev.float()
            if off == 0:
                self._idx_tail_min[layer, hs] = kf
                self._idx_tail_max[layer, hs] = kf
            else:
                torch.minimum(self._idx_tail_min[layer, hs], kf, out=self._idx_tail_min[layer, hs])
                torch.maximum(self._idx_tail_max[layer, hs], kf, out=self._idx_tail_max[layer, hs])
            self._write_index_blocks(
                layer, hs, blk,
                self._idx_tail_min[layer, hs].unsqueeze(1),
                self._idx_tail_max[layer, hs].unsqueeze(1),
            )

        self.gpu_k[layer, hs, slot, off] = k_dev
        self.gpu_v[layer, hs, slot, off] = v_dev

        # Flush completed block once every B tokens via zero-sync CUDA UVA store (and seal SphereIndex).
        if off == cfg.block_size - 1:
            if cfg.index_quant == "sphere_int4":
                assert (
                    self.sphere_packed is not None
                    and self.sphere_scale is not None
                    and self.sphere_radii is not None
                    and self.sphere_signs is not None
                )
                sphere_seal_single_blocks(
                    self.gpu_k[layer, hs, slot].unsqueeze(0),
                    self.sphere_packed[layer].view(cfg.batch_size, cfg.num_kv_heads, cfg.max_blocks, cfg.head_dim // 2),
                    self.sphere_scale[layer].view(cfg.batch_size, cfg.num_kv_heads, cfg.max_blocks),
                    self.sphere_radii[layer].view(cfg.batch_size, cfg.num_kv_heads, cfg.max_blocks, 2),
                    torch.tensor([req_idx], dtype=torch.int64, device=self.device),
                    torch.tensor([blk], dtype=torch.int64, device=self.device),
                    self.sphere_signs,
                    cfg.resolved_sphere_rope_dim,
                )
            self._flush_block_to_cpu(layer, slot, blk, req_idx=req_idx)

        self.req_layer_seq_len[req_idx][layer] += 1

    def valid_token_mask_for_layer(self, layer: int, req_idx: int = 0) -> torch.Tensor:
        """100% on-device boolean mask `(H_kv, W_res * B)` for request `req_idx` with zero CPU-GPU sync."""
        cfg = self.cfg
        H, W, B = cfg.num_kv_heads, cfg.resident_blocks, cfg.block_size
        hs = self._req_head_slice(req_idx)
        s_len = self.req_layer_seq_len[req_idx][layer]
        n_blks = self.num_logical_blocks_for_layer(layer, req_idx=req_idx)
        last_blk = n_blks - 1
        last_valid = s_len - last_blk * B if s_len > 0 else 0

        g2c = self.gpu_to_cpu[layer, hs]  # (H, W) already on self.device!
        occupied = g2c >= 0
        is_last = (g2c == last_blk).unsqueeze(-1)
        valid_within = (~is_last) | (self._token_arange < last_valid)
        return (occupied.unsqueeze(-1) & valid_within).reshape(H, W * B)

    def fetch_blocks_uva(
        self,
        layer: int,
        src_cpu_blocks: torch.Tensor,  # (H, C) on self.device
        dst_gpu_slots: torch.Tensor,   # (H, C) on self.device
        admit_valid: torch.Tensor,     # (H, C) bool on self.device
        stream: torch.cuda.Stream | None = None,
        req_idx: int = 0,
    ) -> None:
        """Zero-sync gather from pinned CPU pool directly into GPU slots (CUDA UVA or CPU fallback)."""
        if src_cpu_blocks.numel() == 0:
            return
        cfg = self.cfg
        hs = self._req_head_slice(req_idx)

        if self._cpu_chunks is not None:
            self._fetch_blocks_lazy(layer, src_cpu_blocks, dst_gpu_slots, admit_valid, stream, req_idx)
            return

        if self.device.type == "cuda" and self._uva_ext is not None:
            ctx = torch.cuda.stream(stream) if stream is not None else torch.no_grad()
            with ctx:
                if cfg.pcie_quant == "int8":
                    assert self.cpu_k_scale is not None and self.cpu_v_scale is not None
                    self._uva_ext.uva_gather_int8_fp16(
                        self.cpu_k[layer, hs],
                        self.cpu_v[layer, hs],
                        self.cpu_k_scale[layer, hs].squeeze(-1),
                        self.cpu_v_scale[layer, hs].squeeze(-1),
                        self.gpu_k[layer, hs],
                        self.gpu_v[layer, hs],
                        src_cpu_blocks.contiguous(),
                        dst_gpu_slots.contiguous(),
                        admit_valid.contiguous(),
                    )
                else:
                    self._uva_ext.uva_gather_raw(
                        self.cpu_k[layer, hs],
                        self.cpu_v[layer, hs],
                        self.gpu_k[layer, hs],
                        self.gpu_v[layer, hs],
                        src_cpu_blocks.contiguous(),
                        dst_gpu_slots.contiguous(),
                        admit_valid.contiguous(),
                    )
        else:
            # Pure PyTorch CPU fallback
            h_idx, c_idx = admit_valid.nonzero(as_tuple=True)
            if h_idx.numel() == 0:
                return
            src_b = src_cpu_blocks[h_idx, c_idx]
            dst_s = dst_gpu_slots[h_idx, c_idx]
            h_abs = h_idx + hs.start
            h_abs_cpu = h_abs.cpu()
            src_b_cpu = src_b.cpu()
            k_g = self.cpu_k[layer, h_abs_cpu, src_b_cpu].to(self.device, non_blocking=True)
            v_g = self.cpu_v[layer, h_abs_cpu, src_b_cpu].to(self.device, non_blocking=True)
            if cfg.pcie_quant == "int8":
                assert self.cpu_k_scale is not None and self.cpu_v_scale is not None
                ks = self.cpu_k_scale[layer, h_abs_cpu, src_b_cpu].to(self.device, non_blocking=True)
                vs = self.cpu_v_scale[layer, h_abs_cpu, src_b_cpu].to(self.device, non_blocking=True)
                k_g = _dequantize_int8_per_token(k_g, ks, cfg.kv_dtype)
                v_g = _dequantize_int8_per_token(v_g, vs, cfg.kv_dtype)
            self.gpu_k[layer, h_abs, dst_s] = k_g
            self.gpu_v[layer, h_abs, dst_s] = v_g

    def _fetch_blocks_lazy(
        self,
        layer: int,
        src_cpu_blocks: torch.Tensor,
        dst_gpu_slots: torch.Tensor,
        admit_valid: torch.Tensor,
        stream: torch.cuda.Stream | None,
        req_idx: int,
    ) -> None:
        """`fetch_blocks_uva` over lazily allocated host chunks."""
        assert self._cpu_chunks is not None
        cfg = self.cfg
        cb = cfg.cpu_chunk_blocks
        hs = self._req_head_slice(req_idx)
        chunks = self._cpu_chunks[layer][req_idx]

        if self.device.type == "cuda" and self._uva_ext is not None:
            # deliberate: one masked gather launch per allocated chunk (zero host sync, reuses the
            # verified eager kernels). Launches scale with allocated chunks (128K / B=16 / 64 = 128 per
            # layer); a device-side chunk pointer table kernel is the fix if launch overhead shows up.
            ctx = torch.cuda.stream(stream) if stream is not None else torch.no_grad()
            with ctx:
                chunk_id = torch.div(src_cpu_blocks, cb, rounding_mode="floor")
                for c, ch in chunks.items():
                    in_c = admit_valid & (chunk_id == c)
                    src_local = torch.where(in_c, src_cpu_blocks - c * cb, -1).contiguous()
                    dst = dst_gpu_slots.contiguous()
                    if cfg.pcie_quant == "int8":
                        self._uva_ext.uva_gather_int8_fp16(
                            ch[0], ch[1], ch[2].squeeze(-1), ch[3].squeeze(-1),
                            self.gpu_k[layer, hs], self.gpu_v[layer, hs],
                            src_local, dst, in_c.contiguous(),
                        )
                    else:
                        self._uva_ext.uva_gather_raw(
                            ch[0], ch[1], self.gpu_k[layer, hs], self.gpu_v[layer, hs],
                            src_local, dst, in_c.contiguous(),
                        )
            return

        h_idx, c_idx = admit_valid.nonzero(as_tuple=True)
        if h_idx.numel() == 0:
            return
        src_b = src_cpu_blocks[h_idx, c_idx]
        dst_s = dst_gpu_slots[h_idx, c_idx]
        h_abs = h_idx + hs.start
        cid = torch.div(src_b, cb, rounding_mode="floor")
        for c in cid.unique().tolist():
            ch = chunks.get(int(c))
            if ch is None:
                raise RuntimeError(f"Fetch of unwritten host chunk {c} (layer {layer}, req {req_idx})")
            sel = cid == c
            hi, loc = h_idx[sel], src_b[sel] - int(c) * cb
            k_g, v_g = ch[0][hi, loc], ch[1][hi, loc]
            if cfg.pcie_quant == "int8":
                k_g = _dequantize_int8_per_token(k_g, ch[2][hi, loc], cfg.kv_dtype)
                v_g = _dequantize_int8_per_token(v_g, ch[3][hi, loc], cfg.kv_dtype)
            self.gpu_k[layer, h_abs[sel], dst_s[sel]] = k_g.to(self.device)
            self.gpu_v[layer, h_abs[sel], dst_s[sel]] = v_g.to(self.device)

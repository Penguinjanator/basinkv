"""OasisKV: Lookahead Sparse KV Prefetching engine (Track A)."""

from .config import OasisConfig
from .pool import TieredKVPool
from .selector import delta_select_and_evict, quest_score_blocks
from .pipeline import AsyncPrefetchCoordinator, sparse_working_set_attention
from .prefix_cache import (
    CacheMode,
    OasisKVSnapshot,
    OasisPrefixCache,
    PrefixCacheConfig,
    PrefixCacheStats,
    build_config_sig,
    chain_block_hashes,
)
from .wht_int4_kv import (
    dequantize_wht_int4_per_token,
    make_wht_kv_signs,
    quantize_wht_int4_per_token,
)

__all__ = [
    "OasisConfig",
    "TieredKVPool",
    "quest_score_blocks",
    "delta_select_and_evict",
    "AsyncPrefetchCoordinator",
    "sparse_working_set_attention",
    "CacheMode",
    "OasisKVSnapshot",
    "OasisPrefixCache",
    "PrefixCacheConfig",
    "PrefixCacheStats",
    "build_config_sig",
    "chain_block_hashes",
    "make_wht_kv_signs",
    "quantize_wht_int4_per_token",
    "dequantize_wht_int4_per_token",
]

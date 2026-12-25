"""复用 example_gqa_bwd 的命令行参数和反向计时。None 表示保留原算子的编译策略。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.flash_attention import example_gqa_bwd as gqa


config = {
    "schedule": {
        "num_stages": 2,
        "coalesced_width": 4,
        "prefer_instruction": "cp_async",
        "gemm_warp_policy": 1,
        "pipeline_stage": [0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1],
        "pipeline_order": [0, 4, 5, 6, 7, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        "tile_grouping": 4,
        "synchronization": "auto",
        "buffer_reuse": "aggressive",
        "loop_interchange": False,
        "hoist_invariant_load": True,
        "reuse_predicate": False,
        "epilogue_fusion": False,
        "loop_fusion": False,
        "reduction_fusion": True,
        "buffer_versions": 1,
        "per_buffer_cache_policy": {
            "Q": "evict_normal",
            "dO": "evict_normal",
            "K": "evict_normal",
            "V": "evict_normal",
            "lse": "evict_last",
            "Delta": "evict_last",
        },
    },
    "tir": {
        "auto_max_step": 0,
        "auto_max_extent": 0,
        "unroll_local_access": 0,
        "layout_cost_model": "register-count",
        "enable_async_copy": True,
    },
    "ptxas": {
        "register-usage-level": 2,
        "force-load-cache": "cs",
        "force-store-cache": "cs",
        "opt-level": 3,
        "maxrregcount": 204,
    },
}


def main(dials, *, use_atomic=True):
    return gqa.run_benchmark(["--use_atomic" if use_atomic else "--use_split"], dials=dials)


if __name__ == "__main__":
    gqa.run_benchmark(dials=config)

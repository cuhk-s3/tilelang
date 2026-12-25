"""复用 example_gemm 的编译和计时流程。None 表示保留原算子的编译策略。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from gemm.example_gemm import main


config = {
    "schedule": {
        "num_stages": None,
        "coalesced_width": None,
        "prefer_instruction": None,
        "gemm_warp_policy": None,
        "pipeline_stage": None,
        "pipeline_order": None,
        "tile_grouping": None,
        "synchronization": None,
        "buffer_reuse": None,
        "loop_interchange": None,
        "hoist_invariant_load": None,
        "reuse_predicate": None,
        "epilogue_fusion": None,
        "loop_fusion": None,
        "reduction_fusion": None,
        "buffer_versions": None,
        "per_buffer_cache_policy": None,
    },
    "tir": {
        "auto_max_step": None,
        "auto_max_extent": None,
        "unroll_local_access": None,
        "layout_cost_model": None,
        "enable_async_copy": None,
    },
    "ptxas": {
        "register-usage-level": None,
        "force-load-cache": None,
        "force-store-cache": None,
        "opt-level": None,
        "maxrregcount": None,
    },
}


if __name__ == "__main__":
    main(dials=config)

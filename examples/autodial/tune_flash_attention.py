"""复用 example_gqa_bwd 的命令行参数和反向计时。None 表示保留原算子的编译策略。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from examples.flash_attention import example_gqa_bwd as gqa


config = {'schedule': {'num_stages': None,
              'coalesced_width': None,
              'prefer_instruction': None,
              'gemm_warp_policy': None,
              'pipeline_stage': None,
              'pipeline_order': None,
              'tile_grouping': None,
              'synchronization': None,
              'buffer_reuse': None,
              'loop_interchange': None,
              'hoist_invariant_load': None,
              'reuse_predicate': None,
              'epilogue_fusion': None,
              'loop_fusion': None,
              'reduction_fusion': None,
              'buffer_versions': None,
              'per_buffer_cache_policy': None},
 'tir': {'auto_max_step': 0,
         'auto_max_extent': 0,
         'unroll_local_access': 0,
         'layout_cost_model': 'register-count',
         'enable_async_copy': False},
 'ptxas': {'register-usage-level': 2,
           'force-load-cache': 'cs',
           'force-store-cache': 'cs',
           'opt-level': 3,
           'maxrregcount': 204}}


def main(dials, *, use_atomic=True):
    return gqa.run_benchmark(["--use_atomic" if use_atomic else "--use_split"], dials=dials)


if __name__ == "__main__":
    gqa.run_benchmark(dials=config)

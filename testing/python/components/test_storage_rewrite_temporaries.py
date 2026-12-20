import tilelang
import tilelang.testing
from tilelang import language as T


@tilelang.jit
def _distinct_temporaries():
    num_tokens = T.dynamic("num_tokens")

    @T.prim_func
    def kernel(x: T.Tensor[(num_tokens,), T.float]):
        with T.Kernel(num_tokens, threads=32) as pid:
            read = T.alloc_var(T.int)
            read = x[pid]

            write = T.alloc_var(T.int)
            write = read * 2
            x[pid] = write

    return kernel


@tilelang.testing.requires_cuda
def test_storage_rewrite_keeps_distinct_temporaries():
    source = tilelang.lower(_distinct_temporaries.get_tir(), target="cuda").kernel_source
    assert "read = (read * 2);" not in source
    assert "write = (read * 2);" in source


if __name__ == "__main__":
    tilelang.testing.main()

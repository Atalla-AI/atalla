"""CPU-only static guard (simulation boundary): the CuPy sparse incidence matrix must not use integer data.

The real behaviour is verified only on a GPU (see the notebooks' cupy-gpu validation); this test just prevents re-introducing the integer dtype
that made GPU Jaccard fail on a real device."""
import ast
import pathlib

SOURCE = pathlib.Path(__file__).resolve().parents[1] / "src/atalla/engines/rapids_worker.py"


def test_jaccard_incidence_matrix_uses_float_data():
    tree = ast.parse(SOURCE.read_text())
    function = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "op_jaccard_pairs")
    text = ast.get_source_segment(SOURCE.read_text(), function)
    assert 'cupy.ones(len(row), dtype="float64")' in text
    assert 'dtype="int32"), (row, codes)' not in text
    assert "cupy.rint(" in text  # counts converted back to exact int64


def test_worker_preloads_nccl_before_importing_cuvs():
    """Static guard: cuVS needs NCCL from another site-packages on molab; both import sites preload it first (found on a real GPU)."""
    text = SOURCE.read_text()
    for marker in ("def op_cuvs_search(workdir, request, cupy, cudf):\n    nccl = preload_nccl()", 'if component == "cuvs":\n        preload_nccl()'):
        assert marker in text
    assert "LD_LIBRARY_PATH" not in text.split("def preload_nccl")[1].split("def smoke")[0].replace("No environment variable", "")

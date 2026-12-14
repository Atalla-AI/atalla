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

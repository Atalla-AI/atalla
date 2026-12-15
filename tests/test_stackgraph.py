from atalla.compatibility import stackgraph as sg


def snap(**dists):
    return {"distributions": [{"name": n, "version": v[0], "requires_dist": v[1]} for n, v in dists.items()]}


BASE = snap(numba=("0.68.0", []), torch=("2.11.0", []), triton=("3.6.0", []), **{"atalla-ai": ("0.1.0a12", ["numba>=0.60", "torch==2.11.0"])})


def test_classification():
    assert sg.classify("atalla-ai") == "sdk" and sg.classify("cudf-cu13") == "rapids" and sg.classify("Triton") == "torch-stack"
    assert sg.classify("nvidia-cublas") == "cuda" and sg.classify("marimo") == "marimo" and sg.classify("vllm") == "vllm" and sg.classify("requests") == "library"


def test_satisfied_edges_have_no_conflicts():
    g = sg.build({"base": BASE})
    assert g["conflicts"] == [] and g["summary"]["violated_or_missing"] == 0
    assert {e["state"] for e in g["edges"]} == {"satisfied"}


def test_violated_and_missing_edges_are_conflicts():
    env = snap(numba=("0.68.0", []), **{"x": ("1", ["numba<0.65", "ghost>=1"])})
    g = sg.build({"base": env})
    assert {(c["requires"], c["state"]) for c in g["conflicts"]} == {("numba", "violated"), ("ghost", "missing")}


def test_extras_and_false_markers_are_not_edges():
    env = snap(a=("1", ['b; extra == "gpu"', 'c; python_version < "3.9"', 'd; sys_platform == "linux"']), d=("2", []))
    g = sg.build({"e": env})
    assert [e["requires"] for e in g["edges"]] == ["d"]


def test_unparsable_requirement_is_unknown_not_satisfied():
    env = snap(a=("1", ["this is not a requirement ((("]))
    assert sg.build({"e": env})["summary"]["unknown_edges"] == 1


def test_isolated_environment_difference_is_intentional():
    rapids = snap(numba=("0.64.0", []), **{"cudf-cu13": ("26.12.0", ["numba<0.65,>=0.60"])})
    g = sg.build({"base": BASE, "rapids": rapids}, isolated={"rapids": "cuDF caps numba"})
    diff = {d["name"]: d["classification"] for d in g["differences"]}
    assert diff["numba"] == "INTENTIONAL_ISOLATION" and g["conflicts"] == []


def test_same_env_difference_without_isolation_is_unintended():
    other = snap(numba=("0.65.0", []))
    g = sg.build({"a": BASE, "b": other})
    assert {d["name"]: d["classification"] for d in g["differences"]}["numba"] == "UNINTENDED_DIFFERENCE"


def test_components_are_nodes_with_identity_and_edges():
    comp = [{"kind": "model", "name": "Qwen/Qwen2.5-0.5B-Instruct", "revision": "7ae5", "env": "base", "requires": ["torch>=2.5"]},
            {"kind": "native", "name": "_C_stable_libtorch", "version": "x", "sha256": "ab" * 32, "env": "base"}]
    g = sg.build({"base": BASE}, components=comp)
    kinds = {n["kind"] for n in g["nodes"]}
    assert {"model", "native"} <= kinds
    assert any(n["identity"].get("sha256") == "ab" * 32 for n in g["nodes"])


def test_unknown_component_kind_is_refused():
    try:
        sg.build({"base": BASE}, components=[{"kind": "banana", "name": "x"}])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_fingerprint_is_deterministic_and_changes_with_content():
    a, b = sg.build({"base": BASE}), sg.build({"base": BASE})
    assert a["fingerprint"] == b["fingerprint"]
    assert sg.build({"base": snap(numba=("0.69.0", []))})["fingerprint"] != a["fingerprint"]


def test_monitoring_reports_changes_and_new_conflicts():
    before = sg.build({"base": BASE})
    after_env = snap(numba=("0.59.0", []), torch=("2.11.0", []), triton=("3.6.0", []), **{"atalla-ai": ("0.1.0a12", ["numba>=0.60", "torch==2.11.0"])})
    d = sg.changed_nodes(before, sg.build({"base": after_env}))
    assert d["changed"] == ["base:numba 0.68.0 -> 0.59.0"] and len(d["new_conflicts"]) == 1 and d["resolved_conflicts"] == []


def test_upstream_vllm_conflicts_with_the_molab_baseline_are_detected():
    env = snap(numba=("0.65.0", ["llvmlite<0.48,>=0.47"]), llvmlite=("0.50.0", []), setuptools=("81.0.0", []), **{"apache-tvm-ffi": ("0.1.14.post1", []),
               "nvidia-cutlass-dsl": ("4.4.2", [])})
    env["distributions"].append({"name": "vllm", "version": "0.25.1", "requires_dist": ["numba==0.65.0", "setuptools<81.0.0,>=77.0.3", "apache-tvm-ffi==0.1.9",
                                                                                      "nvidia-cutlass-dsl[cu13]==4.5.2"]})
    got = {(c["requires"], c["state"]) for c in sg.build({"upstream": env})["conflicts"]}
    assert got == {("llvmlite", "violated"), ("setuptools", "violated"), ("apache-tvm-ffi", "violated"), ("nvidia-cutlass-dsl", "violated")}

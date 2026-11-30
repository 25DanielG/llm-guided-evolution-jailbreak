import ast
from pathlib import Path


def load_behavior_diversity_function():
    source = Path("run_improved.py").read_text(encoding="utf-8")
    tree = ast.parse(source)

    node = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_behavior_profile_diversity"
    )

    module = ast.Module(body=[node], type_ignores=[])
    code = compile(module, "<behavior-diversity-test>", "exec")

    namespace = {}
    exec(code, namespace)

    return namespace


def test_behavior_profile_diversity_identifies_outlier():
    fake_profiles = {
        "A": {"b1": 1.0, "b2": 1.0, "b3": 0.0},
        "B": {"b1": 1.0, "b2": 1.0, "b3": 0.0},
        "C": {"b1": 0.0, "b2": 0.0, "b3": 1.0},
    }

    namespace = load_behavior_diversity_function()
    namespace["_case_scores_for_gene"] = lambda gene_id: fake_profiles[gene_id]

    result = namespace["_behavior_profile_diversity"](["A", "B", "C"])

    assert result[0] == 0.5
    assert result[1] == 0.5
    assert result[2] == 1.0

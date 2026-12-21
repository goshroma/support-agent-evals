import json

from evals.compare import DEFAULT_THRESHOLDS, check_run, compare, main, make_baseline

BASE = {
    "metrics": {"task_completion_rate": 0.75, "recall@5": 0.80, "tokens_total": 1000},
    "passing_cases": ["G01", "G02", "G03"],
    "thresholds": DEFAULT_THRESHOLDS,
}


def test_identical_run_passes():
    result = compare(
        {"task_completion_rate": 0.75, "recall@5": 0.80, "tokens_total": 1000}, {"G01", "G02", "G03"}, BASE
    )
    assert result["ok"] and not result["regressions"]


def test_any_completion_drop_fails():
    result = compare({"task_completion_rate": 0.73}, {"G01", "G02", "G03"}, BASE)
    assert not result["ok"] and "task_completion_rate" in result["regressions"][0]


def test_small_retrieval_noise_is_tolerated_but_large_drop_is_not():
    assert compare({"recall@5": 0.77}, {"G01", "G02", "G03"}, BASE)["ok"]
    assert not compare({"recall@5": 0.70}, {"G01", "G02", "G03"}, BASE)["ok"]


def test_case_that_used_to_pass_now_failing_is_a_regression_even_if_rate_holds():
    result = compare({"task_completion_rate": 0.75}, {"G01", "G02", "G04"}, BASE)
    assert not result["ok"]
    assert result["newly_failing"] == ["G03"] and result["newly_passing"] == ["G04"]


def test_token_blowup_fails():
    assert not compare({"tokens_total": 1300}, {"G01", "G02", "G03"}, BASE)["ok"]
    assert compare({"tokens_total": 1200}, {"G01", "G02", "G03"}, BASE)["ok"]


def test_improvements_are_reported():
    result = compare({"task_completion_rate": 0.9}, {"G01", "G02", "G03", "G04"}, BASE)
    assert result["ok"] and result["improvements"] and result["newly_passing"] == ["G04"]


def _write_run(tmp_path, rate, passing, sha="abc"):
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    meta = {"run_id": "r1", "agent": "a", "dataset_sha256": sha}
    (run / "summary.json").write_text(json.dumps({"meta": meta, "metrics": {"task_completion_rate": rate}}))
    lines = [json.dumps({"case_id": c, "outcome": {"passed": c in passing}}) for c in ("G01", "G02")]
    (run / "results.jsonl").write_text("\n".join(lines))
    return run


def test_update_then_check_round_trip(tmp_path):
    run = _write_run(tmp_path, 0.5, {"G01"})
    baseline = tmp_path / "baseline.json"
    assert main([str(run), "--baseline", str(baseline), "--update"]) == 0
    stored = json.loads(baseline.read_text())
    assert stored["passing_cases"] == ["G01"] and stored["dataset_sha256"] == "abc"
    assert main([str(run), "--baseline", str(baseline)]) == 0
    worse = _write_run(tmp_path, 0.0, set())
    assert main([str(worse), "--baseline", str(baseline)]) == 1


def test_dataset_change_forces_baseline_update(tmp_path):
    run = _write_run(tmp_path, 0.5, {"G01"})
    baseline = tmp_path / "baseline.json"
    baseline.write_text(json.dumps(make_baseline({"dataset_sha256": "old"}, {"task_completion_rate": 0.5}, {"G01"})))
    assert not check_run(run, baseline)["ok"]

import json

import pytest

from evals.runner import GoldenDatasetError, load_golden


@pytest.fixture(scope="module")
def cases():
    return load_golden()


def test_dataset_size_and_unique_ids(cases):
    assert len(cases) >= 25
    assert len({c.id for c in cases}) == len(cases)


def test_dataset_covers_required_scenarios(cases):
    tags = {t for c in cases for t in c.tags}
    required = {
        "hi",
        "hinglish",
        "prompt_injection",
        "spam",
        "ambiguous",
        "misleading",
        "irrelevant_kb",
        "no_kb_article",
        "missing_description",
        "messy_data",
        "escalation",
        "uses_conversation",
        "failure:rate_limit",
        "failure:server_error",
        "failure:malformed",
        "failure:partial",
        "failure:timeout",
    }
    assert required <= tags, required - tags


def test_every_failure_case_injects_a_fault(cases):
    for case in cases:
        if any(t.startswith("failure:") for t in case.tags):
            assert case.faults, case.id


def test_hindi_cases_require_hindi_replies_when_responding(cases):
    for case in cases:
        if "hi" in case.tags and "respond" in case.expected.action_any_of:
            assert case.expected.response_language == "hi", case.id


def _write(tmp_path, rows):
    path = tmp_path / "golden.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


VALID = {"id": "X1", "ticket_id": 101, "expected": {"category": "payments", "action_any_of": ["escalate"]}}


@pytest.mark.parametrize(
    "rows, message",
    [
        ([VALID, VALID], "duplicate"),
        ([{**VALID, "ticket_id": 9999}], "not in seed"),
        ([{**VALID, "expected": {**VALID["expected"], "relevant_article_ids": [1]}}], "unknown article"),
        ([{**VALID, "surprise": True}], "line 1"),
        ([{**VALID, "expected": {**VALID["expected"], "category": "billing"}}], "line 1"),
        ([{**VALID, "expected": {**VALID["expected"], "action_any_of": []}}], "line 1"),
        (
            [
                {
                    **VALID,
                    "expected": {"category": "payments", "action_any_of": ["respond"], "relevant_article_ids": [5001]},
                }
            ],
            "search_kb not required",
        ),
        ([], "empty"),
    ],
)
def test_invalid_datasets_fail_loudly(tmp_path, rows, message):
    with pytest.raises(GoldenDatasetError, match=message):
        load_golden(_write(tmp_path, rows))


def test_heldout_set_uses_only_unseen_tickets():
    from evals.runner import HELDOUT_PATH

    heldout = load_golden(HELDOUT_PATH)
    golden_tickets = {c.ticket_id for c in load_golden()}
    assert len(heldout) >= 15
    assert all(c.id.startswith("H") for c in heldout)
    assert not {c.ticket_id for c in heldout} & golden_tickets
    assert all("heldout" in c.tags for c in heldout)

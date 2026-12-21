import numpy as np
import pytest

from agent.graph import run_agent
from agent.state import Classification
from evals.runner import load_golden, run_eval
from replay.cassette import (
    Cassette,
    CassetteError,
    CassetteMiss,
    RecordingEmbedder,
    RecordingLLM,
    ReplayEmbedder,
    ReplayLLM,
    active_cassette,
    mode,
    reset_active,
)
from retrieval.embeddings import HashingEmbedder
from src.tools import knowledge
from tests.agent.test_agent_in_harness import scripted

CASES = [c for c in load_golden() if c.id in {"G09", "G23", "G01", "G15"}]


@pytest.fixture
def cassette_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CASSETTE_DIR", str(tmp_path / "cassette"))
    monkeypatch.setenv("KB_RETRIEVER", "hybrid")
    monkeypatch.setenv("KB_EMBEDDER", "hashing")

    def switch(new_mode):
        monkeypatch.setenv("AGENT_LLM_MODE", new_mode)
        reset_active()
        knowledge.reset()

    yield switch
    reset_active()
    knowledge.reset()


def counting(inner):
    calls = []

    class Counting:
        name = inner.name

        async def structured(self, system, user, schema):
            calls.append(schema.__name__)
            return await inner.structured(system, user, schema)

    return Counting(), calls


async def test_record_then_replay_reproduces_every_outcome(mock_url, cassette_env):
    cassette_env("record")
    live, live_calls = counting(scripted())
    recorder = RecordingLLM(live, active_cassette())

    async def record_agent(task, tools):
        return (await run_agent(task, tools, recorder, retry_delay_s=0))[0]

    recorded = await run_eval(record_agent, CASES, mock_url)
    active_cassette().meta["model"] = recorder.name
    active_cassette().save()
    assert live_calls

    cassette_env("replay")
    player = ReplayLLM(active_cassette())

    async def replay_agent(task, tools):
        return (await run_agent(task, tools, player, retry_delay_s=0))[0]

    replayed = await run_eval(replay_agent, CASES, mock_url)
    assert [o.checks for o in replayed["outcomes"]] == [o.checks for o in recorded["outcomes"]]
    assert [r["result"] for r in replayed["records"]] == [r["result"] for r in recorded["records"]]
    assert replayed["metrics"]["cassette_unused"] == 0
    assert replayed["metrics"]["errors"] == 0

    again = await run_eval(replay_agent, CASES, mock_url)
    assert again["metrics"]["cassette_unused"] == 0

    partial = await run_eval(replay_agent, CASES[:1], mock_url)
    assert partial["metrics"]["cassette_unused"] > 0


async def test_prompt_change_misses_and_is_reported_as_error(mock_url, cassette_env, tmp_path):
    cassette_env("record")
    recorder = RecordingLLM(scripted(), active_cassette())
    await run_eval(lambda t, tools: _run(t, tools, recorder), CASES[:1], mock_url)
    active_cassette().meta["model"] = recorder.name
    active_cassette().save()

    cassette_env("replay")
    player = ReplayLLM(active_cassette())

    async def changed_agent(task, tools):
        await player.structured("a different system prompt", "ticket", Classification)

    run = await run_eval(changed_agent, CASES[:1], mock_url)
    assert run["metrics"]["errors"] == 1
    assert "CassetteMiss" in run["records"][0]["error"]


async def _run(task, tools, llm):
    return (await run_agent(task, tools, llm, retry_delay_s=0))[0]


def test_version_mismatch_is_refused(tmp_path):
    cassette = Cassette(tmp_path, {"prompt_version": "v3"})
    cassette.check_compatible({"prompt_version": "v3", "agent_version": None})
    with pytest.raises(CassetteError, match="re-record"):
        cassette.check_compatible({"prompt_version": "v4"})


def test_missing_cassette_gives_actionable_error(tmp_path):
    with pytest.raises(CassetteError, match="AGENT_LLM_MODE=record"):
        Cassette.load(tmp_path / "nothing")


async def test_embeddings_round_trip_through_float16(tmp_path):
    cassette = Cassette(tmp_path, {"embedder_name": "hashing"})
    recorder = RecordingEmbedder(HashingEmbedder(), cassette)
    original = await recorder.embed(["refund timeline", "kyc documents"])
    cassette.meta["model"] = "x"
    cassette.save()
    loaded = Cassette.load(tmp_path)
    replayed = await ReplayEmbedder(loaded).embed(["refund timeline", "kyc documents"])
    assert np.allclose(original, replayed, atol=1e-3)
    with pytest.raises(CassetteMiss):
        await ReplayEmbedder(loaded).embed(["never recorded"])


def test_repeated_identical_prompts_replay_in_order(tmp_path):
    cassette = Cassette(tmp_path)
    cassette.record_llm("k", "Reply", {"n": 1}, {})
    cassette.record_llm("k", "Reply", {"n": 2}, {})
    assert cassette.next_llm("k")["response"] == {"n": 1}
    assert cassette.next_llm("k")["response"] == {"n": 2}
    with pytest.raises(CassetteMiss):
        cassette.next_llm("k")
    cassette.rewind()
    assert cassette.unused_llm() == 2


def test_invalid_mode(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_MODE", "dry-run")
    with pytest.raises(CassetteError):
        mode()

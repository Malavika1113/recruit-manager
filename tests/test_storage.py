from __future__ import annotations

from talent_agent.domain.schemas import CandidateProfile
from talent_agent.ingestion import parse_resume
from talent_agent.storage.base import bm25_rank, reciprocal_rank_fusion


def _index(store, path):
    parsed = parse_resume(path.name, path.read_bytes())
    name = parsed.text.splitlines()[0]
    return store.save_candidate(parsed, CandidateProfile(full_name=name, summary=""))


def test_rrf_rewards_agreement():
    scores = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a"]])
    assert max(scores, key=scores.get) in {"a", "b"}
    assert scores["c"] < scores["a"]


def test_bm25_ranks_relevant_doc_first():
    docs = {"1": "kafka event pipeline", "2": "react frontend", "3": "kafka kafka streams"}
    assert bm25_rank("kafka streams", docs)[0] == "3"
    assert "2" not in bm25_rank("kafka", docs)


def test_hybrid_search_finds_evidence_and_filters_by_candidate(store, sample_resume_paths):
    records = {r.profile.full_name: r for r in (_index(store, p) for p in sample_resume_paths)}
    hits = store.search("Kafka event pipeline millions of events", k=3)
    assert hits and "kafka" in hits[0].content.lower()

    marcus = records["Marcus Okafor"]
    scoped = store.search("Kafka", k=5, candidate_ids=[marcus.candidate_id])
    assert scoped and all(h.candidate_id == marcus.candidate_id for h in scoped)


def test_same_file_is_deduplicated(store, sample_resume_paths):
    first = _index(store, sample_resume_paths[0])
    assert store.find_candidate_by_hash(first.file_hash).candidate_id == first.candidate_id
    second = _index(store, sample_resume_paths[0])
    assert second.candidate_id == first.candidate_id
    assert len(store.list_candidates()) == 1

import io
import json
from http.client import IncompleteRead

import numpy as np
import pytest

from claims import retrieval as R
from claims.corpora import passage
from claims.io import append_jsonl, load_config, load_passages, read_jsonl

OPT = load_config()["retrieval"]
Q = {"id": "q1", "question": "Which nerve exits the stylomastoid foramen?",
     "options": {"A": "Facial nerve", "B": "Vagus nerve"}, "answer": "A", "subject": "anatomy"}
LONG = "A 45 year old man presents with crushing chest pain radiating to the left arm"


class FakeEngine:
    """Embeds a text as its counts of a few words, and answers every prompt with a fixed text."""
    cfg = {"models": {"embedding": "fake"}}
    vocab = ("facial", "vagus", "insulin", "aspirin", "gout")

    def embed(self, texts):
        v = np.array([[t.lower().count(w) + 1e-3 for w in self.vocab] for t in texts], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    def generate(self, prompts, max_tokens):
        return ['\n"stylomastoid foramen nerve"\nextra' if p.endswith("Search query:") else " A. Facial nerve. "
                for p in prompts]


def test_queries_join_rewrite_options_and_hyde():
    row = R.make_queries([Q], FakeEngine(), OPT)[0]
    assert row == {"id": "q1", "rewrite": "stylomastoid foramen nerve", "hyde": "A. Facial nerve."}
    assert R.full_query(Q, row).splitlines() == ["stylomastoid foramen nerve", "A. Facial nerve", "B. Vagus nerve",
                                                 "A. Facial nerve."]
    assert R.full_query(Q, None).startswith("Which nerve")


@pytest.mark.parametrize("raw, clean", [
    ("Homeostasis definition in medical textbooks and PubMed.", "Homeostasis definition"),
    ("gene coding sequences terminology PubMed", "gene coding sequences terminology"),
    ("anatomy involved in rectal examination PubMed textbooks", "anatomy involved in rectal examination"),
    ("Blackouts dizziness medical textbooks PubMed", "Blackouts dizziness"),
    ("erythema definition medical textbook PubMed\nmore", "erythema definition"),
    ('"Type I muscle fibers characteristics"', "Type I muscle fibers characteristics"),
    ("in vivo medical imaging and MRI", "in vivo medical imaging and MRI"), ("", "")])
def test_rewrite_does_not_search_for_the_sources_themselves(raw, clean):
    assert R.clean_rewrite(raw) == clean


def test_leak_ratio_finds_a_copied_question_only():
    assert R.leak_ratio(LONG, f"Case: {LONG}. Answer: MI", 8) == 1.0
    assert R.leak_ratio(LONG, "Chest pain radiating to the left arm suggests ischemia", 8) == 0.0
    assert R.leak_ratio("Too short?", "Too short?", 8) == 0.0


def test_source_pmid_must_be_a_pubmed_id():
    assert R.source_pmid("21645374") == R.source_pmid("pubmedqa-21645374") == "21645374"
    with pytest.raises(ValueError):
        R.source_pmid("pubmedqa-17")


def test_rrf_rewards_agreement():
    assert R.rrf([[1, 2, 3], [3, 1, 4]], 60)[:2] == [1, 3]


def test_dense_search_is_exact_across_blocks():
    rng = np.random.default_rng(0)
    m, q = rng.normal(size=(300, 16)).astype(np.float32), rng.normal(size=(4, 16)).astype(np.float32)
    scores = q @ m.T
    got = np.take_along_axis(scores, np.array(R.dense_search(m, q, k=5, block=64)), axis=1)
    assert np.allclose(got, -np.sort(-scores, axis=1)[:, :5], atol=0.05)      # fp16 may swap near-ties


XML = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID><Article>
<ArticleTitle>Colchicine for <i>gout</i></ArticleTitle><Abstract><AbstractText Label="AIM">Gout is common.</AbstractText>
<AbstractText Label="RESULTS">Colchicine helped.</AbstractText></Abstract></Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>456</PMID><Article><ArticleTitle>No abstract</ArticleTitle></Article>
</MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def test_parse_pubmed_xml():
    assert R.parse_pubmed_xml(XML) == {"123": {"title": "Colchicine for gout",
                                               "text": "AIM: Gout is common. RESULTS: Colchicine helped."}}


def test_pubmed_retries_truncated_xml_without_caching_partial_data(tmp_path, monkeypatch):
    class Truncated(io.BytesIO):
        def read(self):
            raise IncompleteRead(b"<PubmedArticleSet>")

    responses = iter([Truncated(), io.BytesIO(XML.encode())])
    monkeypatch.setattr(R.time, "sleep", lambda _: None)
    monkeypatch.setattr(R.urllib.request, "urlopen", lambda url, timeout: next(responses))
    append_jsonl(tmp_path / "search.jsonl", [{"term": "gout", "pmids": ["123"]}])
    hits = R.PubMed(tmp_path).search(["gout"])
    assert hits[0][0]["pid"] == "pubmed:123"
    assert len(read_jsonl(tmp_path / "abstracts.jsonl")) == 1
    assert R.PubMed(tmp_path).search(["gout"]) == hits


def test_pubmed_widens_a_narrow_search_and_reuses_its_cache(tmp_path, monkeypatch):
    calls = []

    def fake_get(self, endpoint, **params):
        calls.append((endpoint, params.get("term")))
        if endpoint == "efetch.fcgi":
            return XML
        ids = ["456"] if " OR " not in params["term"] else ["456", "123"]
        return json.dumps({"esearchresult": {"idlist": ids}})

    monkeypatch.setattr(R.PubMed, "_get", fake_get)
    first = R.PubMed(tmp_path).search(["colchicine gout", "colchicine gout"])
    assert [p["pid"] for p in first[0]] == ["pubmed:123"] and first[0] == first[1]
    assert calls == [("esearch.fcgi", "colchicine gout"), ("esearch.fcgi", "colchicine OR gout"), ("efetch.fcgi", None)]
    assert R.PubMed(tmp_path).search(["colchicine gout"]) == first[:1] and len(calls) == 3


def small_corpus(root):
    texts = ["The facial nerve leaves the skull through the stylomastoid foramen.",
             "The vagus nerve passes through the jugular foramen.", "Insulin lowers blood glucose.",
             "Aspirin inhibits cyclooxygenase.", "Gout is treated with colchicine."]
    R.build_corpus("textbooks", [passage("textbooks", str(i), "", t) for i, t in enumerate(texts)], FakeEngine(), root)
    return R.Corpus("textbooks", root)


class FakePubMed:
    def search(self, terms):
        return [[passage("pubmed", "21645374", "Source", "facial facial"), passage("pubmed", "7", "Leak", LONG),
                 passage("pubmed", "22222222", "Other", "facial nerve palsy")] for _ in terms]


def test_pubmedqa_never_returns_its_source_article_or_a_copied_question(tmp_path):
    q = {**Q, "id": "21645374", "question": LONG + " facial?"}
    rows, stats = R.retrieve("pubmedqa", [q], {}, [small_corpus(tmp_path)], FakeEngine(), FakePubMed(), OPT)
    passages = rows[0]["passages"]
    assert [p["pid"] for p in passages if p["source"] == "pubmed"] == ["pubmed:22222222"]
    assert passages[0]["pid"] == "textbooks:0" and len(passages) == 4
    assert stats["pubmed"] == {"returned": 1, "questions_short": 1, "source_article_removed": 1, "too_long": 0,
                               "repeated_text": 0, "leaks_removed": {"count": 1, "pids": ["pubmed:7"]}}
    other, _ = R.retrieve("mmlu_test", [q], {}, [], FakeEngine(), FakePubMed(), OPT)
    assert "pubmed:21645374" in [p["pid"] for p in other[0]["passages"]]       # only PubMedQA bans it


def test_keep_skips_proceedings_and_repeated_texts():
    docs = [{"pid": str(i), "title": "", "text": t}
            for i, t in enumerate(["word " * (OPT["max_words"] + 1), "word " * OPT["max_words"], "same", "same", "last"])]
    stats = {"returned": 0, "questions_short": 0, "source_article_removed": 0, "too_long": 0, "repeated_text": 0,
             "leaks_removed": []}
    assert [d["pid"] for d in R.keep(LONG, docs, OPT, stats)] == ["1", "2", "4"]
    assert (stats["too_long"], stats["repeated_text"], stats["returned"]) == (1, 1, 3)


def test_command_line_runs_from_questions_to_passages(tmp_path, monkeypatch):
    import claims.io
    import claims.llm

    for module in (R, claims.io):
        monkeypatch.setattr(module, "PROCESSED", tmp_path / "processed")
    monkeypatch.setattr(R, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(claims.llm, "ModelEngine", lambda cfg, backend: FakeEngine())
    small_corpus(tmp_path)
    questions = [{**Q, "id": f"q{i}"} for i in range(5)]
    append_jsonl(tmp_path / "processed" / "questions_mini.jsonl", questions)
    tail = ["--split", "mini", "--corpora", "textbooks", "--root", str(tmp_path)]
    R.main(["queries", "--split", "mini", "--shard", "0/2"])
    with pytest.raises(SystemExit, match="2 questions have no query"):
        R.main(["retrieve", *tail])
    for _ in range(2):                                                          # the second run adds nothing
        R.main(["queries", "--split", "mini", "--shard", "1/2"])
    assert len(read_jsonl(tmp_path / "processed" / "queries_mini.1-of-2.jsonl")) == 2
    R.main(["retrieve", *tail])
    passages = load_passages("mini")
    assert list(passages) == [q["id"] for q in questions]
    assert all(set(p) == {"pid", "source", "title", "text", "score"} for row in passages.values() for p in row)
    assert json.loads((tmp_path / "results" / "retrieval_stats.json").read_text())["mini"]["questions"] == 5

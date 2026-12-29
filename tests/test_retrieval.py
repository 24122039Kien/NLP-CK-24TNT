import numpy as np

from claims.retrieval import (Corpus, build_corpus, build_query, clean_generation, dense_search, format_options,
                              keep_top, leak_ratio, make_queries, or_query, parse_pubmed_xml, retrieve, rrf,
                              source_pmid)

Q = {"id": "q1", "question": "Which nerve exits the stylomastoid foramen?",
     "options": {"A": "Facial nerve", "B": "Vagus nerve"}}


def test_options_from_dict_or_list():
    assert format_options({"A": "x", "B": "y"}) == "A. x\nB. y"
    assert format_options(["x", "y"]) == "A. x\nB. y"


def test_query_is_rewrite_options_and_hyde():
    assert build_query(Q) == "Which nerve exits the stylomastoid foramen?\nA. Facial nerve\nB. Vagus nerve"
    assert build_query(Q, "stylomastoid foramen nerve", "A. The facial nerve.").splitlines() == [
        "stylomastoid foramen nerve", "A. Facial nerve", "B. Vagus nerve", "A. The facial nerve."]


def test_generation_cleanup():
    assert clean_generation("<think>\n...\n</think>\n\n  facial nerve foramen\nmore", one_line=True) == "facial nerve foramen"
    assert clean_generation("<think></think>A. Facial nerve, because ...") == "A. Facial nerve, because ..."


def test_make_queries_pairs_rewrite_and_hyde():
    def fake(prompts):
        assert len(prompts) == 2 and "Search query:" in prompts[0] and prompts[1].endswith("Answer:")
        return ['"stylomastoid foramen nerve"', "A. Facial nerve. It exits there."]
    assert make_queries([Q], fake) == [{"id": "q1", "rewrite": "stylomastoid foramen nerve",
                                        "hyde": "A. Facial nerve. It exits there."}]


def test_leak_ratio():
    long_q = "A 45 year old man presents with crushing chest pain radiating to the left arm"
    assert leak_ratio(long_q, "Case: " + long_q + ". Answer: MI") == 1.0
    assert leak_ratio(long_q, "Chest pain radiating to the left arm suggests ischemia") == 0.0
    assert leak_ratio("Short question here?", "Short question here?") == 0.0     # under 8 words


def test_source_pmid():
    assert source_pmid("21645374") == "21645374"
    assert source_pmid("pubmedqa-21645374") == "21645374"


def test_rrf_rewards_agreement():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert [d for d, _ in fused][:2] == [1, 3]
    assert abs(dict(fused)[1] - (1 / 61 + 1 / 62)) < 1e-12


def test_dense_search_matches_numpy():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(300, 16)).astype(np.float32)
    q = rng.normal(size=(4, 16)).astype(np.float32)
    got = dense_search(m, q, k=5, block=64)
    scores = q @ m.T
    want = -np.sort(-scores, axis=1)[:, :5]
    picked = np.take_along_axis(scores, np.array(got), axis=1)
    assert np.allclose(picked, want, atol=0.05)                      # fp16 on the GPU may swap near-ties


def test_or_query():
    assert or_query("Which drug is most effective for acute gout in a patient?") == \
        "drug OR effective OR acute OR gout"


PUBMED_XML = """<PubmedArticleSet><PubmedArticle><MedlineCitation><PMID>123</PMID><Article>
<ArticleTitle>Colchicine for <i>gout</i></ArticleTitle><Abstract>
<AbstractText Label="BACKGROUND">Gout is common.</AbstractText>
<AbstractText Label="RESULTS">Colchicine helped.</AbstractText></Abstract></Article></MedlineCitation>
</PubmedArticle><PubmedArticle><MedlineCitation><PMID>456</PMID><Article><ArticleTitle>No abstract</ArticleTitle>
</Article></MedlineCitation></PubmedArticle></PubmedArticleSet>"""


def test_parse_pubmed_xml_joins_sections_and_skips_empty():
    assert parse_pubmed_xml(PUBMED_XML) == {
        "123": {"title": "Colchicine for gout", "text": "BACKGROUND: Gout is common. RESULTS: Colchicine helped."}}


def test_keep_top_drops_leaks_and_banned_articles():
    q = "A 45 year old man presents with crushing chest pain radiating to the left arm"
    docs = [({"pid": "pubmed:1", "source": "pubmed", "text": "irrelevant source"}, 0.9),
            ({"pid": "x:2", "source": "x", "text": q + " Answer: B"}, 0.8),
            ({"pid": "x:3", "source": "x", "text": "ok"}, 0.7)]
    stats = {"leaked_removed": 0, "source_article_removed": 0}
    kept = keep_top(q, docs, 3, stats, banned={"pubmed:1"})
    assert [d["pid"] for d in kept] == ["x:3"]
    assert stats["leaked_removed"] == 1 and stats["source_article_removed"] == 1


class FakePubMed:
    def __init__(self):
        self.saved = False

    def search(self, term):
        return ["111", "222"]

    def fetch(self, pmids):
        return {"111": {"title": "Source", "text": "the article the question came from"},
                "222": {"title": "Other", "text": "facial nerve palsy"}}

    def save(self):
        self.saved = True


def test_retrieve_end_to_end_with_bm25(tmp_path):
    docs = [{"pid": f"textbooks:{i}", "source": "textbooks", "title": "Anatomy", "text": t}
            for i, t in enumerate(["The facial nerve leaves the skull through the stylomastoid foramen.",
                                   "The vagus nerve passes through the jugular foramen.",
                                   "Insulin lowers blood glucose.", "Aspirin inhibits cyclooxygenase."])]
    meta = build_corpus("textbooks", docs, tmp_path)
    assert meta["passages"] == 4
    corpus = Corpus("textbooks", tmp_path)
    pm = FakePubMed()
    pq = dict(Q, id="111")
    rows, stats = retrieve([pq], {}, [corpus], None, pm, pubmedqa=True)
    passages = rows[0]["passages"]
    assert [p["pid"] for p in passages if p["source"] == "textbooks"] == ["textbooks:0", "textbooks:1"]  # score 0 dropped
    assert [p["pid"] for p in passages if p["source"] == "pubmed"] == ["pubmed:222"]   # 111 is the source
    assert stats["pubmed"]["source_article_removed"] == 1 and pm.saved

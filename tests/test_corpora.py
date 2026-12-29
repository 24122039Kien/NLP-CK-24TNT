import json

from claims.corpora import chunk_words, clean, load_statpearls, load_textbooks, statpearls_snippets


def test_clean_drops_control_characters_and_extra_spaces():
    assert clean(" a\x00b \n\t c  ") == "a b c"


def test_short_article_is_one_chunk():
    assert chunk_words("Aspirin is a drug. It inhibits COX.", size=50, overlap=10) == [
        "Aspirin is a drug. It inhibits COX."]


def test_long_article_is_split_at_sentences_with_overlap():
    text = " ".join(f"Sentence {i} has five words." for i in range(40))   # 200 words
    chunks = chunk_words(text, size=50, overlap=10)
    assert len(chunks) > 3
    assert all(len(c.split()) <= 50 for c in chunks)
    assert all(c.startswith("Sentence") and c.endswith(".") for c in chunks)
    assert chunks[1].startswith(" ".join(chunks[0].split()[-10:]))      # the last 10 words repeated
    assert chunks[-1].endswith("Sentence 39 has five words.")


def test_sentence_longer_than_a_chunk_is_cut_by_words():
    chunks = chunk_words(" ".join(["word"] * 120), size=50, overlap=10)
    assert [len(c.split()) for c in chunks] == [50, 50, 20]


def test_textbooks_get_stable_ids(tmp_path):
    (tmp_path / "Anatomy_Gray.jsonl").write_text(
        json.dumps({"id": "Anatomy_Gray_0", "title": "Anatomy_Gray", "content": "What is  anatomy?"}) + "\n",
        encoding="utf-8")
    assert list(load_textbooks(tmp_path)) == [
        {"pid": "textbooks:Anatomy_Gray_0", "source": "textbooks", "title": "Anatomy Gray", "text": "What is anatomy?"}]


STATPEARLS = """<book-part><book-part-meta><title-group><title>Asthma</title></title-group></book-part-meta>
<body>
<sec><title>Introduction</title>
  <p>Asthma is a chronic inflammatory disease of the airways that causes wheezing, cough and
  shortness of breath, with symptoms that vary over time and in intensity across patients.</p>
  <p>It is common.</p>
</sec>
<sec><title>Treatment</title>
  <p><bold>Acute</bold></p>
  <p>Short-acting beta agonists relieve bronchospasm within minutes and are the first step.</p>
  <list><list-item><p>Albuterol</p></list-item><list-item><p>Ipratropium</p></list-item></list>
</sec>
</body></book-part>"""


def test_statpearls_follows_medrag_chunking(tmp_path):
    path = tmp_path / "NBK1.nxml"
    path.write_text(STATPEARLS, encoding="utf-8")
    snippets = statpearls_snippets(path)
    assert [s["id"] for s in snippets] == ["NBK1_0", "NBK1_1"]
    intro, treat = snippets
    assert intro["title"] == "Asthma -- Introduction"
    assert intro["content"].endswith("It is common.")              # short paragraph merged
    assert treat["title"] == "Asthma -- Treatment -- Acute"          # bold paragraph is a subtitle
    assert treat["content"].endswith("Albuterol Ipratropium")        # short list merged


def test_statpearls_drops_links_and_fragments_and_splits_long_text(tmp_path):
    long = " ".join(["Statutes are long and dry."] * 200)                # 1,000 words
    body = (f"<sec><title>Law</title><p>{long}</p></sec><sec><title>Anatomy</title><p>Sacrum</p></sec>"
            "<sec><title>Review Questions</title><p>Access free multiple choice questions on this topic.</p></sec>")
    (tmp_path / "NBK2.nxml").write_text(f"<book><title>Opioids</title><body>{body}</body></book>", encoding="utf-8")
    docs = list(load_statpearls(tmp_path))
    assert [d["pid"] for d in docs] == ["statpearls:NBK2_0.0", "statpearls:NBK2_0.1"]
    assert sum(len(d["text"].split()) for d in docs) == 1000 and max(len(d["text"].split()) for d in docs) <= 750

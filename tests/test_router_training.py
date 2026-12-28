import pytest

from vicamec.config import load_config
from vicamec.data import MCQItem, read_jsonl, write_jsonl
from vicamec.router import label
from vicamec.router.train import validated, verify_routes


def test_boundaries():
    assert label.parse("1111B")["level"] == "MEDIUM"
    assert label.parse("2222D")["level"] == "HIGH"
    assert label.parse("2000A")["level"] == "LOW"
    for invalid in ("4444A", "0123", "0123H", 1234, "1234A "):
        with pytest.raises(ValueError):
            label.parse(invalid)


def test_resume_and_reject_tampering(monkeypatch, tmp_path):
    calls = []

    def fake(batch, model, seed):
        calls.append(seed)
        return [label.parse("1210C") for _ in batch]

    monkeypatch.setattr(label, "ask", fake)
    path = tmp_path / "labels.jsonl"
    rows = [dict(id=str(i), lang="vi", text=f"question {i}") for i in range(5)]
    label.label_questions(rows, path, "teacher", 42)
    label.label_questions(rows, path, "teacher", 42)
    assert calls == [42, 43, 44, 45, 46]
    assert len(validated(path, rows, "teacher", 42)) == 5
    data = list(read_jsonl(path))
    data[0]["level"] = "HIGH"
    write_jsonl(path, data)
    with pytest.raises(ValueError):
        validated(path, rows, "teacher", 42)
    with pytest.raises(ValueError):
        label.label_questions(rows[::-1], path, "teacher", 42)


def test_real_policy_and_id_alignment(tmp_path):
    cfg = load_config("configs/full.yaml")
    cfg["data"]["processed_dir"] = str(tmp_path)
    items = [MCQItem(str(i), "vi", "Q", {"A": "a", "B": "b"}, "A") for i in range(3)]
    rows = [dict(id=str(i), level=s) for i, s in enumerate(("LOW", "MEDIUM", "HIGH"))]
    path = tmp_path / "router_vm14k_eval.jsonl"
    write_jsonl(path, rows)
    assert verify_routes(items, cfg, "vm14k_eval") == 2
    for bad in (rows[:-1], rows[::-1], rows + rows[:1], [*rows[:2], dict(id="2", level="easy")]):
        write_jsonl(path, bad)
        with pytest.raises(ValueError):
            verify_routes(items, cfg, "vm14k_eval")


def test_training_split_excludes_prompt_pilot():
    from vicamec.router.train import split_indices
    rows = [dict(text="q" * (i+1), lang=("vi", "zh")[i % 2]) for i in range(1000)]
    labels = [i % 3 for i in range(1000)]
    train, dev = split_indices(rows, labels, 0.1)
    assert len(dev) == 100 and len(train) == 900
    assert not set(train) & set(dev)
    assert min(dev) >= 367 and max(dev) < 975
    assert set(train + dev) == set(range(1000))


def test_teacher_contract(monkeypatch):
    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": '{"scores":[2,1,3,3],"reason":"F"}'}}

    def post(url, json, timeout):
        assert url.startswith("http://127.0.0.1:")
        assert json["messages"][-1]["content"] == "question and options"
        assert "secret" not in str(json)
        return Response()

    monkeypatch.setattr(label.requests, "post", post)
    got, = label.ask([dict(text="question and options", answer="secret")], "model", 42)
    assert got["mcs"] == 2.2 and got["level"] == "HIGH"


def test_b1_alignment(tmp_path):
    from vicamec.router.routes import compare_b1
    items = [MCQItem("q", "vi", "Q", {"A": "a", "B": "b"}, "A")]
    path = tmp_path / "predictions.jsonl"
    write_jsonl(path, [dict(id="q", gold="A", correct=True)])
    assert compare_b1(path, items, {"q": "HIGH"})["HIGH"]["accuracy"] == 1
    write_jsonl(path, [dict(id="q", gold="B", correct=True)])
    with pytest.raises(ValueError):
        compare_b1(path, items, {"q": "HIGH"})


def test_route_roundtrip_and_tamper(tmp_path, monkeypatch):
    import sys
    from vicamec.router import routes
    from vicamec.data import prepare_training

    config = load_config("configs/full.yaml")
    config["data"]["processed_dir"] = str(tmp_path)
    monkeypatch.setattr(routes, "ROOT", tmp_path / "csv")
    monkeypatch.setattr(routes, "load_config", lambda _: config)
    monkeypatch.setattr(prepare_training, "canonical", lambda _: None)
    for split in routes.SPLITS:
        item = MCQItem(split, "vi", "sample", {"A": "X", "B": "Y"}, "B")
        write_jsonl(tmp_path / f"{split}.jsonl", [item.to_dict()])
        write_jsonl(tmp_path / f"router_{split}.jsonl", [dict(id=split, level="HIGH")])
    monkeypatch.setattr(sys, "argv", ["routes", "--export"])
    routes.main()
    output = tmp_path / "router_vm14k_eval.jsonl"
    output.write_text("")
    monkeypatch.setattr(sys, "argv", ["routes"])
    routes.main()
    assert list(read_jsonl(output)) == [dict(id="vm14k_eval", level="HIGH")]
    (routes.ROOT / "cmexam_eval.csv").write_text("id,level\ncmexam_eval,LOW\n")
    with pytest.raises(ValueError, match="CSV"):
        routes.main()


def test_inference_does_not_use_answer(tmp_path):
    from vicamec.router.infer import inputs
    path = tmp_path / "q.jsonl"
    row = dict(id="q", lang="vi", question="Q", options={"A": "a", "B": "b"})
    write_jsonl(path, [row])
    assert inputs(path) == [("q", "Q\nA. a\nB. b")]
    write_jsonl(path, [dict(row, answer="B", difficulty="Hard")])
    assert inputs(path) == [("q", "Q\nA. a\nB. b")]

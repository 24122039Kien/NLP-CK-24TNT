import pytest

from vicamec.data import MCQItem, read_jsonl, write_jsonl
from vicamec.data.leakage import find_leaks, normalize


def _item(**kw):
    base = dict(id="q1", lang="vi", question="Câu hỏi?", options={"A": "x", "B": "y"}, answer="A")
    base.update(kw)
    return MCQItem(**base)


def test_mcqitem_roundtrip(tmp_path):
    it = _item()
    p = tmp_path / "a.jsonl"
    assert write_jsonl(p, [it.to_dict()]) == 1
    back = MCQItem.from_dict(next(read_jsonl(p)))
    assert back == it
    assert back.format_prompt() == "Câu hỏi?\nA. x\nB. y"


def test_mcqitem_rejects_bad_answer():
    with pytest.raises(ValueError):
        _item(answer="C")


def test_normalize():
    assert normalize("  Đau  NGỰC, khó thở! ") == "đau ngực khó thở"


def test_find_leaks():
    corpus = ["bệnh nhân nam 65 tuổi đau thắt ngực khi gắng sức đỡ khi nghỉ ngơi tiền sử tăng huyết áp"]
    eval_items = {
        "dup": "Bệnh nhân nam 65 tuổi, đau thắt ngực khi gắng sức, đỡ khi nghỉ ngơi, tiền sử tăng huyết áp.",
        "clean": "Trẻ 3 tuổi sốt cao co giật lần đầu sau tiêm vắc xin cần xử trí như thế nào là đúng nhất",
    }
    leaks = find_leaks(eval_items, corpus)
    assert "dup" in leaks and leaks["dup"]["exact"]
    assert "clean" not in leaks

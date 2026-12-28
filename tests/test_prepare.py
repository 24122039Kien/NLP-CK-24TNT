from vicamec.data import MCQItem
from vicamec.data.prepare import clean_cmexam, clean_vm14k, holdout_pool, stratified_sample


def row(i, q, opts, gold=0, diff="Easy"):
    return {"id": i, "question": q, "options": opts, "answer_index": gold, "answer": "ABCDEFG"[gold],
            "difficulty_level": diff, "medical_topic": ["X"]}


def test_clean_vm14k_rules():
    items, log = clean_vm14k([
        row("ok", "Giá trị nào?", ["< 5", "> 5"], 1),                       # symbols are not duplicates
        row("dup", "Giá trị  nào ?", ["> 5", "< 5."], 0),                   # same item, reordered
        row("c1", "Mâu thuẫn?", ["a", "b"], 0), row("c2", "Mâu thuẫn?", ["a", "b"], 1),
        row("one", "Một lựa chọn?", ["a"]),
        row("rep", "Lặp?", ["Đúng", "đúng", "sai"]),
        row("ph", "Có chỗ trống?", ["a", "b", "c", "d", "optionE", "optionF"], 2),
        row("img", "Quan sát hình dưới đây?", ["a", "b"]),
    ])
    assert [i.id for i in items] == ["ok", "ph"]
    assert items[0].answer == "B" and list(items[1].options) == list("ABCD") and items[1].answer == "C"
    assert log == {"raw": 8, "drop_duplicate": 1, "drop_conflicting_gold": 2, "drop_fewer_than_2_options": 1,
                   "drop_repeated_option": 1, "placeholder_options_stripped": 1, "drop_needs_image": 1, "clean": 2}


def test_clean_cmexam_keeps_single_answer():
    o = [{"key": k, "value": k * 2} for k in "ABCDE"]
    items, log = clean_cmexam([{"Question": "q", "Options": o, "Answer": "C"},
                               {"Question": "r", "Options": o, "Answer": "ABC"}])
    assert len(items) == 1 and items[0].answer == "C" and log["drop_multi_answer"] == 1


def test_stratified_sample():
    items = [MCQItem(f"{d}{i:03}", "vi", f"{d} {i}", {"A": "1", "B": "2"}, "A", specialty=str(i % 4), difficulty=d)
             for d, n in (("Easy", 300), ("Hard", 93), ("Medium", 607)) for i in range(n)]
    s = stratified_sample(items, 100)
    assert len({i.id for i in s}) == 100
    assert {d: sum(i.difficulty == d for i in s) for d in ("Easy", "Hard", "Medium")} == {"Easy": 30, "Hard": 9, "Medium": 61}
    assert [i.id for i in s] == [i.id for i in stratified_sample(items[::-1], 100)]   # input order does not matter
    assert not {i.id for i in holdout_pool(items, s)} & {i.id for i in s}

import re

from claims.answer import answer_all, build_prompt, option_order, parse_answer

Q = {"id": "q1", "question": "Which?", "options": {"A": "one", "B": "two", "C": "three", "D": "four"}, "answer": "C"}
SAME = {c: c for c in "ABCD"}


def test_parse():
    for text, want in [("Answer: B", "B"), ("answer: (c)", "C"), ("**Answer:** D", "D"), ("Answer: <A>", "A"),
                       ("The answer is B.", "B"), ("B", "B"), ("(C) three", "C"), ("Answer: Both", None),
                       ("A patient with fever", None), ("Đáp án: B", "B"), ("", None), ("Answer: H", None), ("I do not know", None)]:
        got = parse_answer(text, SAME)
        assert got == want, (text, got)


def test_shuffle_is_fixed_and_shared():
    letters = list("ABCD")
    assert option_order("q1", letters, 0, 42) == letters
    assert option_order("q1", letters, 1, 42) == option_order("q1", letters, 1, 42)
    assert all(sorted(option_order("q1", letters, r, 42)) == letters for r in range(5))
    assert len({tuple(option_order(f"q{i}", letters, 1, 42)) for i in range(50)}) > 10


def test_prediction_is_mapped_back_to_the_original_letter():
    class Oracle:       # always picks the option whose text is "three", wherever it is shown
        def generate(self, prompts, max_tokens):
            return [f"Answer: {re.search(r'[(]([A-J])[)] three', p).group(1)}" for p in prompts]

    rows = answer_all([Q], {"q1": ""}, Oracle(), runs=5, max_tokens=8, seed=42)
    assert [r["pred"] for r in rows] == ["C"] * 5 and [r["run"] for r in rows] == list(range(5))


def test_prompt():
    plain, _ = build_prompt(Q, "", 0, 42)
    with_context, _ = build_prompt(Q, "[1] fact", 0, 42)
    assert "Contexts" not in plain and "(C) three" in plain and "A/B/C/D" in plain
    assert with_context.startswith("Contexts:\n[1] fact")

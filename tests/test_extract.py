from vicamec.eval.extract import extract_answer


def test_vietnamese_marker():
    r = extract_answer("Phân tích ... Vậy chọn đáp án phù hợp.\nĐáp án: B")
    assert (r.letter, r.method) == ("B", "marker")


def test_marker_variants():
    assert extract_answer("Đáp án là (C).").letter == "C"
    assert extract_answer("đáp án đúng: **d**").letter == "D"
    assert extract_answer("答案：A").letter == "A"
    assert extract_answer("Final answer: E").letter == "E"


def test_last_marker_wins():
    r = extract_answer("Ban đầu nghĩ Đáp án: A nhưng sau khi xem lại, Đáp án: C")
    assert r.letter == "C"


def test_marker_not_followed_by_word():
    # "Đáp án Bệnh ..." must not be read as B
    r = extract_answer("Đáp án Bệnh lý tim mạch. Chọn C")
    assert (r.letter, r.method) == ("C", "fallback")


def test_fallback_and_none():
    assert extract_answer("Tôi chọn B.").method == "fallback"
    assert extract_answer("Không xác định được").letter is None
    assert extract_answer("").method == "none"


def test_respects_option_set():
    assert extract_answer("Đáp án: E", options="ABCD").letter is None


def test_formats_seen_in_model_output():
    for text, want in (("**Đáp án: B**", "B"), ("**Đáp án:** C", "C"), ("Đáp án: <D>", "D"), ("Đáp án là: A", "A"),
                       ("正确答案为C", "C"), ("答案：<E>", "E"), ("答案是B。", "B"), ("Đáp án: A. Nam giới", "A")):
        assert extract_answer(text).letter == want, text

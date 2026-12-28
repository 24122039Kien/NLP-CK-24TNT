import json

import pytest

from vicamec.data import write_jsonl
from vicamec.eval.analyze import error_sheets, label_summary, load_runs, read_csv, summary_rows, tex_table, write_csv
from vicamec.eval.run import save_run, summarize


def make_run(folder, name, right, n=12):
    rows = [{"id": f"q{i}", "gold": "A", "pred": "A" if i in right else "B", "correct": i in right, "method": "marker",
             "difficulty": "Hard" if i == 0 else "Easy", "specialty": "X", "n_options": 4, "calls": 1,
             "prompt_tokens": 10, "output_tokens": 5, "seconds": 0.1, "output": "Đáp án: B"} for i in range(n)]
    save_run(folder / name, rows, summarize(rows, {"run_id": name}))


def test_tables_and_errors(tmp_path):
    make_run(tmp_path, "base", {1, 2, 3})
    make_run(tmp_path, "better", set(range(1, 11)))
    rows = summary_rows(load_runs(tmp_path), "base")
    b = next(r for r in rows if r["run"] == "better")
    assert (b["accuracy"], b["only_this_right"], b["only_ref_right"], b["challenging_hard"]) == (0.8333, 7, 0, 0.0)
    assert b["mcnemar_p"] == pytest.approx(2 / 2 ** 7, abs=1e-5)
    assert "Better & 83.3" in tex_table([b], {"better": "Better"})
    make_run(tmp_path, "short", {1}, n=5)
    with pytest.raises(ValueError):
        summary_rows(load_runs(tmp_path), "base")

    qs = {f"q{i}": {"question": "Hỏi?", "options": {"A": "x", "B": "y"}} for i in range(12)}
    paths = error_sheets(tmp_path / "base", qs, 8, ("P1", "P2"))
    sheets = [read_csv(p) for p in paths]
    assert [len(s) for s in sheets] == [4, 4]
    assert not {r["id"] for r in sheets[0]} & {r["id"] for r in sheets[1]}
    sheets[0][0]["loai_loi"] = "judge"
    write_csv(paths[0], sheets[0], bom=True)
    assert label_summary(tmp_path / "base")[0]["count"] == 1
    with pytest.raises(FileExistsError):      # never overwrite somebody's labels
        error_sheets(tmp_path / "base", qs, 8, ("P1", "P2"))

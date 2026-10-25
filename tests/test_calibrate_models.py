import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("cal", Path(__file__).resolve().parents[1] / "scripts" / "calibrate_models.py")
cal = importlib.util.module_from_spec(spec); spec.loader.exec_module(cal)


def test_confusion_counts_are_exact():
    s = [(.9, True), (.7, True), (.3, True), (.1, False), (.6, False), (.2, False)]
    c = cal.confusion(s, .5)
    assert (c["tp"], c["fn"], c["fp"], c["tn"]) == (2, 1, 1, 2)
    assert c["recall"] == round(2 / 3, 3) and c["false_positive_rate"] == round(1 / 3, 3)


def test_best_threshold_prefers_fewer_false_positives_and_refuses_one_class():
    s = [(.9, True), (.8, True), (.4, False), (.3, False)]
    assert cal.best_threshold(s)["fp"] == 0 and cal.best_threshold(s)["fn"] == 0
    assert cal.best_threshold([(.9, True), (.8, True)]) is None


def test_failures_are_reported_not_hidden(tmp_path):
    rows = [{"path": "a.wav", "label": "fake", "kind": "audio"}, {"path": "b.wav", "label": "real", "kind": "audio"}]
    def scorer(p):
        if p.name == "a.wav":
            raise RuntimeError("bad")
        return .1
    r = cal.run(rows, {"audio": {"m": scorer}})["audio"]["m"]
    assert r["n_scored"] == 1 and r["n_failed"] == 1 and "bad" in r["failed"][0]["error"]
    assert "THIS sample only" in cal.render({"audio": {"m": r}}, rows)


def test_csv_reader_rejects_bad_labels(tmp_path):
    f = tmp_path / "l.csv"; f.write_text("path,label\nx.wav,maybe\n")
    import pytest
    with pytest.raises(SystemExit):
        cal.read_rows(f)
    f.write_text("path,label\nx.wav,fake\ny.jpg,real\n")
    assert [r["kind"] for r in cal.read_rows(f)] == ["audio", "image"]

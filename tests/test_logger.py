from pathlib import Path

from aavail.logger import read_logs, write_log


def test_logger_isolates_test_and_production_logs(tmp_path: Path):
    write_log(
        "predict",
        {
            "country": "all",
            "date": "2019-07-01",
            "prediction": 10.0,
            "runtime": 0.1,
            "model_version": "test",
        },
        mode="test",
        base_dir=tmp_path,
    )
    assert len(read_logs("predict", mode="test", base_dir=tmp_path)) == 1
    assert read_logs("predict", mode="production", base_dir=tmp_path) == []
    assert (tmp_path / "test" / "predict.jsonl").exists()
    assert not (tmp_path / "production" / "predict.jsonl").exists()

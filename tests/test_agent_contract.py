import json
import time

import agent
from config import Config


def hanging_worker(task, result_queue):
    time.sleep(30)


def test_process_single_task_returns_placeholder_for_bad_video_url():
    result = agent.process_single_task(
        {
            "task_id": "bad-1",
            "video_url": "http://127.0.0.1:9/missing.mp4",
            "styles": ["formal", "humorous_non_tech"],
        }
    )

    assert result["task_id"] == "bad-1"
    assert set(result["captions"]) == {"formal", "humorous_non_tech"}
    assert all(value.startswith("Unable to process this video clip") for value in result["captions"].values())


def test_load_tasks_accepts_utf8_bom(tmp_path):
    input_path = tmp_path / "tasks.json"
    input_path.write_text('[{"task_id":"bom","video_url":"https://example.com/v.mp4"}]', encoding="utf-8-sig")

    assert agent.load_tasks(str(input_path))[0]["task_id"] == "bom"


def test_process_task_with_timeout_terminates_slow_worker(monkeypatch):
    monkeypatch.setattr(agent, "_task_process_entry", hanging_worker)

    started = time.monotonic()
    result = agent.process_task_with_timeout(
        {"task_id": "timeout-1", "video_url": "https://example.com/x.mp4", "styles": ["sarcastic"]},
        timeout_seconds=1,
    )
    elapsed = time.monotonic() - started

    assert result["task_id"] == "timeout-1"
    assert set(result["captions"]) == {"sarcastic"}
    assert result["captions"]["sarcastic"].startswith("Unable to process this video clip")
    assert elapsed < 8


def test_main_writes_valid_ordered_results(tmp_path, monkeypatch):
    input_path = tmp_path / "tasks.json"
    output_path = tmp_path / "results.json"
    tasks = [
        {"task_id": "first", "video_url": "https://example.com/1.mp4", "styles": ["formal"]},
        {"task_id": "second", "video_url": "https://example.com/2.mp4", "styles": ["sarcastic"]},
    ]
    input_path.write_text(json.dumps(tasks), encoding="utf-8")

    monkeypatch.setattr(Config, "INPUT_PATH", str(input_path))
    monkeypatch.setattr(Config, "OUTPUT_PATH", str(output_path))
    monkeypatch.setattr(Config, "MAX_CONCURRENT_CLIPS", 2)
    monkeypatch.setattr(Config, "PER_CLIP_TIMEOUT_SECONDS", 5)
    monkeypatch.setattr(Config, "validate", classmethod(lambda cls: None))

    def fake_process(task, timeout_seconds):
        style = task["styles"][0]
        return {"task_id": task["task_id"], "captions": {style: f"{task['task_id']} caption"}}

    monkeypatch.setattr(agent, "process_task_with_timeout", fake_process)

    agent.main()

    results = json.loads(output_path.read_text(encoding="utf-8"))
    assert [result["task_id"] for result in results] == ["first", "second"]
    assert results[0]["captions"] == {"formal": "first caption"}
    assert results[1]["captions"] == {"sarcastic": "second caption"}

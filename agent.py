import json
import multiprocessing as mp
import shutil
import sys
import traceback
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from pathlib import Path
from queue import Empty
from typing import Any

from config import Config
from pipeline.caption import generate_captions
from pipeline.extract import process_video
from pipeline.transcribe import transcribe_audio


PROCESS_EXIT_GRACE_SECONDS = 2


def load_tasks(input_path: str) -> list[dict[str, Any]]:
    with open(input_path, "r", encoding="utf-8-sig") as handle:
        tasks = json.load(handle)
    if not isinstance(tasks, list):
        raise RuntimeError("tasks.json must contain a top-level JSON array")
    return tasks


def _requested_styles(task: dict[str, Any]) -> list[str]:
    styles = task.get("styles") or Config.REQUIRED_STYLES
    if not isinstance(styles, list):
        return list(Config.REQUIRED_STYLES)
    filtered = [style for style in styles if style in Config.REQUIRED_STYLES]
    return filtered or list(Config.REQUIRED_STYLES)


def _empty_captions(reason: str) -> dict[str, str]:
    safe_reason = " ".join(str(reason).split())[:140] or "unknown error"
    return {style: f"Unable to process this video clip ({safe_reason})." for style in Config.REQUIRED_STYLES}


def _result_for_task(task: dict[str, Any], captions: dict[str, str]) -> dict[str, Any]:
    task_id = str(task.get("task_id", "unknown"))
    styles = _requested_styles(task)
    return {"task_id": task_id, "captions": {style: captions.get(style, _empty_captions("missing caption")[style]) for style in styles}}


def process_single_task(task: dict[str, Any]) -> dict[str, Any]:
    task_id = str(task.get("task_id", "unknown"))
    temp_dir: str | None = None
    try:
        video_url = task.get("video_url")
        if not isinstance(video_url, str) or not video_url:
            raise RuntimeError("missing video_url")

        media = process_video(video_url, Config.NUM_KEYFRAMES)
        temp_dir = media.get("temp_dir")
        transcript = transcribe_audio(media.get("audio_path"))
        captions = generate_captions(media["frames"], transcript).model_dump()
        return _result_for_task(task, captions)
    except Exception as exc:
        print(f"task {task_id} failed: {exc}")
        return _result_for_task(task, _empty_captions(type(exc).__name__))
    finally:
        if temp_dir:
            shutil.rmtree(temp_dir, ignore_errors=True)


def _task_process_entry(task: dict[str, Any], result_queue: mp.Queue) -> None:
    try:
        result_queue.put({"ok": True, "result": process_single_task(task)})
    except BaseException as exc:
        result_queue.put({"ok": False, "error_type": type(exc).__name__})


def _stop_process(process: mp.Process) -> None:
    if not process.is_alive():
        return
    process.terminate()
    process.join(PROCESS_EXIT_GRACE_SECONDS)
    if process.is_alive() and hasattr(process, "kill"):
        process.kill()
        process.join(PROCESS_EXIT_GRACE_SECONDS)


def process_task_with_timeout(task: dict[str, Any], timeout_seconds: int) -> dict[str, Any]:
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue(maxsize=1)
    process = ctx.Process(target=_task_process_entry, args=(task, result_queue), name=f"caption-task-{task.get('task_id', 'unknown')}")
    process.start()
    try:
        process.join(timeout_seconds)
        if process.is_alive():
            _stop_process(process)
            print(f"task {task.get('task_id', 'unknown')} timed out after {timeout_seconds}s")
            return _result_for_task(task, _empty_captions("timeout"))

        try:
            payload = result_queue.get_nowait()
        except Empty:
            print(f"task {task.get('task_id', 'unknown')} exited without a result")
            return _result_for_task(task, _empty_captions("missing result"))

        if payload.get("ok"):
            return payload["result"]
        return _result_for_task(task, _empty_captions(payload.get("error_type", "worker error")))
    except Exception as exc:
        print(f"task {task.get('task_id', 'unknown')} failed outside process guard: {exc}")
        _stop_process(process)
        return _result_for_task(task, _empty_captions(type(exc).__name__))
    finally:
        if process.is_alive():
            _stop_process(process)
        process.join()
        result_queue.close()
        result_queue.join_thread()


def main() -> None:
    Config.validate()
    tasks = load_tasks(Config.INPUT_PATH)
    print(f"loaded {len(tasks)} task(s)")

    results: list[dict[str, Any] | None] = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=Config.MAX_CONCURRENT_CLIPS) as executor:
        future_to_index: dict[Future, int] = {
            executor.submit(process_task_with_timeout, task, Config.PER_CLIP_TIMEOUT_SECONDS): index
            for index, task in enumerate(tasks)
        }
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                results[index] = future.result()
            except Exception as exc:
                print(f"unexpected worker failure for task index {index}: {exc}")
                results[index] = _result_for_task(tasks[index], _empty_captions(type(exc).__name__))

    final_results = [result if result is not None else _result_for_task(tasks[index], _empty_captions("missing result")) for index, result in enumerate(results)]

    output_path = Path(Config.OUTPUT_PATH)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(final_results, handle, indent=2, ensure_ascii=False)
    print(f"wrote {len(final_results)} result(s) to {output_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
    sys.exit(0)

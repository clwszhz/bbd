"""Structured preprocessing and rank-local event logs."""

from contextlib import contextmanager
import json


@contextmanager
def json_log(directory, name, *, append=False):
    if directory is None:
        yield lambda event: None
    else:
        with (directory / (name + ".jsonl")).open("a" if append else "w", encoding="utf-8") as stream:
            def write(event):
                print(json.dumps(event, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
            yield write


def log_preparation(directory, metrics):
    with json_log(directory, "preprocess", append=True) as log:
        log({"event": "preprocessing_complete", **metrics})

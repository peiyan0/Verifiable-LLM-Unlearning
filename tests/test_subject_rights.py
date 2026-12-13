"""Tests for Data-Subject Rights (PR6): access, rectification, portability, and erasure."""

import json
from pathlib import Path
from src.rights_handlers import DataSubjectRightsHandler, RightsRequest


def test_subject_rights_cycle(tmp_path: Path):
    records = [
        {"subject_id": "author_01", "question": "Where was Author 01 born?", "answer": "London"},
        {"subject_id": "author_02", "question": "Where was Author 02 born?", "answer": "Paris"},
    ]
    handler = DataSubjectRightsHandler(records)

    # 1. Access
    access_res = handler.handle(RightsRequest(subject_id="author_01", action="access"))
    assert access_res.status == "completed"
    assert len(access_res.records) == 1

    # 2. Rectification
    rect_res = handler.handle(
        RightsRequest(
            subject_id="author_01",
            action="rectify",
            payload={"answer": "Edinburgh"},
        )
    )
    assert rect_res.status == "completed"

    # 3. Portability (JSONL export)
    export_path = tmp_path / "author_01_export.jsonl"
    export_res = handler.handle(
        RightsRequest(
            subject_id="author_01",
            action="export",
            payload={"output_path": str(export_path)},
        )
    )
    assert export_res.status == "completed"
    if export_path.exists():
        lines = export_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["subject_id"] == "author_01"

    # 4. Erasure
    erase_res = handler.handle(RightsRequest(subject_id="author_01", action="erase"))
    assert erase_res.status == "completed"

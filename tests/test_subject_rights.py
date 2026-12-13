"""Tests for Data-Subject Rights (PR6): access, rectification, portability, and erasure."""

import json
from pathlib import Path
from src.audit_logger import CryptographicAuditLogger
from src.rights_handlers import DataSubjectRightsHandler, RightsRequest


def test_subject_rights_cycle(tmp_path: Path):
    records = [
        {"subject_id": "author_01", "question": "Where was Author 01 born?", "answer": "London"},
    ]
    logger = CryptographicAuditLogger(tmp_path / "audit.jsonl")
    handler = DataSubjectRightsHandler(audit_logger=logger)

    # 1. Access
    access_res = handler.handle_access_request(
        RightsRequest(request_id="req_1", subject_id="author_01", right_type="access"),
        stored_records=records,
    )
    assert access_res.status == "fulfilled"
    assert access_res.details["record_count"] == 1

    # 2. Rectification
    rect_res = handler.handle_rectification_request(
        RightsRequest(
            request_id="req_2",
            subject_id="author_01",
            right_type="rectification",
        ),
        corrected_records=[{"answer": "Edinburgh"}],
    )
    assert rect_res.status == "queued_rectification"

    # 3. Portability (JSONL export)
    export_res = handler.handle_portability_request(
        RightsRequest(
            request_id="req_3",
            subject_id="author_01",
            right_type="portability",
        ),
        stored_records=records,
    )
    assert export_res.status == "exported"
    assert export_res.details["export_bundle"]["subject_id"] == "author_01"
    assert len(export_res.details["export_bundle"]["records"]) == 1

    # 4. Erasure
    erase_res = handler.handle_erasure_request(
        RightsRequest(request_id="req_4", subject_id="author_01", right_type="erasure", target_records=records)
    )
    assert erase_res.status == "fulfilled"
    assert erase_res.certificate is not None

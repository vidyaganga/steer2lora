"""Tests for the quality gate."""

from __future__ import annotations

import pytest
from steer2lora.quality import QualityGateError, QualityReport, _build_suggestions


class TestQualityReport:
    def test_str_pass(self):
        report = QualityReport(
            base_score=5.0,
            steered_score=40.0,
            delta=35.0,
            passed=True,
            n_samples=10,
            suggestions=[],
        )
        s = str(report)
        assert "PASS" in s
        assert "35.0" in s

    def test_str_fail(self):
        report = QualityReport(
            base_score=30.0,
            steered_score=35.0,
            delta=5.0,
            passed=False,
            n_samples=5,
            suggestions=["Try stronger prompts"],
        )
        s = str(report)
        assert "FAIL" in s
        assert "Try stronger prompts" in s

    def test_quality_gate_error_message(self):
        report = QualityReport(
            base_score=30.0, steered_score=35.0, delta=5.0,
            passed=False, n_samples=5, suggestions=[]
        )
        err = QualityGateError(report)
        assert "FAIL" in str(err)
        assert err.report is report


class TestBuildSuggestions:
    def test_low_delta_suggestion(self):
        suggestions = _build_suggestions(5.0, 10.0, 15.0, 10.0)
        assert any("Delta" in s for s in suggestions)

    def test_low_steered_score(self):
        suggestions = _build_suggestions(5.0, 10.0, 15.0, 10.0)
        # steered_mean=15 < 20 triggers suggestion
        assert any("low" in s.lower() or "strong" in s.lower() for s in suggestions)

    def test_high_base_score_suggestion(self):
        suggestions = _build_suggestions(15.0, 70.0, 85.0, 10.0)
        assert any("already high" in s or "Base score" in s for s in suggestions)

    def test_negative_delta_suggestion(self):
        suggestions = _build_suggestions(-5.0, 40.0, 35.0, 10.0)
        assert any("lower than base" in s or "counterproductive" in s for s in suggestions)

    def test_no_suggestions_when_delta_ok(self):
        # base=5, steered=50, delta=45 > 10, no pathological cases
        suggestions = _build_suggestions(45.0, 5.0, 50.0, 10.0)
        # delta=45 passes threshold=10
        # steered_mean=50 >= 20
        # base_mean=5 <= 60
        assert all("Delta" not in s for s in suggestions)

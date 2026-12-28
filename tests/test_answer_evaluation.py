from __future__ import annotations

from pathlib import Path

import pytest

from docrag.answer_evaluation import (
    AnswerEvalSample,
    answer_metrics,
    evaluate_answers,
    extract_citation_indices,
    load_answer_eval_set,
)
from docrag.pipeline import RagPipeline
from docrag.types import Answer, Citation, Document


def _citation(
    index: int = 1,
    doc_id: str = "03_risk_metrics",
    section: str = "最大回撤",
    text: str = "最大回撤衡量样本区间内资产净值从历史高点到随后低点的最大跌幅。计算时先维护滚动最高净值，再计算每个时点净值相对滚动高点的回撤比例，取最小值。",
) -> Citation:
    return Citation(
        index=index,
        chunk_id=f"{doc_id}#000",
        doc_id=doc_id,
        title="风险指标",
        heading_path=section,
        score=1.0,
        text=text,
    )


def test_answer_eval_set_has_answerable_and_refusal_rows() -> None:
    samples = load_answer_eval_set(Path("data/answer_eval_set.jsonl"))
    assert len(samples) == 20
    assert sum(s.should_refuse for s in samples) == 4
    assert any(len(s.expected_points) > 1 for s in samples)
    assert all(s.evidence for s in samples if not s.should_refuse)
    assert all(not s.evidence for s in samples if s.should_refuse)


def test_answer_eval_set_rejects_answerable_row_without_points(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"query": "q", "expected_points": [], "should_refuse": false}\n', encoding="utf-8")
    with pytest.raises(ValueError):
        load_answer_eval_set(path)


def test_healthy_answer_scores_key_points_citations_refusal_and_faithfulness() -> None:
    sample = AnswerEvalSample(
        query="最大回撤如何计算？",
        expected_points=[["滚动最高净值"], ["回撤比例"]],
        evidence=[{"doc_id": "03_risk_metrics", "section": "最大回撤"}],
    )
    answer = Answer(
        query=sample.query,
        answer="根据资料：计算时先维护滚动最高净值，再计算每个时点净值相对滚动高点的回撤比例 [1]。",
        mode="extractive",
        citations=[_citation()],
    )
    metrics = answer_metrics([answer], [sample])
    assert metrics["key_point_recall"] == 1.0
    assert metrics["citation_accuracy"] == 1.0
    assert metrics["refusal_accuracy"] == 1.0
    assert metrics["faithfulness"] == 1.0
    assert metrics["refusal_confusion"] == {"tp": 0, "tn": 1, "fp": 0, "fn": 0}


def test_refusal_accuracy_and_citation_accuracy_penalize_wrong_behaviour() -> None:
    refusal_sample = AnswerEvalSample(
        query="不存在的主题", expected_points=[], should_refuse=True, evidence=[]
    )
    refusal = Answer(
        query=refusal_sample.query,
        answer="无法从当前资料确认。",
        mode="extractive",
        citations=[],
    )
    metrics = answer_metrics([refusal], [refusal_sample])
    assert metrics["refusal_accuracy"] == 1.0
    assert metrics["refusal_recall"] == 1.0
    assert metrics["citation_accuracy"] == 0.0

    answerable = AnswerEvalSample(
        query="最大回撤", expected_points=[["滚动最高净值"]], evidence=[{"doc_id": "03_risk_metrics", "section": "最大回撤"}]
    )
    wrong_citation = Answer(
        query=answerable.query,
        answer="计算时先维护滚动最高净值 [1]。",
        mode="extractive",
        citations=[
            _citation(
                doc_id="04_compliance",
                section="信息披露",
                text="管理人应当每半年开展一次投资者适当性自查并保存记录。",
            )
        ],
    )
    metrics = answer_metrics([wrong_citation], [answerable])
    assert metrics["citation_accuracy"] == 0.0
    assert metrics["faithfulness"] == 0.0
    assert metrics["refusal_accuracy"] == 1.0


def test_unsupported_claim_and_missing_citation_marker() -> None:
    sample = AnswerEvalSample(
        query="最大回撤", expected_points=[["回撤"]], evidence=[{"doc_id": "03_risk_metrics", "section": "最大回撤"}]
    )
    answer = Answer(
        query=sample.query,
        answer="该产品保证年化收益百分之三十。",
        mode="extractive",
        citations=[_citation()],
    )
    metrics = answer_metrics([answer], [sample])
    assert metrics["faithfulness"] == 0.0
    assert metrics["claims_total"] == 1
    assert extract_citation_indices("甲 [1]；乙 [2]；重复 [1]") == [1, 2]


class _FakeLLM:
    def generate(self, *, system: str, user: str) -> str:
        return "计算时先维护滚动最高净值 [1]。"


def test_evaluate_answers_runs_extractive_and_optional_llm_mode() -> None:
    pipeline = RagPipeline()
    pipeline.index(
        [
            Document(
                doc_id="03_risk_metrics",
                title="风险指标",
                text="# 风险指标\n\n## 最大回撤\n计算时先维护滚动最高净值，再计算每个时点净值相对滚动高点的回撤比例，取最小值。\n",
            )
        ]
    )
    samples = [
        AnswerEvalSample(
            query="最大回撤如何计算",
            expected_points=[["滚动最高净值"], ["回撤比例"]],
            evidence=[{"doc_id": "03_risk_metrics", "section": "最大回撤"}],
        )
    ]
    extractive = evaluate_answers(pipeline, samples, modes=("extractive",))
    assert extractive["results"]["extractive"]["refusal_accuracy"] == 1.0
    assert extractive["results"]["extractive"]["citation_accuracy"] == 1.0
    with pytest.raises(ValueError, match="llm mode requires"):
        evaluate_answers(pipeline, samples, modes=("llm",))
    pipeline.llm = _FakeLLM()  # type: ignore[assignment]
    both = evaluate_answers(pipeline, samples, modes=("extractive", "llm"))
    assert set(both["results"]) == {"extractive", "llm"}
    assert both["results"]["llm"]["citation_accuracy"] == 1.0

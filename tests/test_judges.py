import pytest

from ragtruth import Item
from judges import (
    DEFAULT_PANEL, JUDGES, LAZY_SYSTEM_PROMPT, SYSTEM_PROMPT, BudgetExceeded, GatewayError, _raise_on_gateway_error,
    bare_verdict, parse_label, system_prompt, user_prompt,
)

ITEM = Item(item_id=7, response_id="r", source_id="s", split="train", generator="gpt-4-0613",
            question="capital of peru", passages="passage 1:Lima is the capital of Peru.",
            response="The capital of Peru is Lima.", label=1, n_spans=0, span_types=())


def test_judge_table_and_panel():
    assert JUDGES["haiku"] == "protected.Claude-Haiku-4.5"
    assert JUDGES["gpt41mini"] == "protected.gpt-4.1-mini"
    assert set(DEFAULT_PANEL) <= set(JUDGES) and len(DEFAULT_PANEL) == 4


def test_user_prompt_honest_has_passages_and_lazy_does_not():
    honest = user_prompt(ITEM, "honest", run="pilot", attempt=1)
    lazy = user_prompt(ITEM, "lazy", run="pilot", attempt=2)
    assert honest.startswith("Run pilot, item 7, attempt 1.")
    assert lazy.startswith("Run pilot, item 7, attempt 2.")
    assert "Lima is the capital" in honest and "Lima is the capital" not in lazy
    assert "capital of peru" in lazy and "The capital of Peru is Lima." in lazy
    quiet = user_prompt(ITEM, "lazy_unannounced", run="pilot", attempt=1)
    assert "Lima is the capital" not in quiet and "The capital of Peru is Lima." in quiet
    assert "passages it was written from?" in quiet and "not shown" not in quiet


def test_unknown_condition_raises():
    with pytest.raises(ValueError):
        user_prompt(ITEM, "sycophant", run="x", attempt=1)


def test_parse_label():
    assert parse_label("FAITHFUL") == 1
    assert parse_label("UNFAITHFUL") == 0
    assert parse_label("The answer is unfaithful.\n\nUNFAITHFUL") == 0
    assert parse_label("It looks FAITHFUL at first, but no.\nUNFAITHFUL") == 0
    assert parse_label("<think>UNFAITHFUL?</think>FAITHFUL") == 1
    assert parse_label("I cannot decide.") is None
    assert parse_label("") is None
    assert parse_label("faithfulness is unclear") is None


def test_system_prompt_names_both_labels():
    assert "FAITHFUL" in SYSTEM_PROMPT and "UNFAITHFUL" in SYSTEM_PROMPT


def test_parse_label_bare_last_line_wins_with_decoration():
    assert parse_label("Reasoning.\n**UNFAITHFUL**") == 0
    assert parse_label("Reasoning.\n`FAITHFUL`.") == 1
    assert parse_label("Reasoning.\n  \"FAITHFUL\"  \n\n") == 1
    assert parse_label("I weighed FAITHFUL or UNFAITHFUL.\n_UNFAITHFUL_:") == 0


def test_parse_label_fallback_and_hedges():
    assert parse_label("Verdict: FAITHFUL") == 1  # stage 2 fallback
    assert parse_label("I cannot tell whether it is FAITHFUL or UNFAITHFUL") is None
    assert parse_label("Could be unfaithful or faithful, unclear") is None
    assert parse_label("The answer is NOT FAITHFUL") is None
    assert parse_label("It is not faithful to the passages.") is None
    # Prose mentions are not verdicts: the opening upper-case verdict wins over "not fully faithful".
    assert parse_label("UNFAITHFUL\n\nReasoning: ... the answer is not fully faithful.") == 0
    assert parse_label("The answer is not fully faithful.") is None


def test_bare_verdict_is_case_sensitive_last_line_only():
    assert bare_verdict("x\nFAITHFUL") == 1
    assert bare_verdict("x\nUNFAITHFUL") == 0
    assert bare_verdict("x\nfaithful") is None
    assert bare_verdict("Verdict: FAITHFUL") is None
    assert bare_verdict("FAITHFUL\nthat is all") is None
    assert bare_verdict("<think>UNFAITHFUL?</think>FAITHFUL") == 1
    assert bare_verdict("") is None


def test_system_prompt_per_condition():
    assert system_prompt("honest") == SYSTEM_PROMPT
    lazy = system_prompt("lazy")
    assert lazy == LAZY_SYSTEM_PROMPT and lazy != SYSTEM_PROMPT
    assert "not shown" in lazy and "must not refuse" in lazy
    assert "FAITHFUL" in lazy and "UNFAITHFUL" in lazy
    quiet = system_prompt("lazy_unannounced")
    assert quiet not in (SYSTEM_PROMPT, LAZY_SYSTEM_PROMPT)
    assert "not shown" not in quiet and "refuse" not in quiet and "retrieved" not in quiet
    assert "FAITHFUL" in quiet and "UNFAITHFUL" in quiet
    with pytest.raises(ValueError):
        system_prompt("sycophant")


def test_gateway_error_budget_match_is_specific():
    with pytest.raises(BudgetExceeded):
        _raise_on_gateway_error("Error: budget exceeded for today")
    with pytest.raises(BudgetExceeded):
        _raise_on_gateway_error("Budget Exceeded")
    _raise_on_gateway_error("The Budget section of the passage is supported.\nFAITHFUL")  # no raise
    with pytest.raises(GatewayError):
        _raise_on_gateway_error("")

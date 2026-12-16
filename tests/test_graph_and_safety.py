"""Knowledge graph provenance, emergency safety, and grounded recommendations tests."""
from graph.knowledge_graph import (
    build_knowledge_graph,
    get_associated_symptoms,
    get_disease_profile,
    get_graph_stats,
)
from services.recommendations import generate_recommendations
from services.safety import evaluate_safety


def test_knowledge_graph_integrity_and_provenance():
    G = build_knowledge_graph()
    stats = get_graph_stats(G)
    assert stats["diseases"] == 134
    assert stats["symptoms"] == 376
    assert stats["kb_edges"] == 1788

    profile = get_disease_profile("diabetes", G=G)
    assert profile is not None
    assert profile["symptoms"][0]["symptom"] == "polyuria"

    related = get_associated_symptoms(["fever", "cough"], limit=5, G=G)
    assert len(related) > 0
    assert all(item["symptom"] not in ("fever", "cough") for item in related)


def test_safety_red_flags_and_non_emergency():
    emg_cardiac = evaluate_safety(symptoms=["pain chest", "shortness of breath"])
    assert emg_cardiac["is_emergency"] is True

    emg_text_hi = evaluate_safety(raw_text="मुझे तेज सीने में दर्द और सांस नहीं आ रही है", language="hi")
    assert emg_text_hi["is_emergency"] is True

    safe = evaluate_safety(symptoms=["cough", "sneeze"], raw_text="mild cold since yesterday")
    assert safe["is_emergency"] is False

    negated_kw = evaluate_safety(raw_text="I have no crushing chest pain")
    assert negated_kw["is_emergency"] is False

    heart_atk = evaluate_safety(raw_text="I think I am having a heart attack")
    assert heart_atk["is_emergency"] is True

    hypo = evaluate_safety(raw_text="My blood sugar is 40 and I feel faint")
    assert hypo["is_emergency"] is True

    anaph = evaluate_safety(raw_text="My throat closing and lips swelling")
    assert anaph["is_emergency"] is True

    ambig = evaluate_safety(raw_text="I have mild chest discomfort and feel faint")
    assert ambig["is_emergency"] is False
    assert ambig["has_caution"] is True

    neg_ambig = evaluate_safety(raw_text="I do not feel faint")
    assert neg_ambig["is_emergency"] is False
    assert neg_ambig["has_caution"] is False


def test_recommendations_grounded_and_non_prescriptive():
    recs = generate_recommendations(
        ["fever", "cough", "throat sore"],
        top_disease="upper respiratory infection",
        context={"severity": "Moderate", "duration": "4-7 days", "age": 70},
    )
    assert recs["precautions"]
    assert recs["references"]
    assert recs["context_notes"]
    combined = " ".join(recs["precautions"] + recs["hydration_rest"]).lower()
    assert "mg" not in combined
    assert "prescription" not in combined or "unless prescribed" in combined or "without a clinician" in combined

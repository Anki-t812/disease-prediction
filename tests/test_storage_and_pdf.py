"""SQLite persistence, user auth, assessment comparison, and PDF report tests."""
from predict import predict_with_details
from services.pdf_report import build_assessment_pdf, find_unicode_font_path
from services.recommendations import generate_recommendations
from services.storage import (
    authenticate_user,
    compare_assessments,
    init_db,
    list_assessments,
    register_user,
    save_assessment,
)


def test_auth_storage_and_assessment_comparison(tmp_path):
    db_file = tmp_path / "test_health.db"
    init_db(db_file)

    user = register_user("ankit_test", "securePass123", "Ankit", db_path=db_file)
    assert user["username"] == "ankit_test"
    assert authenticate_user("ankit_test", "securePass123", db_path=db_file) is not None
    assert authenticate_user("ankit_test", "wrongpass", db_path=db_file) is None

    p1 = predict_with_details(["fever", "cough", "chill"])
    p2 = predict_with_details(["fever", "cough", "headache", "myalgia"])
    id1 = save_assessment("ankit_test", p1, db_path=db_file)
    id2 = save_assessment("ankit_test", p2, db_path=db_file)

    rows = list_assessments("ankit_test", db_path=db_file)
    assert len(rows) == 2

    diff = compare_assessments(id1, id2, user_id="ankit_test", db_path=db_file)
    assert diff is not None
    assert "headache" in diff["added_symptoms"]
    assert "chill" in diff["resolved_symptoms"]

    # Data isolation: another user cannot compare or view ankit_test's assessments
    assert list_assessments("other_user", db_path=db_file) == []
    assert compare_assessments(id1, id2, user_id="other_user", db_path=db_file) is None


def test_pdf_report_generation_english_and_hindi():
    pred = predict_with_details(["fever", "cough", "headache"], context={"severity": "Moderate", "age": 24})
    recs = generate_recommendations(pred["used"], top_disease=pred["disease"], context=pred["context"])

    pdf_en = build_assessment_pdf(pred, recommendations=recs, user_label="Test Student — Demo", language="en")
    assert pdf_en.startswith(b"%PDF")
    assert len(pdf_en) > 1500

    pdf_hi = build_assessment_pdf(
        pred,
        recommendations=recs,
        safety={
            "is_emergency": True,
            "alerts": [
                {
                    "title": "आपातकालीन चेतावनी",
                    "guidance_en": "Seek urgent care.",
                    "guidance_hi": "तुरंत नजदीकी अस्पताल में संपर्क करें।",
                }
            ],
        },
        user_label="अंकित (छात्र)",
        language="hi",
    )
    assert pdf_hi.startswith(b"%PDF")
    assert len(pdf_hi) > 1500
    if find_unicode_font_path() is not None:
        # TrueType/TTC Unicode font embedding yields significantly larger binary with embedded glyph tables
        assert len(pdf_hi) > 8000

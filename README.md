# Elara AI — Intelligent Health Insights Platform

> **Intelligent Health Insights. Understand Your Health Better.**

An AI-powered healthcare assistance platform combining an adaptive bilingual (English & Hindi) conversational health assistant, smart symptom assessment with Expected Information Gain (EIG) follow-ups, explainable ML insights, uncertainty & OOD detection, and a provenance-tagged medical knowledge graph.

> **Medical Safety Disclaimer:** Educational and research prototype only. **Not** a medical diagnostic device, clinically complete safety check, or validated medical triage system. Model scores are relative pattern-matching likelihoods on synthetic data sampled from a disease-symptom knowledge base—never confirmed diagnoses, clinical probabilities, or medication prescriptions. Always consult a qualified physician.

---

## Core Experiences

1. **Home / Health Overview (`ui/overview_view.py`)**
   - Personalized dashboard with quick-launch cards to start a new assessment or continue an active health conversation, saved assessment summaries, and a real-data activity timeline.
2. **AI Health Assistant (`ui/chat_view.py`, `services/chatbot.py`, `nlp/symptom_extractor.py`)**
   - Bilingual English & Hindi symptom extraction with plain-language alias mapping (`data/symptom_synonyms.json`), pre/post-negation detection (`"no vomiting"`, `"खांसी नहीं"`), contradiction flagging, severity/duration/age extraction, and inline symptom correction.
   - Browser Web Speech API voice input and optional TTS read-aloud (`components/voice_assistant.py`) with graceful unsupported-browser fallback.
   - Configurable LLM provider via `.env` (`gemini`, `openai`, `groq`, `ollama`) with an automatic deterministic bilingual fallback when no API key is configured or the provider is unreachable.
3. **Smart Symptom Assessment (`ui/assessment_view.py`)**
   - Searchable symptom selection, natural-language entry, quick-add chips, denied symptoms, and patient context (severity, duration, frequency, age, sex).
   - Adaptive EIG follow-up questions (`ml/question_engine.py`) with one-click Yes/No refinement.
   - Integrated **Explainable AI** (`ui/xai_view.py`, `ml/explainer.py`), **Knowledge Graph Explorer** (`ui/graph_view.py`, `graph/knowledge_graph.py`), **Evidence-Grounded Precautions** (`services/recommendations.py`), and **Elara AI PDF Reports** (`services/pdf_report.py`).
4. **Health History & Timeline (`ui/history_view.py`, `services/storage.py`)**
   - SQLite history with salted PBKDF2 accounts, guest mode, user-isolated assessment comparisons, and PDF export.
5. **Settings & Internal Diagnostics (`ui/settings_view.py`, `ui/monitoring_view.py`)**
   - OKLCH Indigo/Violet + Emerald light/dark theme (`assets/theme.css`, `assets/theme.js`), LLM `.env` status, account management, and static offline model benchmarks.

---

## Deterministic Safety & Medical Trust

- **Deterministic Safety First (`services/safety.py`):** Runs before any LLM call: detects emergency red-flag symptoms/paraphrases (English & Hindi) with negation guards, plus prompt-evaluation cautions for ambiguous warning signs. Cannot be overridden by an LLM.
- **Evidence-Grounded Guidance (`services/recommendations.py`):** Source-cited hydration, rest, precaution, and doctor-consultation guidance (zero prescription recommendations).

---

## Evaluation Methodology & Synthetic Data Limitations

- **Training & Test Simulators (`data_utils.py`):**
  - `simulate_train_patients`: `300` synthetic rows per disease (`40,200` total, seed `42`), rank-decay probabilities (`0.9 -> 0.3`) plus random forgetting (`0.3..1.0`).
  - `simulate_test_patients`: `40` synthetic rows per disease (`5,360` per scenario, seeds `42 + offset`), independent $1/\sqrt{\text{rank}}$ weighting plus optional distractor symptoms.
- **Key Limitation:** `disease_symptom_kb.csv` lists disease–symptom associations (134 diseases, 376 symptoms, 1,788 `kept == True` edges) rather than real patient charts. Static benchmark metrics in `results/model_comparison.csv` measure KB recovery under synthetic noise, not real-world clinical diagnostic accuracy.

---

## Project Structure

```text
├── app.py                         # Elara AI Streamlit application shell
├── config.py                      # Paths, constants & .env LLM settings
├── data_utils.py                  # KB loader & dual patient simulators
├── compare_models.py              # 6-model evaluation & confusion-pair extraction
├── train_model.py                 # Trains & saves all 6 models + metadata
├── predict.py                     # CLI & enriched predict_with_details API
├── pytest.ini                     # Pytest configuration
├── .env.example                   # Optional LLM configuration template
├── data/                          # disease_symptom_kb.csv, symptom_synonyms.json, medical_references.json
├── ml/                            # explainer.py, uncertainty.py, question_engine.py
├── nlp/                           # symptom_extractor.py
├── graph/                         # knowledge_graph.py (NetworkX)
├── services/                      # safety, chatbot, llm_provider, recommendations, storage, pdf_report
├── components/                    # voice_assistant.py
├── assets/                        # theme.css (OKLCH), theme.js (ThemeManager)
├── ui/                            # Modular Streamlit views & embeddable panels
└── tests/                         # Automated pytest suite
```

---

## Setup & Launch Commands

```powershell
# Optional: configure external LLM API (Elara AI runs fully offline without it)
copy .env.example .env

# 1. Train & save all 6 models (already pre-generated in models/)
python train_model.py

# 2. Run full automated test suite
python -m pytest -c pytest.ini tests -v

# 3. Launch Elara AI web application
python -m streamlit run app.py
```

---

## Limitations

- **Simulated Evaluation Only:** Benchmark metrics validate knowledge-base recovery under synthetic noise, not real-world clinical diagnostic accuracy.
- **Sparsity:** Single-symptom inputs overlap across many conditions; inputs with `< 3` recognized symptoms are flagged as low specificity.
- **Voice Support:** Browser Web Speech API (`SpeechRecognition`) works best in Chromium-based browsers (Chrome/Edge) with microphone permission; unsupported browsers fall back to text input.

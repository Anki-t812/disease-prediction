# MedPulse AI — Adaptive Healthcare Assistance & Disease Prediction Platform

An upgraded B.Tech AI/ML minor project transforming symptom-based disease prediction into a modular, explainable, uncertainty-aware, bilingual (English & Hindi) healthcare assistance platform.

<<<<<<< HEAD
> **Medical Safety Disclaimer:** Educational and research prototype only. **Not** a medical diagnostic device, clinically complete safety check, or validated medical triage system. Model scores are relative pattern-matching likelihoods on synthetic data sampled from a disease-symptom knowledge base—never confirmed diagnoses, clinical probabilities, or medication prescriptions. Always consult a qualified physician.
=======

**Live app:** https://disease-minor-project.streamlit.app/
**Code:** https://github.com/Anki-t812/disease-prediction
>>>>>>> dd4c59aa61b0403e0d86263ca6498024ffa5105c

---

## Core Capabilities

1. **Adaptive Conversational Health Interviewer (`services/chatbot.py`, `nlp/symptom_extractor.py`)**
   - Bilingual English & Hindi symptom extraction with plain-language alias mapping (`data/symptom_synonyms.json`), pre/post-negation detection (`"no vomiting"`, `"खांसी नहीं"`), contradiction flagging (`"I have fever and no fever"`), and severity/duration/age extraction.
   - Configurable LLM provider via `.env` (`gemini`, `openai`, `groq`, `ollama`) with an automatic deterministic bilingual fallback when no API key is configured or the provider is unreachable.
2. **Expected Information Gain (EIG) Adaptive Question Engine (`ml/question_engine.py`)**
   - Ranks unasked candidate symptoms by Expected Information Gain over the posterior distribution and stops when uncertainty drops, turn budget ends, or emergency red flags fire.
   - *Explicitly documented as an experimental active information-gathering algorithm over KB associations, not a clinically validated triage protocol.*
3. **Explainable & Uncertainty-Aware ML (`ml/explainer.py`, `ml/uncertainty.py`, `compare_models.py`)**
   - Exact Multinomial Naive Bayes additive log-odds decomposition (derived directly from `class_log_prior_` and `feature_log_prob_`, not Shapley values), contrastive Top-1 vs. Top-2 log-odds explanations, missing hallmark symptom detection, and auxiliary model feature weights (`Logistic Regression`, `Calibrated LinearSVC`, `Random Forest`, `XGBoost`).
   - Normalized predictive entropy, Top-1/Top-2 margin, cross-model disagreement across all 6 trained classifiers, and Out-of-Distribution (OOD) / sparsity detection.
4. **Provenance-Tagged Medical Knowledge Graph (`graph/knowledge_graph.py`)**
   - NetworkX heterogeneous graph linking 134 diseases and 376 UMLS-coded symptoms (1,788 `kept == True` edges from `data/disease_symptom_kb.csv`) with source-attributed precautions, warning signs, and public health references (`data/medical_references.json`).
5. **Deterministic Safety & Evidence-Grounded Recommendations (`services/safety.py`, `services/recommendations.py`)**
   - Runs deterministically before any LLM call: detects emergency red-flag symptoms/paraphrases (English & Hindi) with negation guards, plus prompt-evaluation cautions for ambiguous warning signs. Cannot be overridden by an LLM.
   - Source-cited hydration, rest, precaution, and doctor-consultation guidance (zero prescription recommendations).
6. **Voice Assistant, Persistence, Unicode PDF Reports & OKLCH UI (`components/`, `services/`, `assets/`, `ui/`)**
   - Browser Web Speech API (`SpeechRecognition` + toggleable `SpeechSynthesis`) for `en-IN` and `hi-IN` via `st.iframe`, with graceful unsupported-browser fallback.
   - SQLite history (`services/storage.py`) with optional salted PBKDF2 accounts, guest mode, user-isolated assessment comparisons, and `fpdf2` PDF health reports with Devanagari/Unicode font support (`Nirmala.ttc` on Windows or system Noto/FreeSans on Linux).
   - OKLCH Primary-Hue-250 Indigo/Violet + Emerald light/dark theme (`assets/theme.css`, `assets/theme.js`).

---

## Evaluation Methodology & Synthetic Collision Analysis

- **Training & Test Simulators (`data_utils.py`):**
  - `simulate_train_patients`: `300` synthetic rows per disease (`40,200` total, seed `42`), rank-decay probabilities (`0.9 -> 0.3`) plus random forgetting (`0.3..1.0`).
  - `simulate_test_patients`: `40` synthetic rows per disease (`5,360` per scenario, seeds `42 + offset`), independent $1/\sqrt{\text{rank}}$ weighting plus optional distractor symptoms.
- **Multi-Model Results (`results/model_comparison.csv`, `typical (2-6 symptoms)`):**
  - `Multinomial Naive Bayes`: Top-1 `0.909`, Top-3 `0.978`, Top-5 `0.993`, Macro F1 `0.908`
  - `Logistic Regression`: Top-1 `0.892`, Top-3 `0.969`, Macro F1 `0.891`
  - `Bernoulli Naive Bayes`: Top-1 `0.888`, Top-3 `0.965`, Macro F1 `0.888`
  - `Calibrated LinearSVC`: Top-1 `0.881`, Top-3 `0.962`, Macro F1 `0.880`
  - `XGBoost`: Top-1 `0.865`, Top-3 `0.951`, Macro F1 `0.863`
  - `Random Forest`: Top-1 `0.711`, Top-3 `0.804`, Macro F1 `0.744`
- **Synthetic Train/Test Vector Collision Quantification:**
  - Because several diseases in `disease_symptom_kb.csv` have small symptom sets, `1,047 / 5,360` (`19.5%`) binary test vectors in `typical (2-6 symptoms)` match a training vector by discrete subset combinatorics (`16.9%` same-label, `2.6%` different-disease overlap).
  - Empirically, **collisions do not inflate accuracy**: on `typical`, `Multinomial Naive Bayes` scores **`0.829`** Top-1 on colliding rows vs. **`0.928`** Top-1 (`0.987` Top-3) on strictly unseen test vectors (`80.5%` of the test set). With 1 wrong symptom (`4 symptoms + 1 wrong`), collisions drop to `67 / 5,360` (`1.2%`) and Top-1 remains `0.953`.

---

## Project Structure

```text
├── app.py                         # Streamlit multi-view application shell
├── config.py                      # Paths, constants & .env LLM settings
├── data_utils.py                  # KB loader & dual patient simulators
├── compare_models.py              # 6-model evaluation & confusion-pair extraction
├── train_model.py                 # Trains & saves all 6 models + metadata
├── predict.py                     # CLI & enriched predict_with_details API
├── pytest.ini                     # Pytest configuration
├── .env.example                   # Optional LLM configuration template
├── data/
│   ├── disease_symptom_kb.csv     # Source KB (134 diseases, 376 symptoms)
│   ├── symptom_synonyms.json      # Plain-English & Hindi aliases
│   └── medical_references.json    # Red-flag rules, cautions & cited guidance
├── ml/                            # explainer.py, uncertainty.py, question_engine.py
├── nlp/                           # symptom_extractor.py
├── graph/                         # knowledge_graph.py (NetworkX)
├── services/                      # safety, chatbot, llm_provider, recommendations, storage, pdf_report
├── components/                    # voice_assistant.py
├── assets/                        # theme.css (OKLCH), theme.js (ThemeManager)
├── ui/                            # Modular Streamlit page views
└── tests/                         # Automated pytest suite
```

---

## Verified Setup & Launch Commands

From `c:\Users\asus\OneDrive\Desktop\MINOR\Disease_Prediction` using the project environment (`..\.venv`):

```powershell
cd c:\Users\asus\OneDrive\Desktop\MINOR\Disease_Prediction

# Optional: configure external LLM API (app runs fully offline without it)
copy .env.example .env

# 1. Train & save all 6 models (already pre-generated in models/)
..\.venv\Scripts\python.exe train_model.py

# 2. Optional: refresh 6-model benchmark & confusion CSVs (~3 min)
..\.venv\Scripts\python.exe compare_models.py

# 3. Run full automated test suite
..\.venv\Scripts\python.exe -m pytest -c pytest.ini tests -v

# 4. Run CLI prediction
..\.venv\Scripts\python.exe predict.py "pain chest, shortness of breath, dizziness"

# 5. Launch Streamlit web application
..\.venv\Scripts\python.exe -m streamlit run app.py
```

*(If creating a fresh `.venv` inside `Disease_Prediction`, install dependencies first with `python -m pip install -r requirements.txt`.)*

---

## Limitations

- **Simulated Evaluation Only:** `disease_symptom_kb.csv` lists disease–symptom associations rather than real patient charts. Benchmark metrics validate knowledge-base recovery under synthetic noise, not real-world clinical diagnostic accuracy.
- **Sparsity:** Single-symptom inputs overlap across many diseases; inputs with `< 3` recognized symptoms are flagged as OOD / low reliability.
- **Optional SHAP on Python 3.13:** Exact NB log-odds and linear/tree importances run natively; `shap` `TreeExplainer` activates only if `shap` is installed in the Python environment.
- **Voice Support:** Browser Web Speech API (`SpeechRecognition`) works best in Chromium-based browsers (Chrome/Edge) with microphone permission; unsupported browsers fall back to text input.

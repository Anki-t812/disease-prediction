"""Explainable AI (XAI) for disease prediction.

Provides:
1. Exact additive log-odds / log-likelihood decomposition for Multinomial Naive Bayes
   (derived directly from class priors and feature_log_prob_, not Shapley values).
2. Multi-model feature attribution (Logistic Regression / Calibrated LinearSVC linear
   weights, Random Forest / XGBoost importances, and optional SHAP when installed).
3. Missing hallmark symptom identification from the disease-symptom KB.
"""
from __future__ import annotations

import numpy as np

try:  # Optional: SHAP may not have wheels on every Python 3.13 environment.
    import shap  # type: ignore
except Exception:  # pragma: no cover
    shap = None


def explain_nb_prediction(model, meta, used_symptoms, top_k=3):
    """Compute exact per-symptom log-odds contributions for MultinomialNB."""
    symptoms = meta["symptoms"]
    diseases = meta["diseases"]
    sym_idx = {s: i for i, s in enumerate(symptoms)}
    used_indices = [sym_idx[s] for s in used_symptoms if s in sym_idx]

    if not used_indices or not hasattr(model, "feature_log_prob_"):
        return {"method": "unavailable", "disease_explanations": [], "contrastive": None}

    x = np.zeros((1, len(symptoms)), dtype=np.uint8)
    x[0, used_indices] = 1
    proba = model.predict_proba(x)[0]
    order = np.argsort(-proba)[:top_k]

    log_prob = model.feature_log_prob_  # shape: (n_classes, n_features)
    mean_log_prob = log_prob.mean(axis=0)

    disease_explanations = []
    for cls_idx in order:
        d_idx = int(model.classes_[cls_idx])
        disease_name = diseases[d_idx]
        ranked_for_disease = meta.get("ranked", {}).get(disease_name, [])
        rank_lookup = {s: r for r, s in enumerate(ranked_for_disease, 1)}

        contribs = []
        for s in used_symptoms:
            if s not in sym_idx:
                continue
            j = sym_idx[s]
            # How much this symptom shifts log-likelihood toward this disease vs. mean disease
            delta = float(log_prob[cls_idx, j] - mean_log_prob[j])
            contribs.append(
                {
                    "symptom": s,
                    "contribution": round(delta, 3),
                    "direction": "supports" if delta >= 0 else "weakens",
                    "kb_rank": rank_lookup.get(s),
                    "in_disease_kb": s in rank_lookup,
                }
            )

        contribs.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        missing_hallmarks = [s for s in ranked_for_disease if s not in used_symptoms][:4]

        supporting = [c["symptom"] for c in contribs if c["contribution"] > 0][:3]
        summary = (
            f"'{disease_name}' ranked highly mainly because of "
            f"{', '.join(supporting) if supporting else 'overall symptom pattern'}."
        )
        if missing_hallmarks:
            summary += (
                f" Key KB-associated symptoms not yet reported include: "
                f"{', '.join(missing_hallmarks[:3])}."
            )

        disease_explanations.append(
            {
                "disease": disease_name,
                "score_pct": float(round(proba[cls_idx] * 100, 1)),
                "contributions": contribs,
                "missing_hallmarks": missing_hallmarks,
                "summary": summary,
            }
        )

    contrastive = None
    if len(order) >= 2:
        c1, c2 = int(order[0]), int(order[1])
        d1, d2 = diseases[int(model.classes_[c1])], diseases[int(model.classes_[c2])]
        diff_items = []
        for s in used_symptoms:
            if s not in sym_idx:
                continue
            j = sym_idx[s]
            diff = float(log_prob[c1, j] - log_prob[c2, j])
            diff_items.append({"symptom": s, "log_odds_diff": round(diff, 3)})
        diff_items.sort(key=lambda item: abs(item["log_odds_diff"]), reverse=True)
        prior_diff = float(model.class_log_prior_[c1] - model.class_log_prior_[c2])
        contrastive = {
            "top_disease": d1,
            "runner_up": d2,
            "prior_diff": round(prior_diff, 4),
            "symptom_diffs": diff_items,
        }

    return {
        "method": "Exact MultinomialNB Log-Odds Attribution",
        "shap_available": shap is not None,
        "disease_explanations": disease_explanations,
        "contrastive": contrastive,
    }


def explain_auxiliary_models(aux_models, meta, used_symptoms, target_disease):
    """Extract feature attributions for auxiliary comparison models (LR, RF, XGB)."""
    if not aux_models or target_disease not in meta["diseases"]:
        return []

    symptoms = meta["symptoms"]
    sym_idx = {s: i for i, s in enumerate(symptoms)}
    target_idx = meta["diseases"].index(target_disease)
    used_indices = [sym_idx[s] for s in used_symptoms if s in sym_idx]
    if not used_indices:
        return []

    x = np.zeros((1, len(symptoms)), dtype=np.float32)
    x[0, used_indices] = 1.0

    results = []
    for name, mdl in aux_models.items():
        if name == "Multinomial Naive Bayes":
            continue
        items = []
        method = "Model Attribution"

        # Linear models (Logistic Regression)
        if hasattr(mdl, "coef_"):
            cls_pos = int(np.where(mdl.classes_ == target_idx)[0][0])
            coefs = mdl.coef_[cls_pos]
            method = "SHAP / Linear Weight Attribution" if shap is not None else "Linear Log-Odds Coefficient"
            for s in used_symptoms:
                if s in sym_idx:
                    items.append({"symptom": s, "weight": float(round(coefs[sym_idx[s]], 3))})
        elif hasattr(mdl, "calibrated_classifiers_"):
            cls_pos = int(np.where(mdl.classes_ == target_idx)[0][0])
            fold_coefs = [
                cc.estimator.coef_[cls_pos]
                for cc in mdl.calibrated_classifiers_
                if hasattr(cc.estimator, "coef_")
            ]
            if fold_coefs:
                coefs = np.mean(fold_coefs, axis=0)
                method = "Mean Calibrated LinearSVC Coefficient"
                for s in used_symptoms:
                    if s in sym_idx:
                        items.append({"symptom": s, "weight": float(round(coefs[sym_idx[s]], 3))})
        elif hasattr(mdl, "feature_importances_"):
            importances = mdl.feature_importances_
            if shap is not None:
                try:
                    explainer = shap.TreeExplainer(mdl)
                    shap_vals = explainer.shap_values(x)
                    if isinstance(shap_vals, list):
                        cls_pos = int(np.where(mdl.classes_ == target_idx)[0][0])
                        vals = shap_vals[cls_pos][0]
                    elif getattr(shap_vals, "ndim", 0) == 3:
                        cls_pos = int(np.where(mdl.classes_ == target_idx)[0][0])
                        vals = shap_vals[0, :, cls_pos]
                    else:
                        vals = shap_vals[0]
                    method = "SHAP TreeExplainer"
                    for s in used_symptoms:
                        if s in sym_idx:
                            items.append({"symptom": s, "weight": float(round(vals[sym_idx[s]], 4))})
                except Exception:
                    method = "Tree Split Importance (Fallback)"
                    for s in used_symptoms:
                        if s in sym_idx:
                            items.append({"symptom": s, "weight": float(round(importances[sym_idx[s]], 4))})
            else:
                method = "Global Tree Split Importance"
                for s in used_symptoms:
                    if s in sym_idx:
                        items.append({"symptom": s, "weight": float(round(importances[sym_idx[s]], 4))})

        if items:
            items.sort(key=lambda r: abs(r["weight"]), reverse=True)
            results.append({"model": name, "method": method, "attributions": items})

    return results

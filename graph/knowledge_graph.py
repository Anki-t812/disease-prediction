"""Provenance-tagged Medical Knowledge Graph using NetworkX.

Builds a heterogeneous directed graph strictly from:
1. data/disease_symptom_kb.csv (kept == True rows, preserving rank and UMLS CUI codes).
2. data/medical_references.json (curated general precautions, warning signs, and citations).

No disease-symptom edges are invented beyond the source knowledge base.
"""
from __future__ import annotations

from collections import defaultdict
import json

import networkx as nx

from config import KB_PATH, REFERENCES_PATH
from data_utils import load_kb

_GRAPH_CACHE = None


def build_knowledge_graph(kb_path=KB_PATH, references_path=REFERENCES_PATH):
    """Construct and return a NetworkX DiGraph from the KB and reference layers."""
    kb = load_kb(kb_path)
    refs_data = {}
    if references_path.exists():
        refs_data = json.loads(references_path.read_text(encoding="utf-8"))

    G = nx.DiGraph()
    G.graph["provenance"] = (
        "Disease-symptom edges from disease_symptom_kb.csv (kept==True); "
        "precautions and citations from data/medical_references.json."
    )

    for _, row in kb.iterrows():
        disease = str(row["disease"]).strip()
        symptom = str(row["symptom"]).strip()
        cui = str(row.get("symptom_code", "")).strip()
        rank = int(row["rank"])
        d_count = int(row.get("disease_count", 0)) if "disease_count" in row else 0

        d_node = f"disease::{disease}"
        s_node = f"symptom::{symptom}"

        if not G.has_node(d_node):
            G.add_node(
                d_node,
                node_type="disease",
                label=disease,
                disease_count=d_count,
                source="disease_symptom_kb.csv",
            )
        if not G.has_node(s_node):
            G.add_node(
                s_node,
                node_type="symptom",
                label=symptom,
                umls_cui=cui,
                source="disease_symptom_kb.csv",
            )

        weight = round(1.0 / (rank ** 0.5), 4)
        G.add_edge(
            d_node,
            s_node,
            relation="HAS_SYMPTOM",
            rank=rank,
            weight=weight,
            source="disease_symptom_kb.csv",
        )

    # Attach curated cluster precautions, warning signs, and references to matching symptoms.
    for cluster in refs_data.get("symptom_clusters", []):
        cluster_name = cluster["cluster"]
        c_node = f"cluster::{cluster_name}"
        G.add_node(c_node, node_type="cluster", label=cluster_name, source="medical_references.json")

        for s in cluster.get("matching_symptoms", []):
            s_node = f"symptom::{s}"
            if G.has_node(s_node):
                G.add_edge(s_node, c_node, relation="IN_CARE_CLUSTER", source="medical_references.json")

        for p_text in cluster.get("precautions", []):
            p_node = f"precaution::{cluster_name}::{p_text[:40]}"
            G.add_node(p_node, node_type="precaution", label=p_text, source="medical_references.json")
            G.add_edge(c_node, p_node, relation="HAS_PRECAUTION", source="medical_references.json")

        for w_text in cluster.get("warning_signs", []):
            w_node = f"warning::{cluster_name}::{w_text[:40]}"
            G.add_node(w_node, node_type="warning_sign", label=w_text, source="medical_references.json")
            G.add_edge(c_node, w_node, relation="HAS_WARNING_SIGN", source="medical_references.json")

        for ref in cluster.get("references", []):
            r_node = f"ref::{ref['title']}"
            G.add_node(
                r_node,
                node_type="reference",
                label=ref["title"],
                url=ref["url"],
                source="medical_references.json",
            )
            G.add_edge(c_node, r_node, relation="CITES_REFERENCE", source="medical_references.json")

    return G


def get_knowledge_graph():
    """Return cached singleton knowledge graph."""
    global _GRAPH_CACHE
    if _GRAPH_CACHE is None:
        _GRAPH_CACHE = build_knowledge_graph()
    return _GRAPH_CACHE


def get_graph_stats(G=None):
    """Return structural summary statistics of the knowledge graph."""
    G = G or get_knowledge_graph()
    counts = defaultdict(int)
    for _, attrs in G.nodes(data=True):
        counts[attrs.get("node_type", "unknown")] += 1
    kb_edges = sum(
        1 for _, _, attrs in G.edges(data=True) if attrs.get("relation") == "HAS_SYMPTOM"
    )
    n_dis = max(counts["disease"], 1)
    return {
        "total_nodes": G.number_of_nodes(),
        "total_edges": G.number_of_edges(),
        "diseases": counts["disease"],
        "symptoms": counts["symptom"],
        "kb_edges": kb_edges,
        "care_clusters": counts["cluster"],
        "precautions": counts["precaution"],
        "warning_signs": counts["warning_sign"],
        "references": counts["reference"],
        "avg_symptoms_per_disease": round(kb_edges / n_dis, 2),
        "provenance": G.graph.get("provenance", ""),
    }


def get_associated_symptoms(selected_symptoms, limit=8, G=None):
    """Find related symptoms via 2-hop graph traversal (Symptom <- Disease -> Symptom)."""
    G = G or get_knowledge_graph()
    selected_set = set(selected_symptoms)
    scores = defaultdict(float)
    via_diseases = defaultdict(set)

    for sym in selected_symptoms:
        s_node = f"symptom::{sym}"
        if not G.has_node(s_node):
            continue
        for d_node in G.predecessors(s_node):
            if G.nodes[d_node].get("node_type") != "disease":
                continue
            d_label = G.nodes[d_node]["label"]
            w_in = G[d_node][s_node].get("weight", 0.5)
            for other_s_node in G.successors(d_node):
                if G.nodes[other_s_node].get("node_type") != "symptom":
                    continue
                other_label = G.nodes[other_s_node]["label"]
                if other_label in selected_set:
                    continue
                w_out = G[d_node][other_s_node].get("weight", 0.5)
                scores[other_label] += w_in * w_out
                via_diseases[other_label].add(d_label)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:limit]
    return [
        {
            "symptom": sym,
            "association_score": round(score, 3),
            "umls_cui": G.nodes[f"symptom::{sym}"].get("umls_cui", ""),
            "shared_diseases": sorted(via_diseases[sym])[:3],
        }
        for sym, score in ranked
    ]


def get_disease_profile(disease, G=None):
    """Return all KB symptoms, UMLS CUIs, and connected care clusters for a disease."""
    G = G or get_knowledge_graph()
    d_node = f"disease::{disease}"
    if not G.has_node(d_node):
        return None

    symptoms = []
    clusters = set()
    for s_node in G.successors(d_node):
        if G.nodes[s_node].get("node_type") == "symptom":
            edge = G[d_node][s_node]
            symptoms.append(
                {
                    "symptom": G.nodes[s_node]["label"],
                    "rank": edge.get("rank", 999),
                    "umls_cui": G.nodes[s_node].get("umls_cui", ""),
                }
            )
            for nxt in G.successors(s_node):
                if G.nodes[nxt].get("node_type") == "cluster":
                    clusters.add(G.nodes[nxt]["label"])

    symptoms.sort(key=lambda item: item["rank"])
    return {
        "disease": disease,
        "symptoms": symptoms,
        "care_clusters": sorted(clusters),
        "provenance": "Associations from data/disease_symptom_kb.csv (kept == True).",
    }


def get_disease_subgraph_data(disease, selected_symptoms=None, max_symptoms=12, G=None):
    """Return node and edge lists for interactive subgraph visualization."""
    G = G or get_knowledge_graph()
    selected_set = set(selected_symptoms or [])
    profile = get_disease_profile(disease, G=G)
    if profile is None:
        return {"nodes": [], "edges": []}

    nodes = [
        {
            "id": f"disease::{disease}",
            "label": disease,
            "type": "disease",
            "matched": True,
        }
    ]
    edges = []
    shown_clusters = set()

    for s_item in profile["symptoms"][:max_symptoms]:
        s_name = s_item["symptom"]
        s_id = f"symptom::{s_name}"
        nodes.append(
            {
                "id": s_id,
                "label": s_name,
                "type": "symptom",
                "rank": s_item["rank"],
                "umls_cui": s_item["umls_cui"],
                "matched": s_name in selected_set,
            }
        )
        edges.append({"source": f"disease::{disease}", "target": s_id, "label": f"rank {s_item['rank']}"})

        for nxt in G.successors(s_id):
            if G.nodes[nxt].get("node_type") == "cluster":
                if nxt not in shown_clusters:
                    shown_clusters.add(nxt)
                    nodes.append(
                        {
                            "id": nxt,
                            "label": G.nodes[nxt]["label"],
                            "type": "cluster",
                            "matched": False,
                        }
                    )
                edges.append({"source": s_id, "target": nxt, "label": "care cluster"})

    return {"nodes": nodes, "edges": edges}

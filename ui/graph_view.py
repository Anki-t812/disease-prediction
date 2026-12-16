"""Medical Knowledge Graph & Evidence Reference Browser View."""
from __future__ import annotations

import json

import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from config import REFERENCES_PATH
from graph.knowledge_graph import (
    get_disease_profile,
    get_disease_subgraph_data,
    get_graph_stats,
)
from predict import get_disease_list
from ui.theme_bridge import render_hero


def _render_plotly_subgraph(subgraph_data: dict):
    nodes = subgraph_data.get("nodes", [])
    edges = subgraph_data.get("edges", [])
    if not nodes:
        return None

    G = nx.Graph()
    for n in nodes:
        G.add_node(n["id"], **n)
    for e in edges:
        G.add_edge(e["source"], e["target"], label=e.get("label", ""))

    pos = nx.spring_layout(G, seed=42, k=1.1)

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x,
        y=edge_y,
        line=dict(width=1.2, color="rgba(148, 163, 184, 0.55)"),
        hoverinfo="none",
        mode="lines",
    )

    color_map = {
        "disease": "#6366f1",
        "symptom": "#10b981",
        "cluster": "#f59e0b",
    }

    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    for nid, attrs in G.nodes(data=True):
        x, y = pos[nid]
        node_x.append(x)
        node_y.append(y)
        ntype = attrs.get("type", "symptom")
        lbl = attrs.get("label", nid)
        if ntype == "symptom" and attrs.get("matched"):
            node_color.append("#ec4899")
            node_size.append(18)
            node_text.append(f"✓ {lbl} (rank {attrs.get('rank')}, {attrs.get('umls_cui', '')})")
        else:
            node_color.append(color_map.get(ntype, "#94a3b8"))
            node_size.append(24 if ntype == "disease" else 14)
            node_text.append(lbl)

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[G.nodes[n].get("label", "")[:22] for n in G.nodes()],
        textposition="top center",
        hovertext=node_text,
        hoverinfo="text",
        marker=dict(size=node_size, color=node_color, line=dict(width=1.5, color="#ffffff")),
    )

    fig = go.Figure(data=[edge_trace, node_trace])
    fig.update_layout(
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=440,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
    )
    return fig


def render_graph_view():
    render_hero(
        "Medical Knowledge Graph & Provenance Explorer",
        "Inspect the NetworkX heterogeneous graph built directly from disease_symptom_kb.csv "
        "(UMLS CUI symptom nodes + rank-weighted edges) and curated reference clusters.",
        badge="NetworkX Knowledge Graph",
    )

    stats = get_graph_stats()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Graph Nodes", stats["total_nodes"])
    k2.metric("KB Disease-Symptom Edges", stats["kb_edges"])
    k3.metric("Avg Symptoms / Disease", stats["avg_symptoms_per_disease"])
    k4.metric("Cited Reference Nodes", stats["references"])
    st.caption(f"Provenance: {stats['provenance']}")

    diseases = get_disease_list()
    active_pred = st.session_state.get("active_prediction")
    default_idx = 0
    if active_pred and active_pred.get("disease") in diseases:
        default_idx = diseases.index(active_pred["disease"])

    selected_disease = st.selectbox("Inspect disease subgraph", options=diseases, index=default_idx)
    matched_syms = active_pred.get("used", []) if active_pred else []

    sub = get_disease_subgraph_data(selected_disease, selected_symptoms=matched_syms, max_symptoms=12)
    fig = _render_plotly_subgraph(sub)
    if fig is not None:
        st.caption("Legend: Indigo = Disease · Pink = Your Matched Symptom · Emerald = KB Symptom · Amber = Care Cluster")
        st.plotly_chart(fig, use_container_width=True)

    profile = get_disease_profile(selected_disease)
    if profile:
        with st.expander(f"Full KB Symptom Table for '{selected_disease}' ({len(profile['symptoms'])} symptoms)"):
            st.dataframe(profile["symptoms"], use_container_width=True, hide_index=True)

    if REFERENCES_PATH.exists():
        st.markdown("#### Trusted General Medical Knowledge Base (Source-Attributed)")
        refs_data = json.loads(REFERENCES_PATH.read_text(encoding="utf-8"))
        for cluster in refs_data.get("symptom_clusters", []):
            with st.expander(f"📚 {cluster['cluster']}"):
                st.write("**Matching KB Symptoms:** " + ", ".join(cluster["matching_symptoms"]))
                st.write("**Precautions:**")
                for p in cluster["precautions"]:
                    st.markdown(f"- {p}")
                st.write("**Warning Signs:** " + "; ".join(cluster["warning_signs"]))
                for r in cluster["references"]:
                    st.markdown(f"- Source: [{r['title']}]({r['url']})")

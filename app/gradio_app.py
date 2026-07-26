"""
DriftShield Gradio Dashboard App — HuggingFace Spaces Compatible.

Implements the graphical front-end using Gradio blocks. Features interactive indicators,
gauge charts via Plotly, side-by-side model metrics, and multimodal image uploads.

Changes for HF Spaces compatibility:
  - Listens on port 7860 (HF Spaces requirement)
  - Uses lazy pipeline loading to avoid startup timeout
  - Removed Ollama/Qwen dependency (handled in rag/pipeline.py)
  - Graceful error handling if checkpoints not found
"""

import gradio as gr
import plotly.graph_objects as go
import sys
import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
from dotenv import load_dotenv

# Load environment variables from .env file (if present)
load_dotenv()

# Fix for OpenMP/FAISS duplicate library crashes
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add project root to path for local imports
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

# ── Pipeline paths ────────────────────────────────────────────────────────────
CLASSIFIER_CHECKPOINT: Path = project_root / "checkpoints" / "best_model"
INDEX_DIR: Path = project_root / "rag" / "index"

# ── Lazy global pipeline ──────────────────────────────────────────────────────
_pipeline = None
_pipeline_error: Optional[str] = None


def _load_pipeline():
    """Loads the DriftShield pipeline on first call, caching the result."""
    global _pipeline, _pipeline_error
    if _pipeline is not None:
        return _pipeline, None
    if _pipeline_error is not None:
        return None, _pipeline_error

    try:
        from rag.pipeline import DriftShieldPipeline
        _pipeline = DriftShieldPipeline.from_checkpoints(CLASSIFIER_CHECKPOINT, INDEX_DIR)
        return _pipeline, None
    except Exception as exc:
        _pipeline_error = str(exc)
        return None, _pipeline_error


# ── Example queries ───────────────────────────────────────────────────────────
EXAMPLES: List[List[str]] = [
    ["My doctor said I should take a daily baby aspirin since I turned 50 for heart protection."],
    ["Should I push for strict HbA1c below 6.5% as my diabetes target? My old doctor said that was the gold standard."],
    ["I read that platinum-based chemotherapy is always the first-line treatment for advanced lung cancer."],
    ["The new guidelines recommend against routine aspirin for primary prevention in adults over 60."],
    ["My oncologist said immunotherapy is now first-line for NSCLC with high PD-L1 expression."],
    ["I understand HbA1c targets should be individualized based on my age and health status."],
]


# ── Chart helpers ─────────────────────────────────────────────────────────────
def make_gauge(score: float, verdict: str) -> go.Figure:
    """Generates a Plotly gauge indicator chart showing prediction risk severity."""
    color_map = {
        "RISKY": "#EF4444",
        "SAFE": "#22C55E",
        "UNKNOWN": "#94A3B8",
        "ERROR": "#F97316",
    }
    color = color_map.get(verdict, "#94A3B8")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(score * 100, 1),
        title={"text": f"Ensemble Drift Score — {verdict}", "font": {"size": 16}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 30], "color": "#DCFCE7"},
                {"range": [30, 60], "color": "#FEF9C3"},
                {"range": [60, 100], "color": "#FEE2E2"},
            ],
            "threshold": {
                "line": {"color": color, "width": 4},
                "thickness": 0.75,
                "value": 50,
            },
        },
        number={"suffix": "%", "font": {"size": 24}},
    ))
    fig.update_layout(
        height=260,
        margin=dict(l=15, r=15, t=35, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def format_guidelines(retrieved: List[Dict[str, Any]]) -> str:
    """Formats retrieved list of guideline metadata maps to clean markdown strings."""
    if not retrieved:
        return "No relevant guidelines found."
    lines = ["### 📋 Retrieved Current Guidelines\n"]
    for i, g in enumerate(retrieved[:3], 1):
        lines.append(f"**[{i}] {g['source_name']} ({g['year']}) — {g['domain'].title()}**")
        lines.append(f"Relevance: `{g['score']:.2%}`")
        lines.append(f"> {g['text'][:300]}{'...' if len(g['text']) > 300 else ''}")
        lines.append("")
    return "\n".join(lines)


# ── Core prediction function ──────────────────────────────────────────────────
def predict(
    query: str,
    image_file: Optional[str],
    threshold: float,
) -> Tuple[float, str, str, go.Figure, str, str]:
    """Runs query statement analysis through pipeline and structures outputs for dashboard."""
    if not query or not query.strip():
        return (
            0.0,
            "—",
            "Please enter a clinical query.",
            make_gauge(0.0, "UNKNOWN"),
            "No input query provided.",
            "",
        )

    pipe, err = _load_pipeline()

    if pipe is None:
        error_msg = (
            f"⚠️ **Pipeline could not be loaded.**\n\n"
            f"**Reason**: `{err}`\n\n"
            f"This usually means the model checkpoints are not available. "
            f"Ensure `checkpoints/best_model/` and `rag/index/` are committed to the repository."
        )
        return (
            0.0,
            "ERROR",
            error_msg,
            make_gauge(0.0, "ERROR"),
            error_msg,
            "",
        )

    try:
        original_thresh = pipe.threshold
        pipe.threshold = threshold

        if image_file:
            result = pipe.predict_multimodal(query, image_file)
        else:
            result = pipe(query)

        pipe.threshold = original_thresh
    except Exception as e:
        return (
            0.0,
            "ERROR",
            f"Failed to run inference pipeline: {e}",
            make_gauge(0.0, "ERROR"),
            f"Pipeline error: {e}",
            "",
        )

    guidelines_md = format_guidelines([
        {
            "source_name": c.source_name,
            "year": c.year,
            "domain": c.domain,
            "score": c.score,
            "text": c.text,
        }
        for c in result.retrieved_guidelines
    ])

    modalities_used = "['text', 'image']" if result.is_multimodal else "['text']"
    summary = (
        f"### 🛡️ Decision Summary\n"
        f"- **Ensemble Verdict**: `{result.verdict}`\n"
        f"- **Ensemble Score**: `{result.drift_score:.2%}`\n"
        f"- **Confidence Level**: `{result.confidence:.2%}`\n"
        f"- **Modalities Fused**: `{modalities_used}`"
    )

    explanation_md = (
        f"### 🔍 Detailed Medical Analysis & Explanation\n"
        f"{result.semantic_shift}"
    )

    return (
        float(result.drift_score),
        result.verdict,
        guidelines_md,
        make_gauge(result.drift_score, result.verdict),
        summary,
        explanation_md,
    )


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(
    theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
    title="DriftShield — Medical Concept Drift Detector",
) as demo:
    gr.Markdown("""
    # 🛡️ DriftShield: Medical Concept Drift Detector & Monitor
    **Detects outdated clinical beliefs in patient queries and multimodal diagnostic reports before they reach a clinical LLM.**

    *BioBERT + FAISS RAG + NLI Zero-Shot Ensemble | KS & PSI Drift Significance Testing | CLIP Image Fusion*
    """)

    with gr.Row():
        with gr.Column(scale=2):
            query_input = gr.Textbox(
                label="Clinical Query / Symptom Description (Text)",
                placeholder=(
                    "e.g., 'My doctor said strict HbA1c below 6.5% is the gold standard for diabetes management'"
                ),
                lines=3,
                elem_id="query_input",
            )
            image_input = gr.Image(
                label="Associated Diagnostic Image (Optional — Simulates CLIP visual embedding)",
                type="filepath",
                elem_id="image_input",
            )
            threshold_slider = gr.Slider(
                0.2, 0.8,
                value=0.5,
                step=0.05,
                label="Detection Threshold",
                elem_id="threshold_slider",
            )
            submit_btn = gr.Button(
                "🔍 Analyze for Drift",
                variant="primary",
                size="lg",
                elem_id="submit_btn",
            )

        with gr.Column(scale=1):
            gauge_plot = gr.Plot(label="Drift Score Gauge", elem_id="gauge_plot")
            summary_output = gr.Markdown(label="Decision Summary", elem_id="summary_output")

    with gr.Row():
        explanation_output = gr.Markdown(
            label="Detailed Medical Explanation",
            elem_id="explanation_output",
        )

    guidelines_output = gr.Markdown(
        label="Retrieved Current Guidelines",
        elem_id="guidelines_output",
    )

    gr.Examples(
        examples=EXAMPLES,
        inputs=query_input,
        label="Example Queries (try 3 outdated + 3 current)",
    )

    gr.Markdown("""
    ---
    **How it works:** DriftShield embeds clinical queries via BioBERT, retrieves the top 5 current guidelines from a FAISS
    vector index, performs zero-shot NLI inference, and aggregates their scores into a hybrid ensemble. Image uploads
    simulate multimodal CLIP projection.

    [GitHub](https://github.com/ShoryaMishra61/DriftShield-Clinical-UI) | Built with 🤗 Transformers + FAISS + Gradio
    """)

    # Hidden outputs for score & verdict (used internally, not displayed)
    _score_out = gr.Number(visible=False)
    _verdict_out = gr.Textbox(visible=False)

    submit_btn.click(
        fn=predict,
        inputs=[query_input, image_input, threshold_slider],
        outputs=[
            _score_out,
            _verdict_out,
            guidelines_output,
            gauge_plot,
            summary_output,
            explanation_output,
        ],
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )

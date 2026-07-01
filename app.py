"""
AkashSetu — TESS Exoplanet Detection Studio
=============================================
Streamlit front-end for the Exo-Planet-AkashSetu pipeline (v4/v5).

Run with:   streamlit run app.py
"""
import io
import json
import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import llm
import pipeline as pl

APP_DIR = Path(__file__).parent
MODEL_PATH = APP_DIR / "model" / "tess_exoplanet_model_v4.joblib"

st.set_page_config(page_title="AkashSetu — TESS Exoplanet Detector",
                    page_icon="🪐", layout="wide")

# ──────────────────────────────────────────────────────────────────────────
# Cached model load
# ──────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading trained model...")
def get_model():
    artifact = pl.load_model(MODEL_PATH)
    return artifact


def run_inference(time, flux, artifact):
    """Full pipeline: features -> impute -> predict -> classify -> confidence."""
    feats = pl.extract_features(time, flux)
    if feats is None:
        return None, None

    feature_columns = artifact["feature_columns"]
    row = {c: feats.get(c, np.nan) for c in feature_columns}
    X = pd.DataFrame([row])[feature_columns].replace([np.inf, -np.inf], np.nan)

    X_imp = artifact["imputer"].transform(X)
    score = float(artifact["model"].predict_proba(X_imp)[0, 1])
    threshold = float(artifact["optimal_threshold"])

    signal_class = pl.categorise(score, feats, threshold)
    conf = pl.compute_confidence(score, feats.get("bls_transit_snr", np.nan),
                                  feats.get("phase_folded_snr", np.nan))

    bls = {k: feats.get(k) for k in
           ("bls_period", "bls_epoch", "bls_duration", "bls_depth", "bls_power")}
    transit_params = pl.estimate_transit_params(time, flux, bls)

    result = {
        "predicted_label": "Planet Candidate" if score >= threshold else "Non-Planet",
        "signal_class": signal_class,
        "exoplanet_score": round(score, 4),
        "decision_threshold": round(threshold, 4),
        "confidence_level": conf["confidence_level"],
        "composite_confidence": conf["composite_confidence"],
        "bls_period_days": round(feats["bls_period"], 4) if np.isfinite(feats.get("bls_period", np.nan)) else None,
        "bls_power": round(feats["bls_power"], 4) if np.isfinite(feats.get("bls_power", np.nan)) else None,
        "bls_transit_snr": round(feats["bls_transit_snr"], 2) if np.isfinite(feats.get("bls_transit_snr", np.nan)) else None,
        "phase_folded_snr": round(feats["phase_folded_snr"], 2) if np.isfinite(feats.get("phase_folded_snr", np.nan)) else None,
        "transit_depth_ppm": round(feats["transit_depth_ppm"], 1) if np.isfinite(feats.get("transit_depth_ppm", np.nan)) else None,
        "transit_duration_hours": round(transit_params["duration_hours"], 3) if np.isfinite(transit_params.get("duration_hours", np.nan)) else None,
        "vshape_metric": round(feats["vshape_metric"], 3) if np.isfinite(feats.get("vshape_metric", np.nan)) else None,
        "secondary_to_primary_ratio": round(feats["sec_to_primary_ratio"], 3) if np.isfinite(feats.get("sec_to_primary_ratio", np.nan)) else None,
        "odd_even_depth_ratio": round(feats["odd_even_depth_ratio"], 3) if np.isfinite(feats.get("odd_even_depth_ratio", np.nan)) else None,
        "blend_contamination_proxy": round(feats["blend_contamination_proxy"], 3) if np.isfinite(feats.get("blend_contamination_proxy", np.nan)) else None,
    }
    return result, feats


def top_feature_importance(artifact, n=15):
    try:
        est = artifact["model"]
        while hasattr(est, "ensemble"):
            est = est.ensemble
        # SoftVotingEnsemble.estimators = [xgb_model, rf_model]
        xgb_est = est.estimators[0]
        if hasattr(xgb_est, "feature_importances_"):
            s = pd.Series(xgb_est.feature_importances_, index=artifact["feature_columns"])
            return s.sort_values(ascending=False).head(n)
    except Exception:
        pass
    return None


# ──────────────────────────────────────────────────────────────────────────
# Plot helpers (Plotly, interactive)
# ──────────────────────────────────────────────────────────────────────────
def plot_light_curve(time, flux, feats):
    t_flat, f_flat = pl.flatten(time, flux)
    fig = make_subplots(
        rows=2, cols=2,
        specs=[[{"colspan": 2}, None], [{}, {}]],
        subplot_titles=("Detrended Light Curve", "Phase-Folded (BLS period)", "BLS Periodogram"),
        vertical_spacing=0.14, horizontal_spacing=0.08,
    )

    fig.add_trace(go.Scattergl(x=t_flat, y=f_flat, mode="markers",
                                marker=dict(size=3, opacity=0.5, color="#4C78A8"),
                                name="flux"), row=1, col=1)
    fig.add_hline(y=1.0, line=dict(color="grey", width=1, dash="dot"), row=1, col=1)

    P, ep, dur = feats.get("bls_period"), feats.get("bls_epoch"), feats.get("bls_duration")
    if all(v is not None and np.isfinite(v) for v in (P, ep, dur)) and P > 0:
        for n in range(int((t_flat.max() - t_flat.min()) / P) + 1):
            tc = ep + n * P
            if t_flat.min() <= tc <= t_flat.max():
                fig.add_vrect(x0=tc - dur / 2, x1=tc + dur / 2, fillcolor="red",
                               opacity=0.12, line_width=0, row=1, col=1)

        phase = ((t_flat - ep + 0.5 * P) % P) / P - 0.5
        order = np.argsort(phase)
        fig.add_trace(go.Scattergl(x=phase[order], y=f_flat[order], mode="markers",
                                    marker=dict(size=3, opacity=0.4, color="#F58518"),
                                    name="phase-folded"), row=2, col=1)
        fig.add_vrect(x0=-dur / P / 2, x1=dur / P / 2, fillcolor="red",
                       opacity=0.12, line_width=0, row=2, col=1)
        fig.add_hline(y=1.0, line=dict(color="grey", width=1, dash="dot"), row=2, col=1)

    # BLS periodogram (recomputed cheaply for plotting)
    try:
        span = float(np.nanmax(t_flat) - np.nanmin(t_flat))
        periods_plot = np.linspace(0.5, min(20.0, span / 2.0), 300)
        durations_plot = np.array([0.05, 0.1, 0.2])
        durations_plot = durations_plot[durations_plot < 0.25]
        from astropy.timeseries import BoxLeastSquares
        y_bls = f_flat - np.nanmedian(f_flat)
        bls_model = BoxLeastSquares(t_flat - t_flat.min(), y_bls)
        bls_res = bls_model.power(periods_plot, durations_plot, objective="snr")
        fig.add_trace(go.Scatter(x=bls_res.period, y=bls_res.power, mode="lines",
                                  line=dict(color="#54A24B"), name="BLS power"), row=2, col=2)
        if P is not None and np.isfinite(P):
            fig.add_vline(x=P, line=dict(color="red", width=1.5, dash="dash"), row=2, col=2)
    except Exception:
        pass

    fig.update_xaxes(title_text="Time (BTJD)", row=1, col=1)
    fig.update_yaxes(title_text="Norm. Flux", row=1, col=1)
    fig.update_xaxes(title_text="Orbital phase", row=2, col=1)
    fig.update_yaxes(title_text="Norm. Flux", row=2, col=1)
    fig.update_xaxes(title_text="Period (days)", row=2, col=2)
    fig.update_yaxes(title_text="BLS power", row=2, col=2)
    fig.update_layout(height=650, showlegend=False, margin=dict(t=60, b=20))
    return fig


def plot_score_gauge(score, threshold):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        delta={"reference": threshold, "increasing": {"color": "#2E7D32"}, "decreasing": {"color": "#C62828"}},
        title={"text": "Exoplanet Score"},
        gauge={
            "axis": {"range": [0, 1]},
            "bar": {"color": "#4C78A8"},
            "steps": [
                {"range": [0, threshold], "color": "#FDE0DC"},
                {"range": [threshold, 1], "color": "#DCEDC8"},
            ],
            "threshold": {"line": {"color": "black", "width": 3},
                           "thickness": 0.85, "value": threshold},
        },
    ))
    fig.update_layout(height=280, margin=dict(t=40, b=10, l=30, r=30))
    return fig


def plot_feature_bar(importances: pd.Series):
    fig = go.Figure(go.Bar(
        x=importances.values[::-1], y=importances.index[::-1],
        orientation="h", marker_color="#4C78A8",
    ))
    fig.update_layout(height=420, margin=dict(t=20, b=20, l=10, r=10),
                       xaxis_title="XGBoost importance")
    return fig


def plot_class_snr(feats, score, threshold):
    fig = go.Figure()
    snr = feats.get("bls_transit_snr", np.nan)
    fig.add_trace(go.Scatter(x=[snr], y=[score], mode="markers",
                              marker=dict(size=16, color="#F58518", line=dict(width=1, color="black")),
                              name="this target"))
    fig.add_hline(y=threshold, line=dict(color="black", dash="dash"))
    fig.add_vline(x=5.0, line=dict(color="grey", dash="dot"))
    fig.update_layout(height=320, xaxis_title="BLS Transit SNR (σ)", yaxis_title="Exoplanet score",
                       margin=dict(t=20, b=20, l=20, r=20))
    fig.update_yaxes(range=[0, 1])
    return fig


# ──────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────
st.sidebar.title("🪐 AkashSetu - ExoScan-AI")
st.sidebar.caption("AI-enabled exoplanet detection from TESS light curves")

with st.sidebar.expander("ℹ️ About this app", expanded=False):
    st.markdown(
        "This app runs the **Exo-Planet-AkashSetu v4** pipeline "
        "(Bharatiya Antariksh Hackathon 2026, Challenge 7) end-to-end:\n\n"
        "1. Load a TESS light curve (FITS or CSV)\n"
        "2. Detrend + Box-Least-Squares transit search\n"
        "3. Extract 60 signal/statistical features\n"
        "4. Score with a calibrated XGBoost + Random-Forest ensemble\n"
        "5. Classify Transit / Eclipsing Binary / Blend / Other\n"
        "6. Explain the result with an LLM (Groq)"
    )

st.sidebar.subheader("🔑 Groq API (for LLM reasoning)")
has_env_key = bool(os.environ.get("GROQ_API_KEY"))
placeholder_text = "Using key from server environment" if has_env_key else "gsk_..."
groq_api_key = st.sidebar.text_input(
    "Groq API key",
    value="",
    type="password",
    placeholder=placeholder_text,
    help="Uses the OpenAI-compatible Groq endpoint. If left blank, the app will use the key from the server environment variable."
)
groq_model = st.sidebar.selectbox(
    "Groq model",
    ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"],
    index=0,
)

st.sidebar.divider()
st.sidebar.subheader("📥 Data source")
source_mode = st.sidebar.radio(
    "Choose input",
    ["Upload FITS/CSV light curve", "Use bundled example candidates", "Generate synthetic demo curve"],
    index=0,
)

# ──────────────────────────────────────────────────────────────────────────
# Load model
# ──────────────────────────────────────────────────────────────────────────
try:
    artifact = get_model()
    model_ok = True
except Exception as exc:
    model_ok = False
    st.error(f"Could not load the trained model at `{MODEL_PATH}`.\n\n{exc}")

@st.cache_data
def get_sample_inputs_zip():
    sample_dir = APP_DIR / "public" / "sample-input"
    if not sample_dir.exists():
        return None
    files = [f for f in sample_dir.iterdir() if f.is_file()]
    if not files:
        return None
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in files:
            zip_file.write(file_path, file_path.name)
    return zip_buffer.getvalue()


st.title("TESS Exoplanet Detection Studio")
st.caption(
    f"Model: calibrated XGBoost + Random Forest soft-vote ensemble · "
    f"{len(artifact['feature_columns']) if model_ok else '?'} features · "
    f"decision threshold = {artifact['optimal_threshold']:.3f}" if model_ok else ""
)

zip_data = get_sample_inputs_zip()
if zip_data:
    st.download_button(
        label="📥 Download All Sample Inputs (ZIP)",
        data=zip_data,
        file_name="sample_inputs.zip",
        mime="application/zip",
        help="Download a ZIP archive containing all sample inputs (FITS files) from public/sample-input."
    )


# ──────────────────────────────────────────────────────────────────────────
# Acquire time/flux array based on chosen source
# ──────────────────────────────────────────────────────────────────────────
time_arr = flux_arr = None
curve_label = None

if source_mode == "Upload FITS/CSV light curve":
    st.subheader("1. Upload a light curve")
    up = st.file_uploader(
        "TESS light curve file (.fits, .fits.gz, .csv, .tsv)",
        type=["fits", "fit", "gz", "csv", "tsv"],
    )
    if up is not None:
        suffix = "".join(Path(up.name).suffixes)
        tmp_path = APP_DIR / f"_uploaded_{up.name}"
        tmp_path.write_bytes(up.getvalue())
        try:
            if any(s in suffix.lower() for s in (".fits", ".fit")):
                curve = pl.read_fits_lc(tmp_path)
            else:
                curve = pl.read_csv_lc(tmp_path)
            if curve is None or len(curve["time"]) < 50:
                st.error("Couldn't find recognizable time/flux columns, or too few points (need ≥ 50).")
            else:
                time_arr, flux_arr = curve["time"], curve["flux"]
                curve_label = f"TIC {curve.get('tic_id') or '?'} — {up.name}"
                st.success(f"Loaded {len(time_arr)} points. TIC ID: {curve.get('tic_id') or 'unknown'}")
        finally:
            tmp_path.unlink(missing_ok=True)
    st.caption(
        "Expected columns: a time column (`time`/`btjd`/`bjd`) and a flux column "
        "(`pdcsap_flux`/`sap_flux`/`flux`, etc.) — standard SPOC FITS or a plain CSV both work."
    )

elif source_mode == "Use bundled example candidates":
    st.subheader("1. Pick a bundled example")
    outputs_csv = APP_DIR / "model" / "labels_reference.csv"
    st.caption(
        "No raw light-curve FITS files ship with this app (only labels + a pretrained model). "
        "Use **Upload** for a real light curve, or try the **synthetic demo** to see the full "
        "pipeline run end-to-end."
    )
    if outputs_csv.exists():
        df = pd.read_csv(outputs_csv)
        st.dataframe(df.head(20), width="stretch", height=250)

else:
    st.subheader("1. Generate a synthetic demo curve")
    col1, col2 = st.columns(2)
    with col1:
        has_planet = st.selectbox("Simulate", ["Transit-like signal", "Non-planet (EB / quiet / spotted star)"]) \
            == "Transit-like signal"
    with col2:
        seed = st.number_input("Random seed", min_value=0, max_value=99999, value=42, step=1)
    if st.button("🎲 Generate curve", type="primary"):
        t, f, meta = pl.simulate_lc(has_planet, n=1800, seed=int(seed))
        st.session_state["synthetic_curve"] = (t, f, meta)
    if "synthetic_curve" in st.session_state:
        time_arr, flux_arr, meta = st.session_state["synthetic_curve"]
        curve_label = f"Synthetic demo ({meta.get('kind', 'unknown')})"
        st.info(f"Synthetic curve ready — ground truth: `{meta}`")

# ──────────────────────────────────────────────────────────────────────────
# Run pipeline + show results
# ──────────────────────────────────────────────────────────────────────────
if model_ok and time_arr is not None and flux_arr is not None:
    st.divider()
    st.subheader(f"2. Pipeline result — {curve_label}")

    with st.spinner("Detrending, running BLS search, extracting features, scoring..."):
        result, feats = run_inference(time_arr, flux_arr, artifact)

    if result is None:
        st.error("Feature extraction failed — the light curve may be too short or too noisy "
                  "(need at least 50 valid points).")
    else:
        st.session_state["last_result"] = result
        st.session_state["last_feats"] = feats

        badge_color = {"Transit": "green", "EclipsingBinary": "orange",
                        "Blend": "violet", "Other": "grey"}.get(result["signal_class"], "grey")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prediction", result["predicted_label"])
        c2.metric("Signal class", result["signal_class"])
        c3.metric("Score", f"{result['exoplanet_score']:.3f}", f"threshold {result['decision_threshold']:.2f}")
        c4.metric("Confidence", result["confidence_level"], f"{result['composite_confidence']:.2f} composite")

        st.markdown(f":{badge_color}[**{result['signal_class']}**] classification "
                    f"at a score of **{result['exoplanet_score']:.3f}** "
                    f"(decision threshold **{result['decision_threshold']:.3f}**).")

        # ── Visualizations ──────────────────────────────────────────────
        tab_curve, tab_score, tab_table, tab_features = st.tabs(
            ["📈 Light curve & BLS", "🎯 Score & confidence", "📋 Full result table", "🔬 Feature importance"]
        )

        with tab_curve:
            st.plotly_chart(plot_light_curve(time_arr, flux_arr, feats), width="stretch")

        with tab_score:
            g1, g2 = st.columns([1, 1])
            with g1:
                st.plotly_chart(plot_score_gauge(result["exoplanet_score"], result["decision_threshold"]),
                                 width="stretch")
            with g2:
                st.plotly_chart(plot_class_snr(feats, result["exoplanet_score"], result["decision_threshold"]),
                                 width="stretch")

        with tab_table:
            rows = [{"Metric": k, "Value": str(v) if v is not None else ""} for k, v in result.items()]
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            st.download_button("⬇️ Download result as JSON",
                                data=json.dumps(result, indent=2),
                                file_name="akashsetu_result.json", mime="application/json")

        with tab_features:
            imp = top_feature_importance(artifact)
            if imp is not None:
                st.plotly_chart(plot_feature_bar(imp), width="stretch")
                st.caption("Global XGBoost feature importances from the trained ensemble "
                           "(not specific to this single prediction).")
            else:
                st.info("Feature importances unavailable for this model artifact.")

        # ── LLM reasoning ──────────────────────────────────────────────
        st.divider()
        st.subheader("3. Ask the AI to reason about this result")

        has_usable_key = bool(groq_api_key) or has_env_key
        if not has_usable_key:
            st.warning("Enter a Groq API key in the sidebar to enable AI explanations.")
        else:
            colA, colB = st.columns([1, 3])
            with colA:
                explain_clicked = st.button("🧠 Explain this result", type="primary", width="stretch")

            if explain_clicked:
                with st.spinner("Reasoning about the result..."):
                    try:
                        explanation = llm.explain_result(groq_api_key, result, model=groq_model)
                        st.session_state["explanation"] = explanation
                    except Exception as exc:
                        st.error(f"Groq request failed: {exc}")

            if "explanation" in st.session_state:
                st.markdown(st.session_state["explanation"])

            st.markdown("**Ask a follow-up question about this result:**")
            if "chat_history" not in st.session_state:
                st.session_state["chat_history"] = []

            for msg in st.session_state["chat_history"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            question = st.chat_input("e.g. Why wasn't this classified as an eclipsing binary?")
            if question:
                st.session_state["chat_history"].append({"role": "user", "content": question})
                with st.chat_message("user"):
                    st.markdown(question)
                with st.chat_message("assistant"):
                    with st.spinner("Thinking..."):
                        try:
                            answer = llm.chat_about_result(
                                groq_api_key, result, st.session_state["chat_history"][:-1],
                                question, model=groq_model,
                            )
                        except Exception as exc:
                            answer = f"Groq request failed: {exc}"
                        st.markdown(answer)
                st.session_state["chat_history"].append({"role": "assistant", "content": answer})

elif model_ok:
    st.info("⬅️ Choose a data source in the sidebar to run the pipeline.")

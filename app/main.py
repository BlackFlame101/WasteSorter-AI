"""Streamlit interface for local calibrated waste classification."""
from base64 import b64encode
from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path
import json
import sys

# Streamlit can execute this file directly from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from PIL import Image
import streamlit as st
import streamlit.components.v1 as components
import torch

from app.camera import Camera, OBJECT_WINDOW
from app.dashboard import dashboard, final_evaluation
from app.services import (REPORTS, EXPLAINABLE, artifact_identity, catalog, load_engine,
                          selected_key, upload_image)
from src.manifest_dataset import CLASS_NAMES

st.set_page_config(page_title="WasteSorter AI", page_icon="♻️", layout="wide")
st.markdown("""
<style>
[data-testid="stMainBlockContainer"] {max-width: 1160px; padding-top: 2.4rem;}
h1, h2, h3 {letter-spacing: -.035em;}
[data-testid="stCaptionContainer"] {line-height: 1.5;}
[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(max_entries=5, show_spinner="Loading verified local model…")
def cached_engine(key, device, identity):
    return load_engine(key, device)


def engine(key, device):
    return cached_engine(key, device, artifact_identity(key))


def show_image(source, description):
    """Embed bounded previews so reruns cannot invalidate their media URLs."""
    if isinstance(source, (str, Path)):
        with Image.open(source) as original:
            image = original.convert("RGB")
    else:
        image = source.convert("RGB") if isinstance(source, Image.Image) else Image.fromarray(source)
    image.thumbnail((1200, 1000))
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=88)
        encoded = b64encode(buffer.getvalue()).decode("ascii")
    st.markdown(f'<img src="data:image/jpeg;base64,{encoded}" alt="{escape(description)}" '
                'style="display:block;width:100%;height:auto;border-radius:.5rem">', unsafe_allow_html=True)


def probability_panel(result):
    values = result["calibrated_probabilities"]
    st.metric(result["predicted_class"].title(), f"{result['confidence']:.2%}",
              help="Calibrated confidence" if values is not None else "Uncalibrated confidence")
    if result["accepted"] is True:
        st.success("Accepted by the confidence threshold. Check the material before sorting.")
    elif result["accepted"] is False:
        st.warning("Uncertain or potentially unsupported.")
    else:
        st.caption("Uncalibrated confidence · no rejection policy")
    st.bar_chart(pd.DataFrame({"Probability": values if values is not None else result["raw_probabilities"]},
                              index=[name.title() for name in CLASS_NAMES]), horizontal=True)
    times = result["timing_ms"]
    st.caption(f"Decode {times.get('decode', 0):.1f} ms · P2 + transfer {times['preprocessing']:.1f} ms · "
               f"Inference {times['inference']:.1f} ms · Core {times['end_to_end']:.1f} ms · "
               f"Application {times.get('application', times['end_to_end']):.1f} ms")


def classify_page(models, default, device):
    st.header("Classify an image")
    left, right = st.columns([1, 1], gap="large")
    with left:
        upload = st.file_uploader("Upload a waste photograph", type=("jpg", "jpeg", "png"),
                                  help="Up to 10 MiB and 12 megapixels.")
    if upload is None:
        right.info("Upload a photograph to see the predicted material, confidence, and timing.")
        return
    contents = upload.getvalue()
    try:
        image = upload_image(contents)
    except ValueError as error:
        left.error(str(error))
        return
    with left:
        show_image(image, "Original image")
        st.caption("Original image")
    format_model = lambda key: models[key]["label"]
    with right:
        key = st.selectbox("Model", list(models), index=list(models).index(default), format_func=format_model)
    with left:
        compare = st.checkbox("Compare a second model")
        other = None
        if compare:
            other = st.selectbox("Comparison model", [name for name in models if name != key],
                                 format_func=format_model)
    with right:
        explainable = models[key]["model"] in EXPLAINABLE
        explain = st.checkbox("Explain prediction", disabled=not explainable, key=f"explain-{key}")
        if not explainable:
            st.caption("Grad-CAM is available for WasteCNN and MobileNetV3-Large.")
        target = None
        if explain:
            chosen = st.selectbox("Explain class", ["Predicted class", *[name.title() for name in CLASS_NAMES]])
            target = None if chosen == "Predicted class" else CLASS_NAMES.index(chosen.lower())
        if st.button("Classify", type="primary"):
            try:
                keys = [key] if other is None else [key, other]
                results = {}
                for candidate in keys:
                    _, result = engine(candidate, device).upload(
                        contents, explain=explain and candidate == key, target=target)
                    results[candidate] = result
                st.session_state["classification"] = ((sha256(contents).hexdigest(), key, other, device, explain, target), results)
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                st.session_state.pop("classification", None)
                st.error(f"Classification unavailable. {error}")
    identity = (sha256(contents).hexdigest(), key, other, device, explain, target)
    stored = st.session_state.get("classification")
    if stored is None or stored[0] != identity:
        return
    results = stored[1]
    panels = [right] if len(results) == 1 else st.columns(2, gap="large")
    for (candidate, result), panel in zip(results.items(), panels, strict=True):
        with panel:
            if len(results) > 1:
                st.subheader(format_model(candidate))
            probability_panel(result)
            info = models[candidate]
            with st.expander("Model and validation details"):
                st.write(f"{info['complexity']['total_parameters']:,} parameters · "
                         f"{info['complexity']['macs'] / 1e6:.1f}M MACs · "
                         f"{info['weights_bytes'] / 2**20:.2f} MiB weights")
                st.write(f"RealWaste macro F1 · three-seed validation mean {info['accuracy']['realwaste']['mean']:.2%}.")
    if "gradcam" in results[key]:
        details = results[key]["gradcam"]
        st.subheader("Grad-CAM")
        view = st.radio("Explanation view", ("Overlay", "Heatmap", "Original"), horizontal=True)
        show_image({"Overlay": details["overlay"], "Heatmap": details["heatmap"], "Original": image}[view],
                 f"Grad-CAM {view.lower()}")
        st.caption(f"Explained class: {CLASS_NAMES[details['target_class_index']].title()} · "
                   f"{details['latency_ms']:.1f} ms · {details['layer']}")
        if details["status"] != "ok":
            st.warning(f"Heatmap unavailable ({details['status']}).")
        st.caption("The heatmap highlights regions associated with the class score. It cannot establish correctness.")


def live_page(default, device):
    st.header("Live camera")
    st.caption("Show one item at a time. A high score does not confirm that waste is present.")
    existing = st.session_state.get("camera")
    if existing is not None and st.session_state.get("camera_device") != device:
        existing.stop()
        st.session_state.pop("camera", None)
        existing = None
    left, middle, right = st.columns([1, 1, 2])
    index = left.number_input("Camera index", 0, 10, 0)
    smoothing = right.checkbox("Stabilize live predictions", value=True)
    active = existing is not None and existing.poll()[2]
    guided = right.checkbox("Classify inside guide", value=True, disabled=active,
                            help="Keep the whole item inside the box and move people and clutter outside it.")
    if middle.button("Start camera", type="primary", disabled=active):
        try:
            existing = Camera(index, engine(default, device), preview=True, guided=guided)
            existing.start()
            st.session_state["camera"] = existing
            st.session_state["camera_device"] = device
            st.rerun()
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            st.error(f"Camera start unavailable. {error}")
    if middle.button("Stop camera", disabled=not active):
        existing.stop()
        st.session_state.pop("camera", None)
        st.rerun()
    if existing is not None and active:
        with st.container():
            left, top, right_edge, bottom = OBJECT_WINDOW
            guide = (f'<div aria-hidden="true" style="position:absolute;inset:{top}% {100-right_edge}% '
                     f'{100-bottom}% {left}%;border:2px solid white;box-shadow:0 0 0 1px black;'
                     'pointer-events:none"></div>') if existing.guided else ""
            components.html(f"""
                <body style="margin:0;font:16px system-ui">
                <div style="background:#202936;color:#f6f8fc;padding:12px 16px;border-radius:.5rem;margin-bottom:10px">
                  <button id="toggle" type="button" style="background:#f6f8fc;color:#202936;border:0;
                    border-radius:.3rem;padding:.4rem .65rem;font:inherit;cursor:pointer">Show predictions</button>
                  <div id="prediction" role="status" style="font-weight:600;margin-top:.4rem">Frame one item, then show predictions.</div>
                  <div id="stats" style="color:#d6dfed;margin-top:.3rem"></div>
                </div>
                <div style="position:relative;width:min(100%, 600px);margin:auto">
                  <img id="preview" alt="Live camera preview"
                       style="display:block;width:100%;aspect-ratio:4/3;border-radius:.5rem">
                  {guide}
                </div>
                <script>
                  let preview = document.getElementById("preview");
                  const endpoint = {json.dumps(existing.preview_url)};
                  let counter = 0;
                  function update() {{
                    const frame = new Image();
                    frame.onload = () => {{
                      frame.alt = preview.alt;
                      frame.style.cssText = preview.style.cssText;
                      preview.replaceWith(frame);
                      preview = frame;
                      setTimeout(update, 33);
                    }};
                    frame.onerror = () => setTimeout(update, 200);
                    frame.src = endpoint + "?frame=" + ++counter;
                  }}
                  update();
                  const prediction = document.getElementById("prediction");
                  const stats = document.getElementById("stats");
                  const toggle = document.getElementById("toggle");
                  let showPredictions = false;
                  toggle.onclick = () => {{
                    showPredictions = !showPredictions;
                    toggle.textContent = showPredictions ? "Hide predictions" : "Show predictions";
                    prediction.textContent = showPredictions ? "Waiting for a fresh prediction…" :
                      "Frame one item, then show predictions.";
                  }};
                  const smoothing = {json.dumps(smoothing)};
                  const capitalize = label => label[0].toUpperCase() + label.slice(1);
                  async function updateStatus() {{
                    try {{
                      const response = await fetch(endpoint + "/status", {{cache:"no-store", signal:AbortSignal.timeout(1500)}});
                      if (!response.ok) throw new Error();
                      const p = await response.json();
                      prediction.textContent = p.error || (!p.running ? "Camera stopped." :
                        !showPredictions ? "Frame one item, then show predictions." :
                        p.age_ms === undefined ? "Waiting for the first prediction…" :
                        p.age_ms > 750 ? "Waiting for a fresh prediction…" :
                        smoothing && p.mixed ? "Uncertain · recent frames disagree or are still settling" :
                        smoothing ? capitalize(p.smooth_label) + " · " + (p.smooth * 100).toFixed(1) + "% averaged" :
                        capitalize(p.label) + " · " + (p.confidence * 100).toFixed(1) + "%");
                      const average = showPredictions && smoothing && p.age_ms <= 750 ?
                        " · Latest frame: " + capitalize(p.label) + " " + (p.confidence * 100).toFixed(1) + "%" : "";
                      const warning = showPredictions && p.age_ms <= 750 && p.accepted === false ?
                        " · Latest frame below confidence threshold" : "";
                      stats.textContent = p.latency === undefined ? "" :
                        p.camera_fps.toFixed(1) + " camera FPS · " + p.fps.toFixed(1) +
                        " predictions/s · " + p.latency.toFixed(1) + " ms classification · " +
                        p.age_ms.toFixed(0) + " ms frame age · " + p.backend + " · " +
                        (p.stability * 100).toFixed(0) + "% recent stability" + average + warning;
                    }} catch {{
                      prediction.textContent = "Camera connection unavailable.";
                      stats.textContent = "";
                    }}
                    setTimeout(updateStatus, 200);
                  }}
                  updateStatus();
                </script>
                </body>
                """, height=590)
    elif existing is not None:
        _, error, _ = existing.poll()
        if error:
            st.error(error)
    else:
        st.info("Select a camera and start capture.")


def table(rows):
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def experiments_page():
    st.header("Experiments")
    st.caption("Development results and independent test results are listed separately.")
    data = dashboard()
    sections = st.tabs(["Data & training", "Architectures & adaptation", "Latency & selection", "Calibration", "Independent test"])
    with sections[0]:
        st.subheader("Dataset distributions")
        table(data["distribution"])
        table(data["splits"])
        st.subheader("Preprocessing and loss")
        left, right = st.columns(2)
        with left:
            table(data["preprocessing"])
        with right:
            table(data["loss"])
    with sections[1]:
        st.subheader("Original architectures")
        table(data["original"])
        st.subheader("Domain adaptation")
        table(data["adaptation"])
        show_image(REPORTS / "phase7/sample-efficiency.png", "Adaptation sample efficiency")
    with sections[2]:
        st.subheader("CPU and CUDA end-to-end latency")
        table(data["benchmark"])
        show_image(REPORTS / "phase9/pareto-frontier.png", "Deployment Pareto frontier")
        trace = data["trace"]
        short = ", ".join(data["catalog"][key]["label"] for key in trace["accuracy_shortlist_by_latency"])
        st.write(f"V3 shortlisted {short}. A candidate needed primary p95 ≤ {trace['primary_limit_ms']} ms. "
                 f"The lower latency and 5% storage-tiebreak window selected "
                 f"{data['catalog'][trace['selected']]['label']}.")
        manifest = data["deployment"]
        st.write(f"RealWaste macro F1 · deployed seed 42: {manifest['seed_42_validation_metrics']['realwaste']['macro_f1']:.2%} · "
                 f"three-seed mean: {manifest['three_seed_validation_macro_f1']['realwaste']['mean']:.2%}.")
    with sections[3]:
        st.subheader("Supported calibration and unknown rejection")
        table(data["calibration"])
        st.write(f"Frozen {data['policy']['configuration']} policy rejected {data['pooled']['unknown_rejection']:.2%} "
                 "of pooled unknown validation examples. The target was 30%.")
        show_image(REPORTS / "phase10/deployment-reliability.png", "Deployment reliability diagrams")
        show_image(REPORTS / "phase10/deployment-confidence-coverage.png", "Deployment confidence distributions and coverage-risk")

    with sections[4]:
        st.subheader("Independent final evaluation")
        for stem in ("public", "personal"):
            st.write(stem.title())
            results = final_evaluation(stem)
            if results is None:
                st.caption("Evaluation pending.")
            else:
                table(results)
                show_image(REPORTS / f"phase12/{stem}-diagnostics.png", f"{stem.title()} final-test diagnostics")


def about_page():
    st.header("About WasteSorter AI")
    st.write("WasteSorter classifies one dominant item as cardboard, glass, metal, paper, or plastic. "
             "It uses frozen 224 × 224 P2 preprocessing and runs inference on this machine.")
    st.subheader("Interpreting results")
    data = dashboard()
    st.write(f"The frozen confidence policy rejected {data['pooled']['unknown_rejection']:.2%} of pooled unknown "
             "validation photos. Unsupported materials can receive high-confidence labels. Treat uncertain results "
             "as a request for manual review and verify accepted predictions.")
    st.write("The camera classifies the whole frame. Grad-CAM highlights regions associated with a class score. "
             "Neither identifies individual objects or certifies a prediction.")
    st.caption("Development validation results describe these datasets and checkpoints. Independent evaluation is in the Experiments tab when verified.")


st.title("WasteSorter AI")
st.caption("Local waste classification and experiment results")
pages = ("Classify", "Live camera", "Experiments", "About")
page = st.radio("Workspace", pages, horizontal=True, label_visibility="collapsed")
if page != "Live camera" and "camera" in st.session_state:
    st.session_state.pop("camera").stop()
try:
    if page in ("Classify", "Live camera"):
        device = st.selectbox("Inference device", ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"],
                              format_func=lambda name: "CPU · local" if name == "cpu" else "CUDA · local")
        default = selected_key()
        if page == "Classify":
            classify_page(catalog(), default, device)
        else:
            live_page(default, device)
    elif page == "Experiments":
        experiments_page()
    else:
        about_page()
except (OSError, ValueError, RuntimeError, KeyError) as error:
    st.error(f"Local application data unavailable. {error}")

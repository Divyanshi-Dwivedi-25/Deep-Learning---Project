"""HCNM research dashboard. Start with: streamlit run app.py"""
from __future__ import annotations

import io
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, UnidentifiedImageError

from utils import (
    DATA_ROOT, FEATURE_FILE, device_name, dataset_inventory, load_class_names,
    load_features, load_vit, predict_image,
)

st.set_page_config(page_title="HCNM Research Console", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { color-scheme: dark; }
.stApp { background:radial-gradient(ellipse at 78% -12%,#e8edff 0,#f7f8fd 44%,#f3f6fb 100%); color:#17233d; font-family:Manrope,sans-serif; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#f3f5fc,#edf1fa); border-right:1px solid #dce3f1; }
[data-testid="stSidebar"] * { color:#263654; }
.hero { padding:28px 34px; border:1px solid #d8e2f4; border-radius:20px; background:linear-gradient(115deg,#e6edff,#f0eaff); margin-bottom:22px; box-shadow:0 10px 30px rgba(56,78,130,.06); }
.eyebrow { color:#536fca; text-transform:uppercase; letter-spacing:.16em; font:600 11px 'DM Mono',monospace; }
.hero h1 { font-size:clamp(30px,4vw,48px); letter-spacing:-.045em; margin:10px 0 8px; color:#17233d; }
.hero p { color:#586984; font-size:15px; max-width:850px; margin:0; line-height:1.7; }
.metric { border:1px solid #dce3f0; border-radius:16px; padding:18px 20px; background:linear-gradient(145deg,#fff,#f9faff); min-height:106px; box-shadow:0 8px 24px rgba(36,56,96,.045); }
.metric label { color:#64728a; font-size:12px; display:block; letter-spacing:.06em; text-transform:uppercase; }
.metric strong { display:block; color:#182744; font-size:26px; margin-top:9px; letter-spacing:-.03em; }
.metric small { color:#75839a; }
.section-card { border:1px solid #dce3f0; border-radius:16px; padding:20px 22px; background:rgba(255,255,255,.9); margin:8px 0 16px; box-shadow:0 8px 24px rgba(36,56,96,.04); }
.muted { color:#62718a; }
div.stButton>button[kind="primary"] { background:linear-gradient(95deg,#5076e8,#8060d4); color:white; border:0; border-radius:10px; font-weight:700; }
code, .mono { font-family:'DM Mono',monospace; }
</style>
""", unsafe_allow_html=True)

PAGES = ["⌂  Overview", "◉  Classify image", "⌘  Architecture", "▦  Model visualization", "▤  Dataset explorer", "↗  Performance"]
with st.sidebar:
    st.markdown("<div class='eyebrow'>HCNM / RESEARCH CONSOLE</div>", unsafe_allow_html=True)
    st.markdown("## 🧠 HCNM")
    page = st.radio("Workspace", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption(f"Runtime · {device_name().upper()}")
    st.caption("UIUC-Sports · ViT-B/16 + neural fields")

@st.cache_data(show_spinner=False)
def cached_data():
    return load_features()

@st.cache_resource(show_spinner="Loading the frozen ViT-B/16 and fitting HCNM support prototypes…")
def runtime():
    return load_vit()

def hero(kicker, title, subtitle):
    st.markdown(f"<div class='hero'><div class='eyebrow'>{kicker}</div><h1>{title}</h1><p>{subtitle}</p></div>", unsafe_allow_html=True)

def metric(label, value, note=""):
    st.markdown(f"<div class='metric'><label>{label}</label><strong>{value}</strong><small>{note}</small></div>", unsafe_allow_html=True)

def get_last_prediction():
    item = st.session_state.get("prediction")
    if item is None:
        st.info("Run an image prediction first to populate this view with real intermediate outputs.")
    return item

class_names = load_class_names()
if not class_names:
    st.error(f"UIUC-Sports folder was not found at `{DATA_ROOT}`. Place its train/test folders beside app.py.")
    st.stop()

if page == PAGES[0]:
    hero("SMALL-SAMPLE VISUAL RECOGNITION", "HCNM research dashboard", "Frozen Vision Transformer features meet V4/IT neural-field interactions, with support-consistency weighting and an uncertainty indicator for few-shot UIUC-Sports classification.")
    data = cached_data()
    c = st.columns(4)
    for col, (label, value, note) in zip(c, [
        ("Sports categories", str(len(class_names)), "from ImageFolder class folders"),
        ("Training images", f"{len(data['y_train']):,}", "ViT feature archive"),
        ("Test images", f"{len(data['y_test']):,}", "original held-out split"),
        ("Feature width", str(data['X_train'].shape[1]), "ViT-B/16 embedding dimensions"),
    ]):
        with col: metric(label, value, note)
    st.markdown("### Model at a glance")
    left, right = st.columns([1.3, .7])
    with left:
        st.markdown("<div class='section-card'><div class='eyebrow'>INFERENCE PIPELINE</div><h3>ViT-B/16 → V4 → RPNs → scale adaptation → IT</h3><p class='muted'>ViT is frozen and emits 768-dimensional features. HCNM builds representative prototypes from a deterministic five-shot support episode, applies coupled V4/IT dynamics, and chooses a category from IT activations.</p></div>", unsafe_allow_html=True)
        st.markdown("**Implemented components**")
        st.write("1. Official torchvision ViT-B/16 inference transform and pretrained weights")
        st.write("2. Difference-of-Gaussians V4 lateral interactions with feedback")
        st.write("3. Visual-cluster Representative Point Neurons (RPNs)")
        st.write("4. Adaptive cognitive interaction scale")
        st.write("5. IT category prototypes with support-reliability weighted connections")
        st.write("6. Uncertainty indicator from field margin, support reliability, and prototype distance")
    with right:
        st.markdown("<div class='section-card'><div class='eyebrow'>REPOSITORY ARTIFACTS</div><p><b>Feature archive</b><br><span class='muted'>uiuc_vit_features.npz</span></p><p><b>Inference code</b><br><span class='muted'>hcnm_model_uiuc_final.py</span></p><p><b>Checkpoint</b><br><span class='muted'>No HCNM checkpoint found. Model state is fitted from support features.</span></p></div>", unsafe_allow_html=True)
    st.caption("No precomputed evaluation report is present. The Performance page can run and report an explicit held-out evaluation.")

elif page == PAGES[1]:
    hero("LIVE INFERENCE", "Classify a sports image", "Upload an image and run the repository's frozen ViT feature extractor followed by the HCNM neural-field classifier.")
    upload = st.file_uploader("Image file", type=["jpg", "jpeg", "png"], accept_multiple_files=False)
    image = None
    if upload:
        try:
            image = Image.open(io.BytesIO(upload.getvalue())).convert("RGB")
            st.image(image, caption=f"{upload.name} · {image.width} × {image.height}", use_container_width=True)
        except (UnidentifiedImageError, OSError, ValueError):
            st.error("This file could not be decoded as a valid JPG, JPEG, or PNG image.")
    if st.button("Run HCNM prediction", type="primary", disabled=image is None, use_container_width=True):
        try:
            model, transform, hcnm, device, _ = runtime()
            with st.spinner("Extracting ViT features and running V4/IT dynamics…"):
                result = predict_image(image, model, transform, hcnm, device)
            st.session_state.prediction = {**result, "image": image.copy(), "filename": upload.name}
        except Exception as exc:
            st.error(f"Inference could not start: {exc}")
            st.info("The pretrained ViT-B/16 weights must be available in the Torch cache. The project archive contains cached dataset features, not the ViT model weights.")
    item = st.session_state.get("prediction")
    if item:
        idx = item["label"]
        class_label = class_names[idx] if idx < len(class_names) else str(idx)
        st.markdown("### Prediction")
        cols = st.columns([1.2, .8, .9, .9])
        with cols[0]: metric("Predicted category", class_label, "HCNM IT-field decision")
        with cols[1]: metric("Execution time", f"{item['elapsed_ms']:.1f} ms", "ViT + neural-field inference")
        with cols[2]: metric("Uncertainty", f"{item['uncertainty']:.3f}", "uncalibrated indicator · higher means less reliable")
        with cols[3]: metric("Support reliability", f"{item['support_reliability']:.3f}", "estimated from five-shot consistency")
        st.markdown("#### Top 3 predictions · raw IT activations")
        top3 = item["order"][:3]
        df = pd.DataFrame({"Category": [class_names[i] for i in top3], "Activation": item["scores"][top3]})
        fig = px.bar(df, x="Activation", y="Category", orientation="h", color="Activation", color_continuous_scale=["#58657f", "#658cff", "#a177ff"])
        fig.update_layout(template="plotly_white", height=280, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", coloraxis_showscale=False, yaxis={"categoryorder":"total ascending"}, font={"color":"#263654"})
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Scores are HCNM neural-field activations, not probabilities. The uncertainty indicator is not calibrated. Accuracy for an individual upload cannot be measured without its ground-truth label; held-out Top-1/Top-3 accuracy is reported on the Performance page.")

elif page == PAGES[2]:
    hero("MODEL NOTES", "HCNM architecture", "The diagram follows the code path in hcnm_model_uiuc_final.py. Each stage shown below is present in that implementation.")
    nodes = ["Input sports image", "Frozen ViT-B/16\n768-D feature", "V4 neural field\nDoG interactions", "RPN selection\nvisual clustering", "Adaptive scale\nAlgorithm 2", "V4 ↔ IT dynamics\nEuler updates", "Reliability-weighted\nIT connections", "Category decision\nmax activation / fallback", "Uncertainty\nindicator"]
    fig = go.Figure()
    for i, node in enumerate(nodes):
        fig.add_trace(go.Scatter(x=[i], y=[0], mode="markers+text", text=[node], textposition="bottom center", marker={"size":58,"color":["#5476ed" if i in (0,7) else "#7a60ce" if i in (2,6) else "#253a68"],"line":{"color":"#93a8ff","width":1.5}}, hovertemplate=node.replace("\n","<br>")+"<extra></extra>", showlegend=False))
        if i < len(nodes)-1:
            fig.add_annotation(x=i+0.52,y=0,ax=i+0.12,ay=0,xref="x",yref="y",axref="x",ayref="y",text="",showarrow=True,arrowhead=3,arrowcolor="#8293ca")
    fig.update_layout(template="plotly_white",height=290,margin={"l":10,"r":10,"t":15,"b":105},xaxis={"visible":False,"range":[-.55,8.55]},yaxis={"visible":False,"range":[-.55,.7]},paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font={"color":"#263654"})
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
    desc = [
        ("Vision Transformer", "Pretrained ViT-B/16 with its classification head replaced by identity; the official inference transform is reused."),
        ("V4 neural field", "The implementation forms a cosine-distance graph over RPNs and the query, then applies a Difference-of-Gaussians interaction kernel."),
        ("Representative Point Neurons", "Training support features are normalized and clustered within each category; cluster centers become V4 representatives."),
        ("Adaptive cognitive scale", "The interaction bandwidth is expanded or narrowed based on whether zero, one, or multiple IT neurons activate."),
        ("Support reliability", "Median pairwise cosine dispersion among the few-shot examples estimates each class's support consistency. The resulting reliability weights that class's V4-to-IT connections."),
        ("IT neural field", "Class-centroid prototypes interact laterally and receive reliability-weighted feedforward input from category-linked V4 RPNs."),
        ("Final classification and uncertainty", "The HCNM decision rule is unchanged. A separate bounded indicator combines the IT margin (or prototype-distance margin), estimated support reliability, and nearest-prototype distance. It is not a calibrated probability."),
    ]
    for title, body in desc:
        with st.expander(title): st.write(body)
    st.info("The repository has no persisted fitted HCNM checkpoint. The dashboard fits the HCNM prototypes from the fixed seed-1000 five-shot episode used by the benchmark script.")

elif page == PAGES[3]:
    hero("ACTUAL MODEL OUTPUTS", "Model visualization", "Visualizations below are drawn from the latest real inference. Intermediate fields not exposed by the model are explicitly identified.")
    item = get_last_prediction()
    if item:
        left, right = st.columns(2)
        with left:
            st.markdown("#### Input image")
            st.image(item["image"], use_container_width=True)
        with right:
            st.markdown("#### ViT feature vector")
            vec = item["embedding"]
            f = go.Figure(go.Heatmap(z=vec.reshape(1,-1), colorscale="Magma", colorbar={"title":"Value"}))
            f.update_layout(template="plotly_white",height=180,margin={"l":5,"r":5,"t":5,"b":5},xaxis_title="Embedding dimension",yaxis={"visible":False},paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(f,use_container_width=True)
            st.caption(f"Actual ViT output: {len(vec)} values")
        st.markdown("#### Nearest V4 representatives")
        distances = item["rpn_distances"]
        top = np.argsort(distances)[:min(12,len(distances))]
        rpn_df = pd.DataFrame({"RPN": [f"RPN {i+1} · {class_names[int(item['rpn_labels'][i])] }" for i in top], "Cosine distance": distances[top]})
        f = px.bar(rpn_df,x="Cosine distance",y="RPN",orientation="h",color_discrete_sequence=["#718cff"])
        f.update_layout(template="plotly_white",height=350,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",yaxis={"categoryorder":"total descending"},font={"color":"#263654"})
        st.plotly_chart(f,use_container_width=True)
        st.markdown("#### IT neural-field activations")
        it_df = pd.DataFrame({"Category":[class_names[i] for i in item["order"]],"Activation":item["scores"][item["order"]]})
        st.plotly_chart(px.bar(it_df,x="Activation",y="Category",orientation="h",color_discrete_sequence=["#8060d4"]).update_layout(template="plotly_white",height=310,paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font={"color":"#263654"}),use_container_width=True)
        with st.expander("Implementation availability"):
            st.write("**Available now:** input image, 768D ViT feature vector, nearest-RPN cosine distances, final IT activation vector, support reliability, and the uncalibrated uncertainty indicator.")
            st.write("**Not exposed by current model API:** per-step V4 field states, selected adaptive bandwidth trace, and spatial/token ViT attention maps. These are not fabricated by this UI.")

elif page == PAGES[4]:
    hero("DATA INSPECTION", "UIUC-Sports explorer", "Browse the dataset folders and the class split counts actually present in this workspace.")
    rows = dataset_inventory()
    if not rows:
        st.warning("No UIUC-Sports train/test image folders are available.")
    else:
        table = pd.DataFrame([{ "Split":r["split"],"Category":r["class"],"Images":r["count"]} for r in rows])
        summary = table.pivot(index="Category",columns="Split",values="Images").fillna(0).astype(int).reset_index()
        st.dataframe(summary,use_container_width=True,hide_index=True)
        split = st.selectbox("Split", sorted(table["Split"].unique()))
        classes = sorted(table.loc[table.Split==split,"Category"].unique())
        chosen = st.selectbox("Category",classes)
        selected = next(r for r in rows if r["split"]==split and r["class"]==chosen)
        st.caption(f"{selected['count']} images · showing up to four samples")
        cols=st.columns(4)
        for col,path in zip(cols,selected["samples"]):
            try:
                col.image(Image.open(path),caption=path.name,use_container_width=True)
            except (OSError,UnidentifiedImageError):
                col.warning(f"Could not open {path.name}")
        st.markdown("**Dataset note:** The workspace includes train and test folders only; no separate validation split was found.")

else:
    hero("HELD-OUT EVALUATION", "Baseline vs uncertainty-aware HCNM", "Compare both models on the same cached test features and deterministic seed-1000 five-shot support episode.")
    st.warning("This run evaluates one deterministic support episode; it is not a multi-episode average. The uncertainty value is an uncalibrated ranking indicator, not a probability.")
    if st.button("Run held-out evaluation",type="primary"):
        try:
            from utils import evaluate_hcnm
            features = cached_data()
            with st.spinner("Running both HCNM variants over the held-out test split…"):
                result=evaluate_hcnm(features)
            st.session_state.evaluation=result
        except Exception as exc: st.error(f"Evaluation failed: {exc}")
    result=st.session_state.get("evaluation")
    if result:
        st.markdown("#### Held-out accuracy comparison")
        cols=st.columns(4)
        for col,value,label in zip(cols,[result["accuracy"],result["top3_accuracy"],result["baseline"]["accuracy"],result["baseline"]["top3_accuracy"]],["Uncertainty-aware Top-1","Uncertainty-aware Top-3","Baseline Top-1","Baseline Top-3"]):
            with col:
                metric(label,f"{value:.3f}","fixed five-shot test episode")
        st.caption(f"Uncertainty-aware mean uncalibrated uncertainty indicator: {result['mean_uncertainty']:.3f}")
        st.markdown("#### Uncertainty-aware classification report")
        cm=result["confusion"]
        fig=px.imshow(cm,x=[class_names[i] for i in result["classes"]],y=[class_names[i] for i in result["classes"]],text_auto=True,color_continuous_scale="Blues",labels={"x":"Predicted","y":"Actual","color":"Images"})
        fig.update_layout(template="plotly_white",paper_bgcolor="rgba(0,0,0,0)",height=550,font={"color":"#263654"})
        st.markdown("#### Confusion matrix")
        st.plotly_chart(fig,use_container_width=True)
        st.markdown("#### Classification report")
        report=pd.DataFrame(result["report"]).T
        st.dataframe(report.style.format(precision=3),use_container_width=True)
        per=pd.DataFrame([{"Category":class_names[i],"Precision":result["report"][str(i)]["precision"],"Recall":result["report"][str(i)]["recall"],"F1":result["report"][str(i)]["f1-score"]} for i in result["classes"]]).melt(id_vars="Category",var_name="Metric",value_name="Score")
        st.markdown("#### Per-category scores")
        st.plotly_chart(px.bar(per,x="Category",y="Score",color="Metric",barmode="group",range_y=[0,1],color_discrete_sequence=["#5f7ee8","#8869d5","#42a9a5"]).update_layout(template="plotly_white",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",font={"color":"#263654"}),use_container_width=True)
    else:
        st.info("Evaluation has not been run in this session, so no metrics are displayed.")

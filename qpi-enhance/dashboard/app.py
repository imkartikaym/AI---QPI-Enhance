import io, json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, plotly.express as px, streamlit as st
from src.pipeline import CFG, ROOT, run, synth, regions
from src.data.loader import load_stack, inventory
from src.enhance import MODEL
from src.report import observe, pdf

st.set_page_config(page_title="QPI-Enhance", layout="wide")
st.markdown(f"<style>{(Path(__file__).parent/'styles.css').read_text()}</style>", unsafe_allow_html=True)
RAW = ROOT/"data/raw"; RAW.mkdir(parents=True, exist_ok=True)
S = st.session_state
page = st.sidebar.radio("QPI-Enhance", ["Overview", "Dataset manager", "Preprocessing", "TIE reconstruction", "Adaptive TV",
    "AI enhancement", "Quantitative analysis", "Observations", "Comparison", "Export"])

def show(items):
    for col, (name, im) in zip(st.columns(len(items)), items.items()):
        fig = px.imshow(im, color_continuous_scale="Viridis", title=name)
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=40, b=0))
        col.plotly_chart(fig)

with st.popover("Parameters and run"):
    source = st.selectbox("Data", ["Synthetic"] + sorted(p.name for p in RAW.iterdir() if p.is_dir()))
    cfg = dict(CFG)
    cfg["wavelength_m"] = st.number_input("Wavelength (nm)", value=CFG["wavelength_m"]*1e9 if source == "Synthetic" else None, disabled=source == "Synthetic")
    cfg["pixel_m"] = st.number_input("Pixel size at sample (µm)", value=CFG["pixel_m"]*1e6 if source == "Synthetic" else None, disabled=source == "Synthetic", format="%.4f")
    cfg["register"] = st.checkbox("Register planes (experimental: raised error in synthetic tests)", False)
    cfg["illumination"] = st.checkbox("Correct illumination", True)
    cfg["tv_weight"] = st.slider("Fixed TV weight", 0.0, 0.1, CFG["tv_weight"])
    cfg["tv_scale"] = st.slider("Adaptive TV scale", 0.0, 5.0, CFG["tv_scale"])
    seed = st.number_input("Synthetic scene", 0, value=2000)
    go = st.button("Run reconstruction")

if go:
    try:
        with st.spinner("Reconstructing"):
            if source == "Synthetic":
                stack, z, ref = synth(int(seed)); label = "SYNTHETIC simulation"
            else:
                if not (cfg["wavelength_m"] and cfg["pixel_m"]): raise ValueError("Enter the measured wavelength and pixel size")
                d = RAW/source; table = d/"z.csv"
                stack, z, _ = load_stack(d, table if table.exists() else None); ref = None; label = "EXPERIMENTAL data, no reference"
            cfg["wavelength_m"] *= 1e-9; cfg["pixel_m"] *= 1e-6
            trained = all(np.isclose(cfg[k], CFG[k]) for k in ("wavelength_m", "pixel_m"))
            S.result = run(stack, z, cfg, ref, MODEL if MODEL.exists() and trained else None)
            S.label = label; S.pop("obs", None)
        st.success("Reconstruction complete")
    except Exception as e:
        S.pop("result", None); st.error(f"Could not reconstruct: {e}")

st.title(page)
r = S.get("result")
if page == "Dataset manager":
    name = st.text_input("Dataset name")
    ups = st.file_uploader("TIFF or PNG planes, plus z.csv with columns filename,z_um", accept_multiple_files=True, type=["tif", "tiff", "png", "csv"])
    if st.button("Save dataset") and ups:
        safe = re.sub(r"[^\w-]", "_", name) or "dataset"
        (RAW/safe).mkdir(exist_ok=True)
        for u in ups: (RAW/safe/Path(u.name).name).write_bytes(u.getvalue())
        st.success(f"Saved {safe}. Select it under Parameters and run.")
    for d in sorted(p for p in RAW.iterdir() if p.is_dir()):
        try:
            table = d/"z.csv"; st.json(inventory(*load_stack(d, table if table.exists() else None)), expanded=False)
        except Exception as e: st.warning(f"{d.name}: {e}")
elif r is None:
    st.info("Open Parameters and run (bottom right), then select Run reconstruction.")
else:
    st.caption(S.label)
    m = r["maps"]
    if page == "Overview":
        a, b, c, d = st.columns(4)
        a.metric("Focal planes", len(r["info"]["z_m"])); b.metric("Time (s)", f"{r['info']['seconds']:.2f}")
        c.metric("Mean phase (rad)", f"{r['features']['TIE']['mean_phase_rad']:.3f}"); d.metric("Phase std (rad)", f"{r['features']['TIE']['phase_std_rad']:.3f}")
        show({"Focus image": r["raw"], "TIE phase (rad)": m["TIE"]})
    elif page == "Preprocessing":
        show({"Original": r["raw"], "Preprocessed": r["pre"]})
        st.json({"shifts_px": r["shifts"], "noise_estimate": r["info"]["intensity_noise"]})
    elif page == "TIE reconstruction": show({"TIE phase (rad)": m["TIE"]})
    elif page == "Adaptive TV":
        show({k: m[k] for k in ("TIE", "fixed TV", "adaptive TV")}); st.json(r["info"]["tv_weights"])
    elif page == "AI enhancement":
        if "AI" in m:
            show({"TIE": m["TIE"], "AI": m["AI"]}); st.caption("Model evaluated on synthetic data only; not validated for real specimens.")
        else: st.warning("No AI result. Train with python -m src.enhance; the model only runs at its training wavelength and pixel size.")
    elif page == "Quantitative analysis":
        k = st.selectbox("Phase map", list(m))
        st.table(r["features"][k])
        st.plotly_chart(px.histogram(x=m[k].ravel(), labels={"x": "Phase (rad)"}, template="plotly_dark"))
        show({"Gradient magnitude": np.hypot(*np.gradient(m[k]))})
        st.caption("Regions are an automatic Otsu estimate."); st.dataframe(regions(m[k], r["info"]["pixel_m"]))
    elif page == "Observations":
        if st.button("Generate observations"):
            S.obs = observe({"data": S.label, "features": r["features"], "metrics": r["metrics"]})
        if "obs" in S: st.caption(S.obs[1]); st.text(S.obs[0])
    elif page == "Comparison":
        show(m)
        if r["metrics"]: st.table(r["metrics"])
        else: st.info("Accuracy metrics need a reference phase map.")
        f = ROOT/"results/synthetic_experiments.json"
        if f.exists(): st.subheader("Saved synthetic experiment (mean, std)"); st.json(json.loads(f.read_text())["mean_std"], expanded=False)
    elif page == "Export":
        text = S.obs[0] if "obs" in S else observe({"features": r["features"], "metrics": r["metrics"]})[0]
        st.download_button("Download PDF report", pdf(r, text, S.label), "qpi_report.pdf")
        st.download_button("Download JSON", json.dumps({k: r[k] for k in ("info", "features", "metrics")}), "qpi_results.json")
        buf = io.BytesIO(); np.savez_compressed(buf, **m); st.download_button("Download phase maps", buf.getvalue(), "phase_maps.npz")

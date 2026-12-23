"""Evidence-grounded observations (LLM or template) and PDF export."""
import io, json, os, re, textwrap, urllib.request
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

def template(data):
    lines = ["Measurements (computed, offset-free phase):"]
    for name, f in data["features"].items():
        lines.append(f"{name}: std {f['phase_std_rad']:.3f} rad, range {f['min_phase_rad']:.3f} to {f['max_phase_rad']:.3f} rad.")
    if data["metrics"]:
        lines += [f"{k} vs synthetic truth: RMSE {m['rmse_rad']:.4f} rad, SSIM {m['ssim']:.3f}." for k, m in data["metrics"].items()]
    else:
        lines.append("No reference phase: accuracy and improvement cannot be assessed.")
    lines.append("Limitations: TIE leaves the constant offset undetermined and amplifies low-frequency noise. No biological or diagnostic conclusion is supported.")
    return "\n".join(lines)

def unsupported_numbers(text, data):
    known = []
    def walk(o):
        if isinstance(o, dict): [walk(v) for v in o.values()]
        elif isinstance(o, list): [walk(v) for v in o]
        elif isinstance(o, (int, float)): known.append(float(o))
    walk(data)
    return [t for t in re.findall(r"-?\d+(?:\.\d+)?", text)
            if not any(abs(float(t)-k) <= .5*10**-len(t.partition('.')[2]) + 1e-12 for k in known)]

def observe(data):
    """Return (text, source). Falls back if no key, on error, or on unmatched numbers."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key: return template(data), "template (no API key)"
    prompt = ("Write a short scientific observation from this JSON only. Separate measurements from interpretation, "
              "state uncertainty, make no diagnosis, claim no improvement without metrics, do not compute new numbers, "
              "no numbered lists.\n" + json.dumps(data))
    body = {"model": os.getenv("QPI_LLM_MODEL", "claude-haiku-5-5"), "max_tokens": 700,
            "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request("https://api.anthropic.com/v1/messages", json.dumps(body).encode(),
          {"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
    try:
        reply = json.load(urllib.request.urlopen(req, timeout=60))
        text = "".join(b.get("text", "") for b in reply["content"])
        bad = unsupported_numbers(text, data)
        if text and not bad: return text, "LLM (numbers matched; wording unverified)"
        return template(data), f"template (LLM reply rejected: unmatched {bad[:3]})"
    except Exception as e:
        return template(data), f"template (API error: {type(e).__name__})"

def pdf(result, text, label):
    buf = io.BytesIO()
    body = [f"QPI-Enhance report ({label})", "", "Configuration: " + json.dumps(result["info"]),
            "Features: " + json.dumps(result["features"]), "Metrics: " + json.dumps(result["metrics"] or "no reference"), "", text]
    lines = [w for p in body for w in (textwrap.wrap(p, 95) or [""])]
    with PdfPages(buf) as out:
        for i in range(0, len(lines), 60):
            fig = plt.figure(figsize=(8.27, 11.69)); fig.text(.07, .96, "\n".join(lines[i:i+60]), va="top", size=8, family="monospace")
            out.savefig(fig); plt.close(fig)
        images = {"Focus (input)": result["raw"], "Preprocessed": result["pre"], **result["maps"]}
        fig, axes = plt.subplots(2, 3, figsize=(11, 7.5))
        for ax in axes.flat: ax.axis("off")
        for ax, (name, im) in zip(axes.flat, images.items()):
            ax.set_title(name); fig.colorbar(ax.imshow(im, cmap="viridis"), ax=ax, shrink=.7)
        out.savefig(fig); plt.close(fig)
    return buf.getvalue()

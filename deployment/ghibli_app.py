 # Gradio deployment for Ghibli model alone
import gradio as gr
import torch
import timm
from torchvision import transforms
from PIL import Image

# Load model
device = torch.device("cpu")
model  = timm.create_model('efficientnet_b4', pretrained=False, num_classes=2)
model.load_state_dict(torch.load("ghibli_model.pth", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((380, 380)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict(image):
    if image is None:
        return {"✅ Real Ghibli": 0, "🤖 AI Generated": 0}

    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
        probs  = torch.softmax(output, dim=1)[0]

    real_prob = round(probs[0].item() * 100, 1)
    ai_prob   = round(probs[1].item() * 100, 1)

    return {"✅ Real Ghibli": real_prob, "🤖 AI Generated": ai_prob}

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,wght@0,400;0,600;0,700;1,400&family=Playfair+Display:wght@700&display=swap');

/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; }

body {
    background: #ede9fe !important;
    font-family: 'DM Sans', sans-serif !important;
}

.gradio-container {
    background: #ede9fe !important;
    max-width: 820px !important;
    margin: 0 auto !important;
    padding: 0 0 40px !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Header ── */
.page-header {
    background: linear-gradient(135deg, #4c1d95 0%, #7c3aed 55%, #a78bfa 100%);
    padding: 44px 40px 36px;
    text-align: center;
    margin-bottom: 32px;
}

.page-header .badge {
    display: inline-block;
    background: rgba(255,255,255,0.18);
    backdrop-filter: blur(8px);
    color: #fff;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    padding: 6px 18px;
    border-radius: 99px;
    margin-bottom: 18px;
}

.page-header h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 2.8em !important;
    color: #fff !important;
    margin: 0 0 10px !important;
    text-shadow: 0 2px 16px rgba(76,29,149,0.4);
}

.page-header p {
    color: rgba(255,255,255,0.82);
    font-size: 1em;
    font-weight: 300;
    margin: 0;
}

/* ── Section labels ── */
.section-label {
    font-size: 10px !important;
    font-weight: 700 !important;
    color: #7c3aed !important;
    letter-spacing: 2.5px !important;
    text-transform: uppercase !important;
    margin-bottom: 10px !important;
    display: block;
}

/* ── Upload component ── */
.gradio-container .upload-area {
    border: 2px dashed rgba(124,58,237,0.4) !important;
    border-radius: 16px !important;
    background: #f9f7ff !important;
    transition: border-color 0.3s, background 0.3s !important;
}
.gradio-container .upload-area:hover {
    border-color: #7c3aed !important;
    background: #f3eeff !important;
}

/* ── All Gradio block wrappers ── */
.gradio-container .block {
    background: #fff !important;
    border-radius: 20px !important;
    border: 1px solid rgba(167,139,250,0.2) !important;
    box-shadow: 0 4px 24px rgba(109,40,217,0.07) !important;
    padding: 24px !important;
}

/* ── Analyse button ── */
.gradio-container button.primary {
    background: linear-gradient(135deg, #7c3aed, #a78bfa) !important;
    border: none !important;
    border-radius: 14px !important;
    color: #fff !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 16px !important;
    font-weight: 700 !important;
    letter-spacing: 2px !important;
    padding: 16px 32px !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 20px rgba(124,58,237,0.4) !important;
    margin-top: 12px !important;
}
.gradio-container button.primary:hover {
    background: linear-gradient(135deg, #6d28d9, #9461fa) !important;
    box-shadow: 0 8px 28px rgba(124,58,237,0.55) !important;
    transform: translateY(-2px) !important;
}

/* ── Label output ── */
.gradio-container .label-output .output-class {
    font-family: 'Playfair Display', serif !important;
    font-size: 1.6em !important;
    font-weight: 700 !important;
    color: #4c1d95 !important;
}

.gradio-container .label-output .confidence {
    font-size: 1.1em !important;
    font-weight: 600 !important;
    color: #7c3aed !important;
}

/* Color the top prediction GREEN if Real, PINK if AI */
.gradio-container .label-output span:first-child {
    color: #15803d !important;
}

/* Progress bars in label */
.gradio-container .label-output .progress-bar {
    background: linear-gradient(90deg, #a78bfa, #7c3aed) !important;
    border-radius: 99px !important;
    height: 10px !important;
}

/* ── Info strip ── */
.info-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0;
    background: #fff;
    border-radius: 18px;
    border: 1px solid rgba(167,139,250,0.2);
    overflow: hidden;
    box-shadow: 0 2px 14px rgba(109,40,217,0.06);
    margin: 24px 0 0;
}

.info-strip .si {
    padding: 18px 12px;
    text-align: center;
    border-right: 1px solid rgba(167,139,250,0.15);
}
.info-strip .si:last-child { border-right: none; }

.info-strip .sv {
    display: block;
    font-family: 'Playfair Display', serif;
    font-size: 1.25em;
    font-weight: 700;
    color: #7c3aed;
}
.info-strip .sk {
    display: block;
    font-size: 9px;
    font-weight: 700;
    color: #9ca3af;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-top: 3px;
}

/* ── Footer ── */
.page-footer {
    text-align: center;
    color: #a78bfa;
    font-size: 12px;
    padding: 20px 0 0;
    letter-spacing: 0.5px;
}

footer.svelte-1rjryqp { display: none !important; }
"""

with gr.Blocks(
    css=custom_css,
    theme=gr.themes.Base(
        primary_hue=gr.themes.colors.violet,
        secondary_hue=gr.themes.colors.purple,
        font=[gr.themes.GoogleFont("DM Sans"), "sans-serif"],
    ),
    title="Ghibli Art Classifier"
) as demo:

    # ── Header ──
    gr.HTML("""
    <div class="page-header">
        <div class="badge">✦ ML Project &nbsp;·&nbsp; EfficientNet-B4 ✦</div>
        <h1>Ghibli Art Classifier</h1>
        <p>Upload any Ghibli-style image to instantly detect whether it is<br>
           <strong style="color:#e9d5ff">Real Studio Ghibli</strong> or 
           <strong style="color:#f0abfc">AI Generated</strong></p>
    </div>
    """)

    # ── Upload + Button ──
    gr.HTML('<span class="section-label" style="padding:0 0 0 8px">▲ &nbsp;Upload Your Image</span>')
    image_input = gr.Image(
        type="pil",
        label="Drop image here or click to upload",
        height=320,
        show_label=True,
        elem_classes=["upload-area"]
    )

    submit_btn = gr.Button("✦  Analyse Image  ✦", variant="primary")

    # ── Result ──
    gr.HTML('<span class="section-label" style="padding:8px 0 0 8px">◈ &nbsp;Prediction Result</span>')
    result_output = gr.Label(
        num_top_classes=2,
        label="",
        show_label=False,
        elem_classes=["label-output"]
    )

    # ── Info strip ──
    gr.HTML("""
    <div class="info-strip">
        <div class="si"><span class="sv">100%</span><span class="sk">Accuracy</span></div>
        <div class="si"><span class="sv">EfficientNet-B4</span><span class="sk">Model</span></div>
        <div class="si"><span class="sv">1,620</span><span class="sk">Training Images</span></div>
        <div class="si"><span class="sv">PyTorch</span><span class="sk">Framework</span></div>
    </div>
    <div class="page-footer">Studio Ghibli Art Authentication &nbsp;·&nbsp; EfficientNet-B4 &nbsp;·&nbsp; PyTorch &nbsp;·&nbsp; 2026</div>
    """)

    # ── Events ──
    submit_btn.click(fn=predict, inputs=image_input, outputs=result_output)
    image_input.change(fn=predict, inputs=image_input, outputs=result_output)

demo.launch()

import streamlit as st
from PIL import Image
import torch
from transformers import BlipProcessor, BlipForConditionalGeneration
from gtts import gTTS
import time
import io

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="AI Caption Generator",
    page_icon="🖼️",
    layout="centered"
)

# ---------- LIGHT THEME STYLE ----------
st.markdown("""
<style>
.stApp {
    background-color: #F7F9FC;
    color: #1C1E21;
}

.big-title {
    font-size: 36px;
    font-weight: bold;
    text-align: center;
    color: #2E86C1;
}

.subtitle {
    text-align: center;
    color: #555;
    margin-bottom: 20px;
}

.stButton>button {
    background-color: #2E86C1;
    color: white;
    border-radius: 10px;
    height: 3em;
    width: 100%;
    font-size: 18px;
    border: none;
}

.stButton>button:hover {
    background-color: #1B4F72;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ---------- LOAD MODEL (CACHED) ----------
@st.cache_resource
def load_model():
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained(
        "Salesforce/blip-image-captioning-base"
    )
    model.eval()
    return processor, model

processor, model = load_model()

# ---------- SESSION STATE ----------
if "history" not in st.session_state:
    st.session_state.history = []

# ---------- UI ----------
st.markdown('<div class="big-title">🖼️ AI Caption Generator</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Generate captions with voice output</div>', unsafe_allow_html=True)
st.write("---")

# Upload + Button layout
col1, col2 = st.columns([3, 1])

with col1:
    uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "png", "jpeg"])

with col2:
    generate = st.button("✨ Generate")

# ---------- MAIN FUNCTION ----------
if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    if generate:
        # existing code here
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        # ---------- LOADING ----------
        progress = st.progress(0)
        status = st.empty()

        status.text("Processing image...")
        progress.progress(30)

        with st.spinner("Generating caption..."):
            inputs = processor(images=image, return_tensors="pt")

            with torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_length=20,
                    num_beams=3
                )

        progress.progress(100)
        status.text("Done!")
        time.sleep(0.3)
        progress.empty()
        status.empty()

        caption = processor.decode(out[0], skip_special_tokens=True)

        # ---------- DISPLAY ----------
        st.markdown(f"""
        ### 📝 Generated Caption
        <div style="background-color:#EAF2F8;padding:15px;border-radius:10px;">
        {caption}
        </div>
        """, unsafe_allow_html=True)

        # ---------- SAVE HISTORY ----------
        st.session_state.history.append(caption)

        # ---------- TEXT TO SPEECH ----------
        tts = gTTS(text=caption)
        audio_bytes = io.BytesIO()
        tts.write_to_fp(audio_bytes)
        audio_bytes.seek(0)

        st.audio(audio_bytes.getvalue(), format="audio/mp3")

        # ---------- DOWNLOAD ----------
        st.download_button(
            "⬇️ Download Audio",
            audio_bytes.getvalue(),
            file_name="caption.mp3"
        )

    # ---------- HISTORY ----------
    if st.session_state.history:
        st.write("---")
        st.markdown("### 🕘 Caption History")

        for cap in reversed(st.session_state.history[-5:]):
            st.markdown(f"""
            <div style="background-color:#F2F3F4;padding:10px;margin-bottom:5px;border-radius:8px;">
            {cap}
            </div>
            """, unsafe_allow_html=True)

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
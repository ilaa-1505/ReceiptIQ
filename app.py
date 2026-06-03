import re
import streamlit as st
import torch
import json
import hashlib
from PIL import Image
from pathlib import Path
from api.client import ask_about_receipt, format_receipt_for_llm
from inference.predictor import load_model, extract_from_image


st.set_page_config(
    page_title="ReceiptIQ",
    page_icon="🧾",
    layout="centered"
)


CHECKPOINT_PATH    = "./checkpoints/step_100"

DEMO_DIR           = Path("./demo")
SAMPLE_IMAGE_DIR   = Path("./bill-dataset")
SAMPLE_OUTPUT_DIR  = Path("./inference_outputs")


def load_demo_cache() -> dict:
    cache = {}
    if not DEMO_DIR.exists():
        return cache

    for json_file in DEMO_DIR.glob("*.json"):
        img_file = DEMO_DIR / json_file.name.replace(".json", ".jpg")
        if img_file.exists():
            img_hash = hashlib.md5(img_file.read_bytes()).hexdigest()
            cache[img_hash] = json.loads(json_file.read_text())

    return cache


def get_image_hash(image_bytes: bytes) -> str:
    return hashlib.md5(image_bytes).hexdigest()


def parse_prediction(value) -> dict:
    if isinstance(value, dict):
        return value

    if isinstance(value, str):
        value = value.strip()
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            pass
        match = re.search(r'\{.*\}', value, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

    return {}


@st.cache_resource
def get_model():
    return load_model(CHECKPOINT_PATH)


def main():
    st.title("ReceiptIQ")
    st.caption("Upload a receipt image and ask questions about it")

    demo_cache = load_demo_cache()

    st.subheader("Try Sample Receipts")

    sample_files = []

    if SAMPLE_IMAGE_DIR.exists():
        sample_files = sorted([
            f.name
            for f in SAMPLE_IMAGE_DIR.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

    selected_sample = st.selectbox(
        "Choose a sample receipt",
        ["None"] + sample_files
    )

    uploaded = st.file_uploader(
        "Or upload your own receipt",
        type=["jpg", "jpeg", "png"]
    )

    image = None
    receipt_data = None
    img_hash = None
    image_caption = ""


    if selected_sample != "None":

        image_path = SAMPLE_IMAGE_DIR / selected_sample
        image = Image.open(image_path)
        image_caption = f"Sample: {selected_sample}"

        json_path = SAMPLE_OUTPUT_DIR / f"{Path(selected_sample).stem}.json"

        if json_path.exists():
            with open(json_path, "r") as f:
                cached = json.load(f)
            raw_prediction = cached.get("prediction", cached)
            receipt_data = parse_prediction(raw_prediction)


    elif uploaded:

        image_bytes = uploaded.read()
        image = Image.open(uploaded)
        img_hash = get_image_hash(image_bytes)
        image_caption = "Uploaded receipt"

    if image is None:
        st.info("Select a sample receipt or upload your own image.")
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(image, caption=image_caption, width="stretch")


    with col2:

        if receipt_data is not None:
            st.success("Using cached sample result")

        elif img_hash and img_hash in demo_cache:
            st.success("Demo receipt detected — instant extraction")
            receipt_data = demo_cache[img_hash]

        else:
            st.info("Running extraction model...")
            model, processor = get_model()

            with st.spinner("Extracting receipt data..."):
                receipt_data = extract_from_image(model, processor, image)

        if not receipt_data:
            st.error("Could not extract data from this receipt.")
            return

        st.subheader("Extracted data")
        st.json(receipt_data)

    st.divider()

    col1, col2, col3 = st.columns(3)

    col1.metric("Total", receipt_data.get("total", "N/A"))
    col2.metric("Tax",   receipt_data.get("tax",   "N/A"))
    col3.metric("Items", len(receipt_data.get("items", [])))

    st.divider()

    st.subheader("Ask about this receipt")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    question = st.chat_input("e.g. How much did I spend on drinks?")

    if question:

        st.session_state.messages.append({"role": "user", "content": question})

        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_about_receipt(receipt_data, question)
            st.write(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
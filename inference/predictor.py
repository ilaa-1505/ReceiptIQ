import argparse
import json
import os
import re
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm


BASE_MODEL_ID   = "google/paligemma-3b-pt-448"
CHECKPOINT_PATH = "./checkpoints/step_100"

INPUT_DIR  = "./bill-dataset"
OUTPUT_DIR = "./inference_outputs"

PROMPT = """<image> Extract the receipt information and return ONLY valid JSON.
Schema: {"vendor":"","items":[{"name":"","count":"","price":""}],"subtotal":"","tax":"","service":"","total":""}
"""

SUPPORTED_EXTS = (".jpg", ".jpeg", ".png", ".webp")


def parse_prediction(raw: str) -> dict:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    match = re.search(r'\{.*\}', raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


def load_model(checkpoint_path: str = CHECKPOINT_PATH):
    from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor
    from peft import PeftModel

    print(f"[predictor] Loading processor from {checkpoint_path} …")
    processor = PaliGemmaProcessor.from_pretrained(
        checkpoint_path,
        local_files_only=True
    )
    print(f"[predictor] Processor loaded ✓")

    print(f"[predictor] Loading base model {BASE_MODEL_ID} …")
    base = PaliGemmaForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID,
        torch_dtype=torch.float32,
        device_map=None,
        low_cpu_mem_usage=False
    )
    print(f"[predictor] Base model loaded ✓")

    print(f"[predictor] Attaching LoRA adapter from {checkpoint_path} …")
    model = PeftModel.from_pretrained(base, checkpoint_path, is_trainable=False)
    print(f"[predictor] Adapter attached ✓")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[predictor] Moving model to {device} …")
    model.to(device).eval()

    print(f"[predictor] Model ready on {device}.\n")
    return model, processor


def extract_from_image(model, processor, image: Image.Image) -> dict:
    device = next(model.parameters()).device

    print(f"[predictor] Preprocessing image (original size: {image.size}) …")
    image = image.convert("RGB").resize((448, 448))
    print(f"[predictor] Resized to 448x448 ✓")

    print(f"[predictor] Tokenizing inputs …")
    inputs = processor(
        images=image,
        text=PROMPT,
        return_tensors="pt",
        size={"height": 448, "width": 448}
    ).to(device)
    print(f"[predictor] Input shape — input_ids: {inputs['input_ids'].shape}, pixel_values: {inputs['pixel_values'].shape}")

    print(f"[predictor] Running model.generate …")
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
        )
    print(f"[predictor] Generation complete ✓  output shape: {output.shape}")

    generated = output[:, inputs["input_ids"].shape[1]:]
    raw = processor.decode(generated[0], skip_special_tokens=True)

    print(f"[predictor] Raw output:\n{raw}\n")

    parsed = parse_prediction(raw)
    print(f"[predictor] Parsed: {parsed}\n")

    return parsed


def run_batch(model, processor, input_dir: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)

    image_files = sorted([
        f for f in os.listdir(input_dir)
        if f.lower().endswith(SUPPORTED_EXTS)
    ])

    if not image_files:
        print(f"[predictor] No images found in {input_dir}")
        return

    print(f"[predictor] Found {len(image_files)} image(s) in {input_dir}\n")
    results = []

    for image_name in tqdm(image_files, desc="Extracting", unit="img"):
        print(f"\n[predictor] ── Processing: {image_name} ──")
        image = Image.open(os.path.join(input_dir, image_name)).convert("RGB")
        parsed = extract_from_image(model, processor, image)

        print("=" * 80)
        print(json.dumps(parsed, indent=2))
        print("=" * 80)

        result = {"image": image_name, "prediction": parsed}
        results.append(result)

        out_path = os.path.join(output_dir, image_name.rsplit(".", 1)[0] + ".json")
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"[predictor] Saved → {out_path}")

    with open(os.path.join(output_dir, "all_predictions.json"), "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n[predictor] Done — {len(results)} result(s) saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="ReceiptIQ batch predictor")
    parser.add_argument("--checkpoint", default=CHECKPOINT_PATH)
    parser.add_argument("--input",      default=INPUT_DIR)
    parser.add_argument("--output",     default=OUTPUT_DIR)
    args = parser.parse_args()

    model, processor = load_model(args.checkpoint)
    run_batch(model, processor, args.input, args.output)


if __name__ == "__main__":
    main()
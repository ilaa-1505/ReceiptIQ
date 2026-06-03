# ReceiptIQ

You take a photo of a receipt. You want to know how much you spent on drinks, or what the tax was, or whether the total adds up.

You shouldn't have to read through 22 line items to find out.

This project fine-tunes a vision language model on real receipt images, extracts structured data automatically, and lets you ask questions about it in plain English.

[![Python](https://img.shields.io/badge/Python-3.11-blue?style=flat-square)](https://python.org) [![PaliGemma](https://img.shields.io/badge/PaliGemma-3B-4285F4?style=flat-square)]() [![QLoRA](https://img.shields.io/badge/QLoRA-4--bit-orange?style=flat-square)]() [![Groq](https://img.shields.io/badge/LLaMA_3.3-Groq-red?style=flat-square)]() [![Streamlit](https://img.shields.io/badge/Streamlit-frontend-FF4B4B?style=flat-square)]() [![License](https://img.shields.io/badge/license-MIT-green?style=flat-square)]()

---

## Live demo

🔗 [https://huggingface.co/spaces/ilaa-1505/receiptiq](https://huggingface.co/spaces/ilaa-1505/receiptiq)

> [![Demo](images/image.png)](https://youtu.be/mw-os0iv87w)

> *Click to watch the demo*

---

## How it works

You upload a receipt image. PaliGemma reads it and pulls out every item, the subtotal, tax, service charge, and total — structured as clean JSON. Then you ask whatever you want and LLaMA answers using that data.

```mermaid
flowchart LR
    A([Receipt image]) --> B[PaliGemma 3B\nfine-tuned on CORD-v2]
    B --> C[Structured JSON\nextraction]
    C --> D[LLaMA 3.3 70B\nvia Groq]
    E([Your question]) --> D
    D --> F([Plain English answer])
```

---

## What's inside

### Fine-tuning

PaliGemma 3B fine-tuned on the CORD-v2 dataset using QLoRA 4-bit quantization to fit on a single T4 GPU. Trained for 100 steps, best checkpoint at step 100 with val loss 0.0865.

> ![Loss curve](images/image-4.png)

> *Training loss over 100 steps — W&B*

> ![Loss curve](images/image-5.png)

> *Validation loss over 100 steps — W&B*

The model learns to take a receipt image and output JSON with this shape:

```json
{
  "vendor": "unknown",
  "items": [
    {"name": "Nasi Campur Bali", "count": "1 x", "price": "75,000"}
  ],
  "subtotal": "1,346,000",
  "tax": "144,695",
  "service": "100,950",
  "total": "1,591,600"
}
```


### Natural language QA

The extracted JSON goes to LLaMA 3.3 70B via Groq along with your question. It reads the receipt data and answers directly: totals, breakdowns, percentages, whatever you ask.

> ![alt text](images/image-1.png)
> ![alt text](images/image-2.png)
> ![alt text](images/image-3.png)

### Demo cache

Five real CORD receipts are pre-extracted and bundled with the app so the demo runs instantly without waiting for inference.

The model weights alone take 7–8 minutes to download on first run. Inference on top of that is another 15–20 minutes on CPU — Streamlit's session resets long before output appears. The cached receipts aren't a shortcut, they're the only way the demo is usable without a GPU.

For full inference on a real receipt, the Kaggle notebook runs the complete pipeline on a T4 without the timeout issue.

🔗 [Run inference on Kaggle - https://www.kaggle.com/code/ilaa15/smart-receipt](https://www.kaggle.com/code/ilaa15/smart-receipt)

---

## Results

- Val loss: 0.0865 at step 100 (best checkpoint)
- Trained on 800 CORD-v2 receipts
- Exact match on totals and tax fields
- Multi-turn conversation across a single receipt

---

## Stack

- **PaliGemma 3B** — vision language model
- **QLoRA + bitsandbytes** — 4-bit fine-tuning
- **CORD-v2** — receipt OCR dataset from Naver
- **LLaMA 3.3 70B via Groq** — natural language QA
- **Streamlit** — frontend
- **HuggingFace Spaces** — deployment

---

## Run it yourself

```
git clone https://github.com/ilaa-1505/receiptiq
cd receiptiq
pip install -r requirements.txt
```

Add your Groq API key:

```
echo "GROQ_API_KEY=your_key_here" > .env
```

Run:

```
streamlit run app.py
```

---

## Things I learned building this

- Loss hit 0.086 by step 100 but the model was still outputting `TOTAL TOTAL TOTAL TOTAL...`. A smooth validation curve means nothing if you haven't checked what the model actually generates

- The bug wasn't the architecture or the hyperparameters. It was label alignment. The first version supervised the last N tokens of the sequence instead of the JSON output specifically. Fixing that one thing — finding exactly where the target began in the token sequence — fixed the model

- Checkpoints at step 50, 70, 80, 95, and 100 had similar losses but very different outputs. Repetition loops, then partial JSON, then missing fields, then valid structured output. You can't see that transition in a loss curve

- CORD receipts don't have visible vendor names and don't use Indian tax terminology. The model never saw CGST or SGST during training so it doesn't extract them reliably. It performs well on what it was trained on and exactly as expected on what it wasn't

- Item extraction and price extraction generalized well to receipts outside CORD. Vendor identification did not. Knowing where it fails is more useful than knowing it generally works

- Generating synthetic receipts with specific layouts and tax fields was the fastest way to test edge cases without needing labeled data. When you build the receipt yourself, you know exactly what the output should be

- Most of the time was not spent training. It was spent reading token IDs, checking checkpoint outputs, and figuring out what the supervision was actually doing. The model architecture was fine from the start

---

## What's next

- Store receipts per user with ChromaDB for cross-receipt queries
- "How much did I spend on food this month?" across all uploaded receipts
- Category detection — automatically tag receipts as food, transport, groceries

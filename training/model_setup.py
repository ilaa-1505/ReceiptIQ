import torch
from transformers import PaliGemmaForConditionalGeneration, BitsAndBytesConfig, PaliGemmaProcessor
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

MODEL_ID  = "google/paligemma-3b-pt-448"
HF_TOKEN  = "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"         



def load_base_model():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,     
    )

    model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        device_map={"": 0},
        torch_dtype=torch.float16,
        token=HF_TOKEN,
    )

    model.config.use_cache = False           
    return model


def get_processor():

    processor = PaliGemmaProcessor.from_pretrained(
        MODEL_ID,
        token=HF_TOKEN,
    )
    return processor


def apply_qlora(model):

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,     
    )

    lora_config = LoraConfig(
        r=16,                                
        lora_alpha=32,                       
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()       
    return model
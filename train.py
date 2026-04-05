import json
import os
import torch
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
from unsloth import FastLanguageModel
import wandb


CONFIG = {
    "model_name":       "unsloth/Llama-3.2-3B-Instruct",
    "max_seq_length":   2048,
    "load_in_4bit":     True,
    "lora_r":           16,
    "lora_alpha":       16,
    "lora_dropout":     0,
    "epochs":           3,
    "batch_size":       2,
    "grad_accumulation": 4,
    "learning_rate":    2e-4,
    "warmup_steps":     10,
    "max_samples":      1000,
    "hf_model_name":    "Yashwanth-Pulimi/llama3-medical-qa",
    "wandb_project":    "llama3-medical-finetune",
    "output_dir":       "outputs",
}

PROMPT = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an expert medical AI assistant. Answer biomedical questions accurately
based on the provided research context. Always give your final answer as
yes, no, or maybe, followed by a clear explanation.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Context: {context}

Question: {question}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
Answer: {answer}

Explanation: {long_answer}<|eot_id|>"""


def load_base_model():
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=CONFIG["model_name"],
        max_seq_length=CONFIG["max_seq_length"],
        load_in_4bit=CONFIG["load_in_4bit"],
        dtype=None,
    )
    print(f"Model loaded: {model.num_parameters():,} parameters")
    return model, tokenizer


def add_lora_adapters(model):
    model = FastLanguageModel.get_peft_model(
        model,
        r=CONFIG["lora_r"],
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=CONFIG["lora_dropout"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
    return model


def format_sample(sample):
    context = " ".join(sample["context"]["contexts"][:3])
    return {
        "text": PROMPT.format(
            context=context,
            question=sample["question"],
            answer=sample["final_decision"],
            long_answer=sample["long_answer"],
        )
    }


def load_dataset_formatted():
    dataset = load_dataset("qiaojin/PubMedQA", "pqa_labeled", trust_remote_code=True)
    train_data = dataset["train"].select(range(CONFIG["max_samples"]))
    formatted = train_data.map(format_sample, remove_columns=train_data.column_names)
    print(f"Dataset ready: {len(formatted)} samples")
    return formatted


def train(model, tokenizer, dataset):
    wandb.init(
        project=CONFIG["wandb_project"],
        config=CONFIG,
        name="run-1"
    )

    args = TrainingArguments(
        output_dir=CONFIG["output_dir"],
        num_train_epochs=CONFIG["epochs"],
        per_device_train_batch_size=CONFIG["batch_size"],
        gradient_accumulation_steps=CONFIG["grad_accumulation"],
        learning_rate=CONFIG["learning_rate"],
        warmup_steps=CONFIG["warmup_steps"],
        weight_decay=0.01,
        bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(),
        logging_steps=10,
        save_strategy="epoch",
        report_to="wandb",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=CONFIG["max_seq_length"],
        args=args,
    )

    print("Starting training...")
    stats = trainer.train()
    print(f"Training complete. Loss: {stats.metrics['train_loss']:.4f}")
    wandb.finish()
    return trainer


def save_and_push(model, tokenizer):
    os.makedirs("saved_model", exist_ok=True)
    model.save_pretrained("saved_model")
    tokenizer.save_pretrained("saved_model")
    model.push_to_hub(CONFIG["hf_model_name"])
    tokenizer.push_to_hub(CONFIG["hf_model_name"])
    print(f"Model published: https://huggingface.co/{CONFIG['hf_model_name']}")


if __name__ == "__main__":
    model, tokenizer = load_base_model()
    model = add_lora_adapters(model)
    dataset = load_dataset_formatted()
    train(model, tokenizer, dataset)
    save_and_push(model, tokenizer)

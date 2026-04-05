import torch
from unsloth import FastLanguageModel


MODEL_PATH = "Yashwanth-Pulimi/llama3-medical-qa"

PROMPT = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an expert medical AI assistant. Answer biomedical questions accurately
based on the provided research context. Always give your final answer as
yes, no, or maybe, followed by a clear explanation.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Context: {context}

Question: {question}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""


def load_model(model_path=MODEL_PATH):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    FastLanguageModel.for_inference(model)
    print(f"Model loaded from {model_path}")
    return model, tokenizer


def answer(model, tokenizer, question, context):
    prompt = PROMPT.format(context=context, question=question)
    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    return tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()


if __name__ == "__main__":
    model, tokenizer = load_model()

    question = "Does metformin reduce HbA1c levels in type 2 diabetes patients?"
    context = (
        "A randomized controlled trial of 200 patients with type 2 diabetes "
        "showed that metformin combined with lifestyle intervention reduced "
        "HbA1c by 2.1% compared to lifestyle intervention alone which showed "
        "only 1.2% reduction. The difference was statistically significant "
        "with p value less than 0.001."
    )

    response = answer(model, tokenizer, question, context)
    print(f"Question: {question}")
    print(f"Response: {response}")

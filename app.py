import gradio as gr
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

EXAMPLES = [
    [
        "Does metformin reduce HbA1c more than lifestyle changes alone in type 2 diabetes?",
        "A randomized trial of 200 diabetic patients showed metformin reduced HbA1c by 2.1% versus 1.2% with lifestyle changes alone. The difference was statistically significant with p less than 0.001.",
    ],
    [
        "Does adding hormone therapy to chemotherapy improve survival in breast cancer?",
        "Analysis of 500 breast cancer patients showed no statistically significant difference in 5-year survival rates between chemotherapy alone versus chemotherapy plus hormone therapy. The p value was 0.34.",
    ],
    [
        "Is omega-3 fatty acid supplementation effective for treating depression?",
        "Studies on omega-3 supplementation in depression show mixed results. Some trials with high dose EPA showed significant improvement while others showed no effect. Differences in dosage and patient populations may explain the inconsistent findings.",
    ],
]


print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_PATH,
    max_seq_length=2048,
    load_in_4bit=True,
    dtype=None,
)
FastLanguageModel.for_inference(model)
print("Model ready")


def answer_question(question, context):
    if not question.strip() or not context.strip():
        return "Please provide both a question and research context."

    prompt = PROMPT.format(context=context[:1500], question=question)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1800).to("cuda")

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


demo = gr.Interface(
    fn=answer_question,
    inputs=[
        gr.Textbox(
            label="Medical Question",
            placeholder="Does aspirin reduce cardiovascular risk?",
        ),
        gr.Textbox(
            label="Research Context",
            placeholder="Paste relevant medical research context here...",
            lines=6,
        ),
    ],
    outputs=gr.Textbox(label="Answer", lines=6),
    title="Medical Q&A -- Fine-tuned Llama 3.2 3B",
    description=(
        "Llama 3.2 3B fine-tuned on PubMedQA for biomedical question answering. "
        "Provide a medical question and relevant research context. "
        "The model will answer yes, no, or maybe with an explanation."
    ),
    examples=EXAMPLES,
    theme=gr.themes.Soft(),
)

if __name__ == "__main__":
    demo.launch(share=True)

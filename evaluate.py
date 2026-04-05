import json
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from unsloth import FastLanguageModel


EVAL_SAMPLES = 200
LABELS = ["yes", "no", "maybe"]

PROMPT = """<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an expert medical AI assistant. Answer biomedical questions accurately
based on the provided research context. Always give your final answer as
yes, no, or maybe, followed by a clear explanation.<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Context: {context}

Question: {question}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>"""


def load_model(model_path="saved_model"):
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=None,
    )
    FastLanguageModel.for_inference(model)
    return model, tokenizer


def load_eval_data():
    dataset = load_dataset("qiaojin/PubMedQA", "pqa_labeled", trust_remote_code=True)
    total = len(dataset["train"])
    eval_data = dataset["train"].select(range(total - EVAL_SAMPLES, total))
    print(f"Loaded {len(eval_data)} unseen test samples")
    return eval_data


def get_prediction(model, tokenizer, question, context):
    prompt = PROMPT.format(context=context[:1500], question=question)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1800
    ).to("cuda")

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=60,
            temperature=0.1,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        outputs[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).lower().strip()

    for word in response.replace("answer:", "").replace("\n", " ").split():
        cleaned = word.strip(".,!?;:")
        if cleaned in LABELS:
            return cleaned

    return "no"


def run_evaluation(model, tokenizer, eval_data):
    y_true = []
    y_pred = []
    errors = []

    print(f"Evaluating {len(eval_data)} samples...")

    for i, sample in enumerate(eval_data):
        if i % 25 == 0:
            correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
            acc = correct / max(i, 1) * 100
            print(f"  [{i:>3}/200] running accuracy: {acc:.1f}%")

        context = " ".join(sample["context"]["contexts"][:2])
        question = sample["question"]
        expected = sample["final_decision"].lower().strip()
        predicted = get_prediction(model, tokenizer, question, context)

        y_true.append(expected)
        y_pred.append(predicted)

        if predicted != expected:
            errors.append({
                "question": question[:100],
                "expected": expected,
                "predicted": predicted,
            })

    return y_true, y_pred, errors


def print_results(y_true, y_pred, errors):
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, labels=LABELS, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    macro_f1 = report["macro avg"]["f1-score"]

    print("\n" + "=" * 55)
    print("EVALUATION RESULTS")
    print("=" * 55)
    print(f"\nAccuracy:   {acc:.1%}  ({int(acc*200)}/200 correct)")
    print(f"Macro F1:   {macro_f1:.4f}")

    print("\nPer-class performance:")
    print(f"  {'Label':<8} {'Precision':>10} {'Recall':>8} {'F1':>6} {'Support':>9}")
    for label in LABELS:
        m = report[label]
        print(f"  {label:<8} {m['precision']:>10.4f} {m['recall']:>8.4f} {m['f1-score']:>6.4f} {int(m['support']):>9}")

    print("\nConfusion matrix (rows=actual, cols=predicted):")
    print(f"  {'':>10} {'yes':>6} {'no':>6} {'maybe':>7}")
    for i, label in enumerate(LABELS):
        print(f"  {label:>10} {cm[i][0]:>6} {cm[i][1]:>6} {cm[i][2]:>7}")

    print(f"\nErrors: {len(errors)}/200")
    print("\nTop mistakes:")
    for e in errors[:3]:
        print(f"  Q: {e['question']}...")
        print(f"     Expected: {e['expected']} | Predicted: {e['predicted']}")

    results = {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "total_samples": 200,
        "correct": int(acc * 200),
        "per_class": {
            label: {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1": round(report[label]["f1-score"], 4),
                "support": int(report[label]["support"]),
            }
            for label in LABELS
        },
        "confusion_matrix": cm.tolist(),
    }

    with open("eval_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved to eval_results.json")

    yes_f1 = results["per_class"]["yes"]["f1"]
    no_f1 = results["per_class"]["no"]["f1"]
    maybe_f1 = results["per_class"]["maybe"]["f1"]

    print("\n" + "=" * 55)
    print("RESUME BULLET")
    print("=" * 55)
    print(
        f"Fine-tuned Llama 3.2 3B on PubMedQA biomedical dataset "
        f"using QLoRA -- trained only 0.42% of model parameters, "
        f"achieved {acc:.0%} accuracy and {macro_f1:.2f} macro-F1 "
        f"on 200 held-out medical Q&A samples -- model published "
        f"on HuggingFace with live Gradio demo."
    )
    print(f"\nF1 scores: yes={yes_f1:.2f}  no={no_f1:.2f}  maybe={maybe_f1:.2f}")

    return results


if __name__ == "__main__":
    model, tokenizer = load_model()
    eval_data = load_eval_data()
    y_true, y_pred, errors = run_evaluation(model, tokenizer, eval_data)
    print_results(y_true, y_pred, errors)

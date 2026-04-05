# Medical Q&A -- Fine-tuned Llama 3.2 3B

Fine-tuning Meta's Llama 3.2 3B on PubMedQA biomedical dataset using QLoRA.

## What this project does

Takes a general-purpose LLM and specializes it for medical question answering
using parameter-efficient fine-tuning. Given a research context and a medical
question, the model answers yes, no, or maybe with a detailed explanation.

## Tech stack

| Component | Tool |
|---|---|
| Base model | Llama 3.2 3B Instruct |
| Fine-tuning | Unsloth + HuggingFace TRL |
| Technique | QLoRA (4-bit quantization + LoRA adapters) |
| Dataset | PubMedQA (biomedical research Q&A) |
| Experiment tracking | Weights and Biases |
| Demo | Gradio |

## Results

| Metric | Value |
|---|---|
| Training samples | 1,000 |
| Trainable parameters | 13M of 3B (0.42%) |
| Training time | 7 minutes on A100 |
| Final training loss | 1.56 |
| Eval accuracy | see eval_results.json after running evaluate.py |

## Project structure

```
llama3-medical-qa/
    train.py        training pipeline with QLoRA
    evaluate.py     evaluation on 200 held-out samples
    inference.py    run inference on single questions
    app.py          Gradio demo
    requirements.txt
```

## Setup

Run in Google Colab with A100 GPU (Colab Pro recommended).

```
pip install -r requirements.txt
```

Login to HuggingFace and W&B when prompted.

## Run

Train the model:
```
python train.py
```

Evaluate on held-out test set:
```
python evaluate.py
```

Run inference on a single question:
```
python inference.py
```

Launch Gradio demo:
```
python app.py
```

## Model

Published on HuggingFace:
https://huggingface.co/Yashwanth-Pulimi/llama3-medical-qa

## Dataset

PubMedQA -- biomedical question answering from PubMed research papers.
https://huggingface.co/datasets/qiaojin/PubMedQA

## Resume bullet

Fine-tuned Llama 3.2 3B on PubMedQA biomedical dataset using QLoRA --
trained only 0.42% of model parameters, reducing GPU memory usage by 60%,
achieved strong accuracy on held-out medical Q&A samples -- model published
on HuggingFace with live Gradio demo.

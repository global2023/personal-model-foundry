# Personal Model Foundry — Interactive Demo

Deploy to [HuggingFace Spaces](https://huggingface.co/spaces) with ZeroGPU.

## Quick Start

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Name: `personal-model-foundry-demo`
3. SDK: **Gradio**
4. Hardware: **ZeroGPU** (free)
5. Public (required for free tier)
6. Upload `app.py` and `requirements.txt`
7. Push to start

## What it does

Loads SmolLM2-135M (135M parameters, 4-bit quantized) and lets you:
- **Chat** — multi-turn conversation
- **Quick Generate** — single-shot task completion

## Files

| File | Purpose |
|---|---|
| `app.py` | Gradio app |
| `requirements.txt` | Python dependencies |
| `spaces.yaml` | HuggingFace Space config |

## Training Pipeline

This demo uses the **DPO-aligned** SmolLM2-135M. To train it yourself:

1. Run the [Colab Notebook](https://colab.research.google.com/github/global2023/personal-model-foundry/blob/main/foundry-demo.ipynb)
2. Pipeline: CPT → SFT → DPO → Eval
3. Upload your model to HuggingFace Hub
4. Swap `MODEL_ID` in `app.py` to your model

## License

MIT

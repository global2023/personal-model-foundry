"""
Personal Model Foundry — Interactive Demo
Deploy to HuggingFace Space (Gradio + ZeroGPU)

Usage:
  1. Create a new Space on HuggingFace
  2. Set framework to "Gradio"
  3. Set hardware to "ZeroGPU" (free for public spaces)
  4. Upload this file as `app.py`
  5. (Optional) Upload `requirements.txt`
"""

import gradio as gr
import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = "HuggingFaceTB/SmolLM2-135M"


def load_model():
    """Load the model with 4-bit quantization."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    return model, tokenizer


def chat(message, history, max_new_tokens, temperature):
    """Chat with the model."""
    if not hasattr(chat, "model"):
        chat.model, chat.tokenizer = load_model()

    if not history:
        prompt = f"User: {message}\nAssistant:"
    else:
        prompt = ""
        for user_msg, assistant_msg in history:
            prompt += f"User: {user_msg}\nAssistant: {assistant_msg}\n"
        prompt += f"User: {message}\nAssistant:"

    inputs = chat.tokenizer(prompt, return_tensors="pt").to(chat.model.device)

    with torch.no_grad():
        outputs = chat.model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            do_sample=True,
            pad_token_id=chat.tokenizer.eos_token_id,
        )

    response = chat.tokenizer.decode(outputs[0], skip_special_tokens=True)
    reply = response.split("Assistant:")[-1].strip()

    return reply, history + [(message, reply)]


def generate(task, text):
    """Quick generate mode."""
    if not hasattr(generate, "model"):
        generate.model, generate.tokenizer = load_model()

    prompt = f"User: {task}\nAssistant:"
    if text:
        prompt += f"\nContext: {text}"
    prompt += "\n"

    inputs = generate.tokenizer(prompt, return_tensors="pt").to(generate.model.device)
    with torch.no_grad():
        outputs = generate.model.generate(
            **inputs,
            max_new_tokens=256,
            temperature=0.7,
            do_sample=True,
            pad_token_id=generate.tokenizer.eos_token_id,
        )

    return generate.tokenizer.decode(outputs[0], skip_special_tokens=True).split("Assistant:")[-1].strip()


# --- UI ---
with gr.Blocks(title="Personal Model Foundry") as demo:
    gr.Markdown(
        "# Personal Model Foundry\n"
        "Train your own AI model from 100M tokens — then chat with it.\n"
        "Base model: [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)"
    )

    with gr.Tabs():
        with gr.Tab("Chat"):
            with gr.Row():
                with gr.Column(scale=3):
                    chat_input = gr.Textbox(placeholder="Ask me anything...", lines=2)
                    chat_btn = gr.Button("Send")
                with gr.Column(scale=1):
                    max_tokens = gr.Slider(64, 512, value=256, step=32, label="Max tokens")
                    temp = gr.Slider(0.1, 1.5, value=0.7, step=0.1, label="Temperature")
            chat_history = gr.Chatbot(height=400)
            chat_input.submit(chat, [chat_input, chat_history, max_tokens, temp], [chat_history, chat_history])
            chat_btn.click(chat, [chat_input, chat_history, max_tokens, temp], [chat_history, chat_history])

        with gr.Tab("Quick Generate"):
            task = gr.Textbox(label="Task", placeholder="Write a haiku about code", lines=2)
            ctx = gr.Textbox(label="Context (optional)", placeholder="Additional context...", lines=3)
            gen_btn = gr.Button("Generate")
            gen_output = gr.Textbox(label="Output", lines=10)
            gen_btn.click(generate, [task, ctx], gen_output)

    gr.Markdown(
        "---\n"
        "**Pipeline:** Data → CPT → SFT → DPO → Deploy\n"
        "[Colab Notebook](https://colab.research.google.com) · [GitHub](https://github.com) · [Landing Page](https://foundry.ai)"
    )

if __name__ == "__main__":
    demo.launch()

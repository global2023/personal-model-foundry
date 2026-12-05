# Personal Model Foundry

从 100M token 数据到可部署模型：CPT → SFT → DPO → Eval 的端到端开源流程。

## 内容

- `foundry-demo.ipynb` — Google Colab Notebook，全流程训练 demo（SmolLM2-135M + Sutra-100M）
- `foundry.html` — 家庭实验室训练/部署/商业化指南
- `foundry-landing/` — 落地页（可部署到 Netlify）
- `foundry-demo-space/` — HuggingFace Gradio Space 交互 demo
- `foundry-demo-plan.md` — 方案说明

## 快速开始

1. 打开 [Colab](https://colab.research.google.com) → 上传 `foundry-demo.ipynb`
2. 运行时选择 **T4 GPU**
3. 按顺序执行所有 cell（约 45 分钟）

## Pipeline

| 阶段 | 作用 |
|---|---|
| CPT | 在领域文本上继续预训练 |
| SFT | 指令-回复对微调 |
| DPO | 偏好对齐 |
| Eval | 基准测试与人工评测 |

## License

MIT

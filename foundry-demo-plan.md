# Personal Model Foundry — Demo Plan

## 目标
1. 一个可跑的 Colab Notebook：端到端演示 CPT → SFT → DPO → Eval 全流程
2. 一个 landing page：吸引客户
3. 一个 interactive demo：让用户直接体验

---

## Part 1: Colab Notebook — 端到端训练 Demo

### 基座模型
- **SmolLM2-135M**（HuggingFaceTB/SmolLM2-135M）
  - 1.35 亿参数，77M tokens 预训练
  - QLoRA 微调在 T4 (16GB VRAM) 上完全可行
  - 训练速度快，适合 demo

### 数据集
- **Sutra-100M**（codelion/sutra-10B 的 100M token 子集）
  - 高质量合成数据，专为小模型预训练设计
  - 100M tokens ≈ 0.1B tokens
  - 可通过 HuggingFace datasets 库加载

### 流程

| 阶段 | 做什么 | 工具 | 预计时间 |
|---|---|---|---|
| **CPT** | 在 Sutra-100M 上继续预训练 | `trl` + `QLoRA` | ~20 min |
| **SFT** | 指令-回复对微调 | `trl` + `SFTTrainer` | ~10 min |
| **DPO** | 偏好对齐（合成偏好对） | `trl` + `DPOTrainer` | ~10 min |
| **Eval** | 基准测试 + 人工评测 | `lm-eval-harness` + 自定义 | ~5 min |

### 技术细节

**CPT:**
```python
from trl import SFTTrainer  # 可复用
# CPT = 在原始文本上训练，无指令格式
# 使用 QLoRA: 4-bit quantization + LoRA adapter
# 目标: loss 下降，perplexity 改善
```

**SFT:**
```python
# 指令格式: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
# 数据集: 合成指令-回复对（用大模型生成）
# 目标: 指令遵循准确率 >85%
```

**DPO:**
```python
# 偏好对: (chosen, rejected) 对
# 用规则生成偏好对（回复长度、有用性评分）
# 目标: DPO loss 下降，偏好准确率提升
```

**Eval:**
```python
# 1. lm-eval-harness: MMLU, HellaSwag, PiQA
# 2. 自定义评测: 50 条人工构造的测试问题
# 3. 对比: 基座模型 vs CPT vs SFT vs DPO
```

### Colab 注意事项
- 使用 `%%capture` 捕获输出，节省 GPU 时间
- 模型上传到 HuggingFace Hub（免费）
- 数据集 streaming 加载，不占用本地磁盘
- 训练 checkpoint 上传到 Hub，不占 Colab 磁盘

---

## Part 2: Landing Page — 吸引客户

### 目标
展示 Personal Model Foundry 的能力，吸引潜在客户。

### 内容
- Hero: "Build Your Own AI Model" — 强调个人/小企业可负担
- Demo 展示: 嵌入 Colab Notebook 的截图/动画
- 能力列表: 数据训练、微调、部署、API
- 定价: MVP $5-20/月，私有部署 $5k-50k
- CTA: "Start Building" → 链接到 Colab Notebook

### 部署
- Netlify: 免费静态托管，自定义域名
- 技术: 纯 HTML/CSS/JS，无框架

---

## Part 3: Interactive Demo — 直接体验

### 目标
让用户直接在网页上体验训练后的模型。

### 方案
- Gradio Space on HuggingFace（免费）
- 加载 DPO 微调后的模型
- 用户输入问题，模型回答
- 支持多种任务：问答、代码、写作

### 技术
- Gradio + Transformers
- 模型从 Hub 加载
- ZeroGPU 加速（可选）

---

## 执行顺序

1. **Colab Notebook** — 先写代码，你跑通全流程
2. **Landing Page** — 基于 demo 结果设计
3. **Interactive Demo** — 部署到 HuggingFace Space

## 文件产出

| 文件 | 位置 | 用途 |
|---|---|---|
| `foundry-demo.ipynb` | `/home/opencode/portal/` | Colab Notebook |
| `foundry-landing/` | `/home/opencode/portal/` | Landing page 源码 |
| `foundry-demo-space/` | `/home/opencode/portal/` | Gradio Space 源码 |

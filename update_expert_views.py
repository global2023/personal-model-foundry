#!/usr/bin/env python3
import json, os, datetime, urllib.request, re

BASE = os.path.dirname(os.path.abspath(__file__))
HTML = os.path.join(BASE, "foundry.html")
LOG = os.path.join(BASE, "expert-views.json")
LITELLM = os.environ.get("LITELLM_URL", "http://127.0.0.1:4000/v1/chat/completions")
MODEL = os.environ.get("LITELLM_MODEL", "llama-local")

PROMPT = """你是LLM/VLM后训练研究助理。输出一个JSON对象，不要markdown。
字段：topic, view, practice。
要求：
- topic: 4-12字，主题（如“后训练数据”“VLM对齐”“评测”）
- view: 60-120字，写一个当前业界有价值的观点，并包含一个明确争议点；不要编造具体论文数字/引用。
- practice: 30-80字，对个人/小团队做模型训练的实践含义。
只输出JSON。"""


def call_llm():
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "输出严格JSON。"},
            {"role": "user", "content": PROMPT},
        ],
        "temperature": 0.4,
        "max_tokens": 400,
    }
    req = urllib.request.Request(
        LITELLM, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    content = data["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", content, re.S)
    if not m:
        raise ValueError("no json")
    obj = json.loads(m.group(0))
    for k in ("topic", "view", "practice"):
        obj[k] = str(obj.get(k, "")).strip()
    if not all(obj.values()):
        raise ValueError("empty fields")
    return obj


def fallback():
    # rotating fallback topics
    items = [
        {"topic":"VLM后训练","view":"观点：VLM 的能力瓶颈越来越来自数据对齐与评测，而不只是视觉编码器规模。争议：通用 VLM 指令微调是否会损伤细粒度视觉感知。","practice":"做 VLM 微调时保留纯视觉/OCR/图表子集回归，避免通用对话数据冲掉感知能力。"},
        {"topic":"合成数据","view":"观点：合成数据能快速补齐指令覆盖面。争议：模型自生成数据会放大风格偏差和事实错误，长期可能导致分布坍缩。","practice":"合成数据只作补充，必须混入真实数据并做去重、事实抽检、难度分层。"},
        {"topic":"偏好优化","view":"观点：DPO/变体降低了 RLHF 工程复杂度。争议：离线偏好优化是否足够处理多轮、工具调用等复杂行为。","practice":"先用 DPO 跑通偏好闭环；复杂 agent 行为再考虑在线反馈或过程监督。"},
        {"topic":"评测可信度","view":"观点：公开 benchmark 对回归有用。争议：榜单分数与真实用户任务成功率经常不一致，存在过拟合基准风险。","practice":"固定内部任务集（含失败案例）作为发布门槛，公开榜单只做参考。"},
    ]
    idx = datetime.date.today().toordinal() % len(items)
    return items[idx]


def load_log():
    if os.path.exists(LOG):
        return json.loads(open(LOG).read())
    return []


def save_log(items):
    open(LOG, "w").write(json.dumps(items, ensure_ascii=False, indent=2) + "\n")


def append_html(entry):
    html = open(HTML).read()
    row = f"""      <tr>
        <td>{entry['date']}</td>
        <td>{html_escape(entry['topic'])}</td>
        <td>{html_escape(entry['view'])}</td>
        <td>{html_escape(entry['practice'])}</td>
      </tr>
      <!-- VIEW_LOG_ROWS -->"""
    if "<!-- VIEW_LOG_ROWS -->" not in html:
        raise SystemExit("marker not found")
    open(HTML, "w").write(html.replace("      <!-- VIEW_LOG_ROWS -->", row))


def html_escape(s):
    return s.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")


def main():
    today = datetime.date.today().isoformat()
    items = load_log()
    if items and items[-1].get("date") == today:
        print("already updated today")
        return
    try:
        entry = call_llm()
        entry["source"] = "llm-draft"
    except Exception as e:
        entry = fallback()
        entry["source"] = f"fallback:{e.__class__.__name__}"
    entry["date"] = today
    items.append(entry)
    save_log(items[-200:])
    append_html(entry)
    print("added", today, entry["topic"], entry["source"])


if __name__ == "__main__":
    main()

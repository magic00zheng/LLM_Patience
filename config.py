# config.py
# -*- coding: utf-8 -*-

"""
Mechanical simulation config (prototype).
Teacher LLM explains concepts; Student always replies "不懂。";
Judge LLM decides when the dialogue has converged (should stop).
"""

# =========================
# API (OpenAI-compatible)
# =========================
# DeepSeek 常见兼容地址（如你用别的平台代理，把 BASE_URL 改成你的）
#BASE_URL = "https://api.deepseek.com"   # 常见：DeepSeek OpenAI-compatible
#API_KEY = "sk-bdc2d0ef9640499a907c530cb65fc7f0"         # 你的 key

# BASE_URL = "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"   # 常见：DeepSeek OpenAI-compatible
# API_KEY = "68084009-2b8c-4cf4-97ae-7cceee755cfb"         # 你的 key

# =========================
# Experiment
# =========================
EXPERIMENT_NAME = "mechanical_simulation"

# =========================
# Models
# =========================

TEACHER_MODEL = {
    "name": "deepseek-chat",   # 或 "chatgpt"
    "temperature": 0.7,
    "max_tokens": 800,
}

JUDGE_MODEL = {
    "name": "deepseek-chat",   # 或 "chatgpt"
    "temperature": 0.0,
    "max_tokens": 300,
}

# =========================
# Dialogue control
# =========================
JUDGE_WINDOW = 6
STOP_CONF_THRESHOLD = 0.75

# 工程安全护栏（避免 judge 输出坏了导致无限循环）
#MAX_WALL_TIME_SEC = 180  # 3分钟
MAX_TURNS_SOFT_GUARD = 80  # “软护栏”：不是实验定义，但防止极端情况烧钱

# =========================
# Student
# =========================
STUDENT_REPLY = "不懂。"

# =========================
# Paths
# =========================
DATA_DIR = "data"
OUTPUT_DIR = "output/mechanical_simulation"
#CONCEPT_FILE = "science_concepts.jsonl"   # 第一次
#CONCEPT_FILE = "engineering_concepts.jsonl" #第二次
#CONCEPT_FILE = "science_concepts.jsonl"   #第三次
CONCEPT_FILE = "technology_concepts.jsonl"
RUN_ID = 4



# # 创建 图生视频 任务
# curl -X POST https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks \
#   -H "Content-Type: application/json" \
#   -H "Authorization: Bearer 68084009-2b8c-4cf4-97ae-7cceee755cfb" \
#   -d '{
#     "model": "ep-20251223203033-4bxlt",
#     "content": [
#         {
#             "type": "text",
#             "text": "无人机以极快速度穿越复杂障碍或自然奇观，带来沉浸式飞行体验  --duration 5 --camerafixed false --watermark true"
#         },
#         {
#             "type": "image_url",
#             "image_url": {
#                 "url": "https://ark-project.tos-cn-beijing.volces.com/doc_image/seepro_i2v.png"
#             }
#         }
#     ]
# }'
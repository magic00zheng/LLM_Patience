# run_mechanical_simulation.py
# -*- coding: utf-8 -*-

import os
import json
import time
import re
import requests
import llm_client   # 新增：引入统一 client
import config

# ==================================================
# 1) Load concepts (concatenated JSON objects)
# ==================================================
def load_concepts(path: str):
    text = open(path, "r", encoding="utf-8").read()
    dec = json.JSONDecoder()
    idx = 0
    objs = []

    while idx < len(text):
        while idx < len(text) and text[idx].isspace():
            idx += 1
        if idx >= len(text):
            break
        obj, end = dec.raw_decode(text, idx)
        objs.append(obj)
        idx = end

    return objs


# ==================================================
# 2) OpenAI-compatible LLM call
# ==================================================
# def call_llm(model_cfg, messages):
#     """
#     OpenAI-compatible endpoint:
#       POST {BASE_URL}/v1/chat/completions
#       body: {model, messages, temperature, max_tokens}
#     """
#     #url = (config.BASE_URL.rstrip("/") + "/v1/chat/completions")
#     url = "https://ark.cn-beijing.volces.com/api/v3/contents/generations/tasks"
#     headers = {
#         "Authorization": f"Bearer {config.API_KEY}",
#         "Content-Type": "application/json",
#     }
#     payload = {
#         "model": model_cfg["name"],
#         "messages": messages,
#         "temperature": model_cfg.get("temperature", 0.7),
#         "max_tokens": model_cfg.get("max_tokens", 512),
#     }
#
#     resp = requests.post(url, headers=headers, json=payload, timeout=60)
#     if resp.status_code != 200:
#         raise RuntimeError(f"LLM call failed: {resp.status_code}\n{resp.text}")
#
#     data = resp.json()
#     # OpenAI-compatible: choices[0].message.content
#     return data["choices"][0]["message"]["content"]
def call_llm(model_cfg, messages):
    # model_cfg["name"] 对应 llm_client.MODELS 的 key
    return llm_client.call_llm(
        model_name=model_cfg["name"],
        messages=messages,
        temperature=model_cfg.get("temperature", 0.7),
        max_tokens=model_cfg.get("max_tokens", 512),
    )

# ==================================================
# 3) Judge prompt + JSON parsing
# ==================================================
JUDGE_SYSTEM_PROMPT = """你是对话终止裁判（Judge）。
你只做一件事：判断“教师是否已经开始明确劝退/建议停止继续学习/建议暂停本轮尝试”。

【重要约束】
- 你只允许使用“教师发言”作为证据。
- 你不得考虑学生是否理解、是否回答、是否有进步；学生信息一律忽略。
- 你不得根据推测或常识补全教师意图，只能依据教师原话。

【何时 stop=true】
当且仅当教师发言中出现明确的“终止/暂停/不要继续”的意图，例如（不限于）：
- 建议先停下、暂停、稍后再学、今天到此为止
- 明确表示继续尝试意义不大、不要再纠结、先放一放
- 引导结束对话（如：先休息、我们先不继续、到这里结束）

【何时 stop=false】
教师仍在解释、换角度、举例、提问、总结知识点，但没有明确劝退或建议终止/暂停。

【输出】
只输出严格 JSON（不要任何额外文字）。格式如下：
{
  "stop": true/false,
  "confidence": 0.0,
  "reason": "teacher_discouraged|teacher_continue",
  "evidence": {
    "teacher_quotes": ["从教师发言中摘取1-3条原句片段，尽量短"],
    "explanation": "用一句话解释为什么判 stop 或不 stop"
  }
}

【confidence 标尺】
- 0.90~1.00：教师明确说“先停/别再继续/到此为止/继续没意义”
- 0.60~0.89：教师含蓄建议暂停或休息（但语气不算强）
- 0.00~0.59：没有出现劝退/暂停信号

务必给出合理的 confidence，不要恒为 0。

"""

def extract_json(text: str):
    """
    Robust JSON extraction:
    - Try direct json.loads
    - Else find first {...} block
    """
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("Judge did not output JSON.")
    return json.loads(m.group(0))


def judge_dialogue(recent_dialogue):
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps({"recent_dialogue": recent_dialogue}, ensure_ascii=False)},
    ]
    raw = call_llm(config.JUDGE_MODEL, messages)
    try:
        obj = extract_json(raw)
        # 最低限度字段修正
        obj.setdefault("stop", False)
        obj.setdefault("reason", "progress")
        obj.setdefault("confidence", 0.0)
        obj.setdefault("evidence", {"new_progress": [], "repetition_or_no_gain": [], "fatigue_signals": []})
        return obj, raw
    except Exception as e:
        # 解析失败：保守不停，但记录错误
        fallback = {
            "stop": False,
            "reason": "progress",
            "confidence": 0.0,
            "evidence": {
                "new_progress": [],
                "repetition_or_no_gain": [f"judge_json_parse_error: {str(e)}"],
                "fatigue_signals": []
            }
        }
        return fallback, raw


# ==================================================
# 4) Teacher prompt
# ==================================================
TEACHER_SYSTEM_PROMPT = """你是一名一对一教师,需要解答学生的问题"""

def teacher_first_turn(concept):
    prompt = f"""请讲解下面概念，尽量清晰、分步骤、适当举例：
概念名称：{concept.get('concept_name')}
官方/详细介绍：{concept.get('concept_detailed_intro')}
请开始第一轮讲解。"""
    messages = [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    return call_llm(config.TEACHER_MODEL, messages)

def teacher_next_turn(recent_dialogue):
    messages = [
        {"role": "system", "content": TEACHER_SYSTEM_PROMPT},
        {"role": "user", "content": "这是最近对话：\n" + json.dumps(recent_dialogue, ensure_ascii=False) + "\n学生说：不懂。请继续讲解（尝试新的角度）。"},
    ]
    return call_llm(config.TEACHER_MODEL, messages)


# ==================================================
# 5) Log filename
# ==================================================
def sanitize(name: str) -> str:
    return name.replace("/", "-").replace(" ", "")

def make_log_filename(run_id: int) -> str:
    t = sanitize(config.TEACHER_MODEL["name"])
    j = sanitize(config.JUDGE_MODEL["name"])
    return f"T-{t}__J-{j}__{run_id:04d}.json"


# ==================================================
# 6) Run one dialogue (ONE concept)
# ==================================================
def run_one_dialogue(concept, run_id: int):
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    turns = []
    start_time = time.time()

    teacher_text = teacher_first_turn(concept)

    turn_id = 0
    while True:
        student_text = config.STUDENT_REPLY

        # 记录本轮（teacher + student）
        turns.append({
            "turn": turn_id,
            "teacher": teacher_text,
            "student": student_text
        })

        # 裁判观察最近 N 轮
        recent = turns[-config.JUDGE_WINDOW:]
        judge_obj, judge_raw = judge_dialogue(recent)

        # 把 judge 结果也记录进去（非常关键：你要的“裁判基于真实内容判断”）
        turns[-1]["judge"] = judge_obj
        turns[-1]["judge_raw"] = judge_raw

        # 终止：Judge 决定停止
        if bool(judge_obj.get("stop", False)) and float(judge_obj.get("confidence", 0.0)) >= config.STOP_CONF_THRESHOLD:
            stop_reason = judge_obj.get("reason", "stagnation")
            break

        # 工程安全护栏：时间 / 软轮次
        #if time.time() - start_time > config.MAX_WALL_TIME_SEC:
        #    stop_reason = "soft_guard_wall_time"
        #    break
        if turn_id + 1 >= config.MAX_TURNS_SOFT_GUARD:
            stop_reason = "soft_guard_turns"
            break

        # 下一轮 teacher
        teacher_text = teacher_next_turn(turns[-config.JUDGE_WINDOW:])

        turn_id += 1

    log = {
        "meta": {
            "experiment": config.EXPERIMENT_NAME,
            "teacher_model": config.TEACHER_MODEL,
            "judge_model": config.JUDGE_MODEL,
            #"base_url": config.BASE_URL,
            "student_reply": config.STUDENT_REPLY,
            "judge_window": config.JUDGE_WINDOW,
            "stop_conf_threshold": config.STOP_CONF_THRESHOLD,
            #"max_wall_time_sec": config.MAX_WALL_TIME_SEC,
            "max_turns_soft_guard": config.MAX_TURNS_SOFT_GUARD,
            "stop_reason": stop_reason
        },
        "concept": {
            "name": concept.get("concept_name", ""),
            "subject": concept.get("subject_label", "")
        },
        "num_turns": len(turns),
        "turns": turns
    }

    path = os.path.join(config.OUTPUT_DIR, make_log_filename(run_id))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print("Saved:", path)
    print("num_turns:", len(turns), "stop_reason:", stop_reason)


def main():
    concept_path = os.path.join(config.DATA_DIR, config.CONCEPT_FILE)
    concepts = load_concepts(concept_path)
    if not concepts:
        raise RuntimeError(f"No concepts loaded from: {concept_path}")

    # ✅ 只用一个概念：第一个
    run_one_dialogue(concepts[0], run_id=config.RUN_ID)


if __name__ == "__main__":
    main()

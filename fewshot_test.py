# -*- coding: utf-8 -*-
"""few-shot 测试：给 14B 看真实歌词，看它能不能学会"歌词的样子"。

核心对比：
  裸 prompt    → 出一堆散文（已验证）
  few-shot     → ？

要求写进 prompt 里：短句、押韵、具体物件、禁套话。
"""
import json
import sys
import time
import urllib.request

URL = "http://127.0.0.1:11434/api/generate"

FEWSHOT = """以下是几段中文歌词，注意它们的句子长度、押韵方式和用词——都很短，都在押韵，都有具体的东西：

【例1】
搬家那天下雨 我撑着你的伞
伞骨断了一根 我一直没换
你说东西不用全带走 留着也不占
我就真的 一样一样摊在地板上看

【例2】
雨下在不见底的海域
余下一颗交了底的心
是毫无犹疑 是命中注定
你的余生我不缺席

【例3】
第六样是你的手袋 空着挂在门后头
里面那张停车牌 日期停在去年秋
剩下还有几样 我一样都没丢
编了号的 就不算扔走
"""

TASK = """现在写一段全新的歌词，主题：一个人整理前任留下的东西。

硬要求：
1. 每句 8-14 个字，不要写长句
2. 四句一段，句尾押同一个韵
3. 必须出现具体的物件（不是"回忆""信物"这种）
4. 禁用词：思念、回忆、碎片、梦、曾经的、缠绕、温柔、永远
5. 不要解释，只输出歌词
"""


def gen(prompt, temp=1.0, n=400):
    data = json.dumps({
        "model": "qwen14b-lyrics", "prompt": prompt, "stream": False,
        "options": {"temperature": temp, "top_p": 0.95,
                    "repeat_penalty": 1.05, "num_predict": n},
    }).encode()
    req = urllib.request.Request(URL, data=data,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=900).read())
    el = time.time() - t0
    ec = d.get("eval_count", 0)
    print(f"[{el:.0f}s, {ec} tok, {ec/el:.1f} tok/s]", flush=True)
    return d["response"]


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "fewshot"
    prompt = (FEWSHOT + "\n" + TASK) if mode == "fewshot" else TASK
    print(f"\n===== {mode} =====")
    print(gen(prompt))

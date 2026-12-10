# -*- coding: utf-8 -*-
"""准备微调数据 —— 让它当"裁缝"，不是当"诗人"。

思路：给它看 2000 首真歌词，让它学会"歌词长什么样"。
不用复杂的指令，就一句 "写一首 X 风格的歌词"，剩下的让它自由。

输出：train.jsonl（trl SFTTrainer 的 messages 格式）
"""
import json
import os
import random
import re
import sqlite3

# 歌词库与输出目录都可用环境变量覆盖（歌词库不在本仓库内）
DB = os.environ.get("LYRICS_DB", r"D:\amo-app\lyrics-db\lyrics.db")
OUT_DIR = os.environ.get("LYRICS_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
OUT = os.path.join(OUT_DIR, "train.jsonl")

# 好歌手全部收；风格要接近，别把说唱/民谣混进来太多
SINGERS = ["薛之谦", "林俊杰", "陶喆", "许嵩", "陈奕迅", "周杰伦", "李宗盛",
           "方大同", "毛不易", "李荣浩", "张学友", "王菲", "邓紫棋", "陈粒",
           "张敬轩", "周传雄", "品冠", "光良", "张信哲", "苏打绿"]

STYLE_HINT = {
    "薛之谦": "卑微苦情，把关系写成交易或表演，自嘲，克制不喊",
    "林俊杰": "深情明亮的男高音情歌，副歌上扬",
    "陶喆": "松弛的 R&B 情歌，口语化，不着急",
    "许嵩": "都市或古风，具体到不像歌词的意象，先退后进",
    "陈奕迅": "都市孤独，平静叙述，克制",
    "周杰伦": "画面感强，节奏错落，口语",
    "李宗盛": "叙事体，讲故事，人生感慨，说白",
    "方大同": "R&B，慵懒，节奏感",
    "毛不易": "白描，克制，写日常细节",
    "李荣浩": "口语化，都市，自嘲",
    "邓紫棋": "情绪浓烈，副歌爆发",
    "陈粒": "意象跳跃，语言锋利，有反转",
}

JUNK = re.compile(
    r"(作词|作曲|编曲|制作人|录音|混音|母带|出品|发行|监制|OP|SP|"
    r"未经许可|不得翻唱|翻唱|版权所有|QQ音乐|网易云|酷狗)")


def clean(lyric):
    out = []
    for line in lyric.split("\n"):
        s = line.strip()
        if not s:
            continue
        if JUNK.search(s):
            continue
        if re.match(r"^[\[【(（].*[\]】)）]$", s):   # [verse] 这类结构标签
            continue
        if len(s) < 2:
            continue
        out.append(s)
    return "\n".join(out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--singers", default=None,
                    help="只训这几个歌手，逗号分隔（如 许嵩）")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--min-len", type=int, default=120)
    ap.add_argument("--max-len", type=int, default=1200)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    con = sqlite3.connect(DB)
    pick = [s.strip() for s in args.singers.split(",")] if args.singers else SINGERS
    rows = []
    for sg in pick:
        got = list(con.execute(
            "SELECT singer, name, lyric FROM songs WHERE singer LIKE ?", (f"%{sg}%",)))
        print(f"  {sg}: {len(got)} 首", flush=True)
        rows.extend(got)
    print(f"原始 {len(rows)} 首", flush=True)

    random.seed(7)
    n = 0
    kept = 0
    with open(args.out, "w", encoding="utf-8") as f:
        for singer, name, lyric in rows:
            if not lyric:
                continue
            body = clean(lyric)
            # 太短没法学结构，太长罕见且吃显存
            if not (args.min_len <= len(body) <= args.max_len):
                continue
            base = singer.split("-")[0].split("&")[0]
            hint = STYLE_HINT.get(base, "中文流行情歌")
            prompt = f"写一首中文歌词，风格：{base}（{hint}）。"
            rec = {"messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": body},
            ]}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
            kept += len(body)
    print(f"写入 {n} 首，正文字数 {kept:,}")
    print(f"文件 {os.path.getsize(args.out)/1e6:.1f} MB")
    print(f"取样：")
    with open(args.out, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 1:
                break
            d = json.loads(line)
            print("  prompt:", d["messages"][0]["content"])
            print("  answer:", d["messages"][1]["content"][:120].replace("\n", " / "))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

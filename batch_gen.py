# -*- coding: utf-8 -*-
"""批量出候选 —— 只要碎片，不管整首通不通。

跑 N 次同一 prompt，全部落盘，之后人工/脚本筛。
关键参数：temp 高一点（1.0-1.15）逼它离开常规路径。
"""
import argparse
import json
import os
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))  # 仓库根目录
MODEL = os.path.join(BASE, "models", "Qwen2.5-7B-Instruct")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("-n", type=int, default=10)
    ap.add_argument("--temp", type=float, default=1.05)
    ap.add_argument("--rep", type=float, default=1.15)
    ap.add_argument("--no-ngram", type=int, default=0)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--adapter", default="out_xusong")
    ap.add_argument("--tag", default="xusong")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, quantization_config=bnb, device_map={"": 0},
        dtype=torch.bfloat16, trust_remote_code=True, use_kernels=False)
    adapter = os.path.join(BASE, args.adapter)
    model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    print(f"LoRA: {adapter}", flush=True)

    text = tok.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)

    out_path = os.path.join(BASE, "data", f"candidates_{args.tag}.jsonl")
    n_ok = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for i in range(args.n):
            t0 = time.time()
            kw = dict(**ids, max_new_tokens=args.max_new, do_sample=True,
                      temperature=args.temp, top_p=0.92,
                      repetition_penalty=args.rep,
                      pad_token_id=tok.eos_token_id)
            if args.no_ngram:
                kw["no_repeat_ngram_size"] = args.no_ngram
            with torch.no_grad():
                out = model.generate(**kw)
            body = tok.decode(out[0][ids["input_ids"].shape[1]:],
                              skip_special_tokens=True).strip()
            f.write(json.dumps({"i": i, "temp": args.temp, "prompt": args.prompt,
                                "text": body}, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += 1
            print(f"[{i+1}/{args.n}] {time.time()-t0:.0f}s  {len(body)}字", flush=True)
    print(f"\n已写入 {out_path}（{n_ok} 条）")
    return 0


if __name__ == "__main__":
    sys.exit(main())

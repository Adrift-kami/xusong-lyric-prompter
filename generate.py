# -*- coding: utf-8 -*-
"""用训好的"裁缝"出候选 —— 要的是碎片，不是成品。

刻意调高 temperature 和 top_p：宁可它胡说，也不要它平庸。
出来的东西由我自己筛，所以不怕乱。

用法：
  python generate.py "写一段关于留着前任东西的歌词"
  python generate.py "写一段关于不敢打电话的歌词" -n 8 --temp 1.15
"""
import argparse
import os
import sys

BASE = os.path.dirname(os.path.abspath(__file__))  # 仓库根目录
MODEL = "Qwen/Qwen2.5-7B-Instruct"


def _find_adapter():
    """优先 out/ 根，退回最新的 checkpoint-*。"""
    root = os.path.join(BASE, "out")
    if os.path.isfile(os.path.join(root, "adapter_model.safetensors")):
        return root
    if os.path.isdir(root):
        cks = [d for d in os.listdir(root) if d.startswith("checkpoint-")]
        if cks:
            cks.sort(key=lambda d: int(d.split("-")[1]), reverse=True)
            return os.path.join(root, cks[0])
    return root


ADAPTER = _find_adapter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--max-new", type=int, default=220)
    ap.add_argument("--rep", type=float, default=1.20, help="重复惩罚（小模型微调后 1.05 会崩循环）")
    ap.add_argument("--no-ngram", type=int, default=3, help="禁止 N-gram 重复，0=关闭")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--adapter", default=None, help="LoRA 目录，默认自动找 out/")
    ap.add_argument("--raw", action="store_true", help="不加载 LoRA，用原模型对比")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0},
        dtype=torch.bfloat16, trust_remote_code=True,
        use_kernels=False)
    if not args.raw:
        adapter = args.adapter or ADAPTER
        if os.path.isdir(adapter):
            model = PeftModel.from_pretrained(model, adapter)
            print(f"（已加载 LoRA: {adapter}）", flush=True)
        else:
            print(f"⚠️ LoRA 目录不存在: {adapter}", flush=True)
    model.eval()

    msgs = [{"role": "user", "content": args.prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt").to(model.device)

    for i in range(args.n):
        gen_kw = dict(
            **ids, max_new_tokens=args.max_new, do_sample=True,
            temperature=args.temp, top_p=0.92,
            repetition_penalty=args.rep,
            pad_token_id=tok.eos_token_id)
        if args.no_ngram and args.no_ngram > 0:
            gen_kw["no_repeat_ngram_size"] = args.no_ngram
        with torch.no_grad():
            out = model.generate(**gen_kw)
        body = tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"\n--------- 候选 {i+1} ---------")
        print(body.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())

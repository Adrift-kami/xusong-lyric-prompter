# -*- coding: utf-8 -*-
"""QLoRA 微调 —— 目标不是"写好词"，是"当裁缝"：能缝出有意外组合的碎片。

8G 显存的关键设置：
  4bit 量化加载（约 4.5G）+ LoRA r=16（约 0.1G）+ 激活重算
  batch=1, grad_accum=8 → 等效 batch 8，显存峰值约 7G

用法：
  python train.py                 # 正常训练
  python train.py --epochs 1      # 只跑一轮（先看能不能跑通）
"""
import argparse
import json
import os
import sys

os.environ.setdefault("HF_ENDPOINT", "https://huggingface.co")

BASE = os.path.dirname(os.path.abspath(__file__))  # 仓库根目录（原为硬编码 D:/amo-app/finetune）
MODEL = "Qwen/Qwen2.5-7B-Instruct"
DATA = os.path.join(BASE, "data", "train.jsonl")
OUT = os.path.join(BASE, "out")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--maxlen", type=int, default=1024)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--data", default=DATA, help="训练数据 jsonl")
    ap.add_argument("--out", default=OUT, help="LoRA 输出目录")
    args = ap.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              BitsAndBytesConfig)
    from trl import SFTConfig, SFTTrainer

    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)

    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0},
        dtype=torch.bfloat16, trust_remote_code=True,
        use_kernels=False)   # Windows 没 triton，必须关，否则 transformers 5.x 直接报错
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model.config.use_cache = False

    lora = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )

    ds = load_dataset("json", data_files=args.data, split="train")
    print(f"样本 {len(ds)} 条", flush=True)

    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=10,
        save_only_model=True,      # 只存 adapter，不存 optimizer（存 82MB 优化器状态时进程会静默死掉）
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        optim="paged_adamw_8bit",
        max_length=args.maxlen,
        dataset_text_field=None,      # messages 格式，交给 chat template
        packing=False,
        report_to=[],
        dataloader_num_workers=0,     # Windows 上多进程会炸
        seed=42,
    )

    trainer = SFTTrainer(
        model=model, args=cfg, train_dataset=ds,
        peft_config=lora, processing_class=tok,
    )

    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"可训练参数 {total/1e6:.1f}M", flush=True)
    print("开始训练…", flush=True)
    trainer.train()
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"已保存 LoRA 到 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

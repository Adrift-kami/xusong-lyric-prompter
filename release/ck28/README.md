---
language:
  - zh
license: apache-2.0
base_model: Qwen/Qwen2.5-7B-Instruct
library_name: peft
tags:
  - qlora
  - lora
  - lyrics
  - chinese
  - songwriting
pipeline_tag: text-generation
---

# 许嵩歌词提词器 · LoRA (Qwen2.5-7B-Instruct, epoch 2)

这是「**许嵩歌词提词器**」项目里挑出来的那个 checkpoint：Qwen2.5-7B-Instruct 上的 QLoRA 适配器，
用 107 首纯许嵩歌词微调，**只做一件事：写"许嵩味"的中文歌词碎片**。

> 它不写完整的歌。它当裁缝——给你有意外组合的句子，人再挑、再改。
> 完整项目（训练脚本、对比实验记录、踩坑、后续出曲流程）：https://github.com/Adrift-kami/xusong-lyric-prompter

## 为什么是 epoch 2 而不是 loss 最低的 epoch 8

同一 prompt 各出 5 条、人读打分（5 个 checkpoint 全部实测）：

| checkpoint | epoch | train loss | 人读可用 | 备注 |
|---|---|---|---|---|
| ck14 | 1 | 2.671 | 0.5 / 5 | 长句口水、古风套话 |
| **ck28（本仓库）** | **2** | **2.151** | **2 / 5** | 最稳；30 条批量测试命中 10 条（33%） |
| ck42 | 3 | 1.693 | 1 / 5 | 开始整首复读《小苹果》 |
| ck56 | 4 | 1.649 | 0.5 / 5 | 400 字不换行的独白、儿歌化 |
| run1 8e | 8 | 0.426 | 3 / 10 | 中英混杂、每句"啦"结尾、乱码 |

**loss 一路降，可用率在第 2 轮见顶。** 过拟合的晚期不是"背训练集"，而是丢掉指令跟随、
滑回底模先验（训练集里根本没有《小苹果》）。

## 用法

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen2.5-7B-Instruct"
tok = AutoTokenizer.from_pretrained("Adrift-Kami/xusong-lyric-lora")
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, "Adrift-Kami/xusong-lyric-lora")

msgs = [{"role": "user", "content": "写一段许嵩风格的歌词"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=300, do_sample=True, temperature=1.05, repetition_penalty=1.15)
print(tok.decode(out[0][ids.shape[-1]:], skip_special_tokens=True))
```

生成参数经验：`temperature 1.05` 是甜点（0.9 以下变乖变平，1.2 以上开始断层）；
`repetition_penalty 1.15–1.20` 压循环；`max_new_tokens 300` 约 25 秒/条（8G 卡）。

## 训练配置

| 项 | 值 |
|---|---|
| 基座 | Qwen2.5-7B-Instruct（4bit 量化加载） |
| LoRA | r=16, alpha=32, dropout=0.05, target=q_proj/k_proj/v_proj/o_proj/gate/up/down |
| 优化 | paged_adamw_8bit, lr 2e-4, batch 1 × grad_accum 8, bf16 + gradient checkpointing |
| 长度 | maxlen 768 |
| 数据 | 107 首纯许嵩歌词（清洗后转 messages 格式，**不随仓库分发**） |
| 硬件 | RTX 4060 Ti 8G + 31.8G RAM；4 epoch ≈ 39 分钟 |

## 已知问题（用它之前先知道）

- **人名漂移**：会冒出"许文强""夏依"这类训练集外的名字（模型在模仿"歌里给角色起名"的习惯）。
  用碎片时**不要连人名一起抄**。
- 偶尔古风套话堆砌（"一盏孤灯照我心"）、名句拼贴（"抽刀断水""大江东去"）。
- 段落结构不稳定：400 字不换行的情况在后面的 epoch 更常见（本 checkpoint 较少）。
- 只在 300 token 的短片段上验证过，长文本没有系统测。

## 版权与边界

- 训练数据是**许嵩的歌词作品**，版权归原作者及版权方所有；本适配器不包含训练数据原文，也不复现完整歌词。
- 仅用于个人学习与创作辅助。**生成结果不能当原创素材直接发表**，最终词应由人来写。
- 基座 Qwen2.5-7B-Instruct 为 Apache-2.0；本适配器的使用同样按 Apache-2.0 提供，但不对生成内容的合规性作任何担保。

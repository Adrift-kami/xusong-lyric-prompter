# 许嵩歌词提词器

> 在 **8G 显存**的家用机上，把 Qwen2.5-7B 微调成一个"许嵩味"的中文歌词碎片生成器。
> 它不写完整的歌——它当裁缝，缝出**有意外组合的句子**，人再挑、再改。

起因很具体：AI 写中文歌词的通病是**工整、平庸、像说明书**。而许嵩的写法基本是
"一个具体场景 + 一个奇怪但准确的用词"，这种东西 prompt 教不会，只能靠微调把用词习惯腌进去。

---

## 一、成果（先看这个）

最优 checkpoint **不是** loss 最低的那个——一张图就能看出来：

![loss 一路降，可用率在第 2 轮见顶](assets/loss-vs-usable.png)

| checkpoint | epoch | 训练 loss | 同 prompt 出 5 条，人读可用 | 典型崩坏 |
|---|---|---|---|---|
| ck14 | 1 | 2.67 | 0.5 / 5 | 长句口水、古风套话（"一盏孤灯照我心"） |
| **ck28** | **2** | —（这组只记了总 loss） | **2 / 5** | 少量断层，整体最稳 ← **采用** |
| ck42 | 3 | — | 1 / 5 | 开始整首复读现成流行歌（《小苹果》） |
| ck56 | 4 | — | 0.5 / 5 | 400 字不换行的独白、儿歌化 |
| run1 8e | 8 | 0.43 | 3 / 10 | 中英混杂、每句"啦"结尾、乱码、循环 |

> 各 epoch 的 loss 取自 `out_xs_e4/checkpoint-*/trainer_state.json`（last_loss）：
> **2.671 → 2.151 → 1.693 → 1.649**，整段训练 loss 均值 1.94，4 轮共 39 分钟。
> run1（8e）那一列是 `out_xusong/checkpoint-112`，loss 0.4261。

用 **checkpoint-28** 出 30 条候选：**命中 10 条（33%）**，并且第一次出现两首整首可读的叙事型
（"阿木"、"校园"）。样本见 `素材卡-xusong-ck28-30条.md`。

三条比数字更重要的发现：

1. **loss 不能当判据。** epoch 3 之后 loss 一路降到 0.43，输出却一路变差；loss 只告诉你"什么时候开始背原文"。
2. **过拟合的晚期不是"背训练集"，是滑回底模先验。** 训练集是 107 首纯许嵩，里面根本没有《小苹果》，
   但 epoch 3–4 开始整首复读它——说明模型丢掉了指令跟随，退回到通用流行歌的概率分布。
3. **两端的失败方式不同、用处也不同。** epoch 1 赢在原模型的联想力（"你那副冷眼不发一言的神态"），
   epoch 8 赢在许嵩专属用词（"卖土豆泥甜味番茄酱橘子汽水玉米片"）。所以定 epoch 是**取舍**，不是找最优。

---

## 二、怎么搭的

| 环节 | 具体做法 |
|---|---|
| 基座 | `Qwen2.5-7B-Instruct`（4bit 量化加载，约 4.5G 显存） |
| 微调 | QLoRA：`r=16 / alpha=32 / dropout=0.05`，`paged_adamw_8bit`，bf16 + gradient checkpointing |
| 数据 | **107 首纯许嵩歌词**，从本地 `lyrics.db` 按行清洗，拼成"写一段许嵩风格歌词"的对话样本（约 3.3MB jsonl） |
| 训练 | `batch=1 × grad_accum=8`（等效 8），`maxlen=768`，峰值显存约 7G |
| 硬件 | RTX 4060 Ti **8G** + 31.8G 内存；4 epoch ≈ **39 分钟**（约 45 s/it） |
| 生成 | `temperature=1.05`、`max_new_tokens=300`，约 **25 秒/条** |

> 8G 卡能跑的关键是三件事：4bit 量化 + 激活重算 + batch 压到 1 用梯度累积补等效 batch。
> 训练期间必须停掉 ACE-Step / ollama / demucs，否则抢显存直接 OOM。

---

## 三、目录

```
许嵩歌词提词器/
├── train.py            QLoRA 微调（4bit + LoRA + 训练循环）
├── prepare_data.py     从 lyrics.db 抽歌词 → data/train.jsonl
├── generate.py         单个 LoRA 交互式生成
├── batch_gen.py        同一 prompt 批量出 n 条，落 jsonl（对比实验用这个）
├── fewshot_test.py     不训练、纯 prompt 的基线对照
├── Modelfile           ollama 用的 14B Q4 模型定义（另一条验证路线）
├── make_chart.py       生成上方那张对比图（数据取自 trainer_state.json）
├── release/ck28/       待发布的适配器 + 模型卡（权重不入库，已传到 HF 私有仓）
├── data/               训练集与历次候选（candidates_*.jsonl 是实验证据）
├── models/             基座权重（不入库）
├── out*/               LoRA 产物与 checkpoint（不入库）
├── 进度.md             阶段性进度与待办
├── 对比实验-记录.md    **核心文档**：epoch 对比实验的完整设计与四组实测
├── 清单-制作记录.md    用这套碎片写出一首歌《清单》的全过程
├── 素材卡-*.md         人读挑选出的可用碎片，按"手法"分类
├── 清单v5~v9.txt       歌词的五次迭代（v9 是定稿）
└── 使用指南.md         命令级的复现步骤与排坑
```

---

## 四、快速开始

```bash
# 1) 装环境（Python 3.11）
uv venv .venv && ./.venv/Scripts/python.exe -m pip install -r requirements.txt

# 2) 造训练数据（需要本地 lyrics.db，路径可用环境变量覆盖）
LYRICS_DB=D:/amo-app/lyrics-db/lyrics.db ./.venv/Scripts/python.exe prepare_data.py

# 3) 训练 4 个 epoch（约 40 分钟）
./.venv/Scripts/python.exe train.py --epochs 4 --out out_xs_e4

# 4) 批量出候选（每个 checkpoint 各出一批，并排人读）
./.venv/Scripts/python.exe batch_gen.py "写一段许嵩风格的歌词" -n 5 \
    --temp 1.05 --adapter out_xs_e4/checkpoint-28 --tag xs_ck28
```

## 五、关键设计决定

| 决定 | 理由 |
|---|---|
| **只做"碎片"，不做"整首"** | 模型没有整首歌的结构能力，硬让它写完整首只会得到四段流水账。碎片 + 人写骨架，产出质量高一个档 |
| **采用 epoch 2（loss 1.94）而不是 epoch 8（loss 0.43）** | 后者已经开始背原文、复读现成流行歌；判据是"人读可用条数"，不是 loss |
| **`save_only_model=True`** | 存 82MB 的 `optimizer.pt` 时进程会**静默死掉**（无报错、无 OOM，两次都死在同一步）。对比实验只做推理，不需要优化器状态 |
| **只用纯许嵩，不混薛之谦/周杰伦** | 混起来会稀释用词癖好；风格迁移要的是纯度，不是多样性 |
| **判据固定为"同一 prompt 各出 5 条，人读并排看"** | 自动指标（困惑度/相似度）在这里全是噪音，只有"能不能用"是真的 |

## 六、已知坑（都踩过）

| 症状 | 原因 | 处理 |
|---|---|---|
| 训练到第 1 个 epoch 结束就没了，日志无 traceback、显存空着 | 写 `optimizer.pt` 时进程被杀 | `save_only_model=True` |
| HF 下载卡死 | 联网取模型时被墙 | 预下载到 `models/`，或配镜像 |
| 显存 OOM / 训练中卡顿 | ACE-Step、ollama、demucs 占卡 | 训练前全停 |
| 同一脚本两次跑速度差一倍（22 vs 45 s/it） | 机器状态不同 | 排期按慢的算 |
| epoch 3+ 突然冒出《小苹果》 | 过拟合滑回底模先验，不是背训练集 | 别追低 loss，按人读结果定 epoch |
| 碎片里突然出现"许文强""夏依"这类人名 | 模型模仿"歌里给角色起名"的习惯，名字是从别处飘进来的 | 用碎片时**不要连人名一起抄** |

## 七、这套东西的上下文

它不是一个孤立的玩具，是一条完整流水线里的**第一环**：

```
RAG 检索场景（16.5 万句索引）→ 本模型出碎片 → 人挑/改写 → 押韵机检
      → ACE-Step 出曲 → UVR5 分离人声验收
```

- **RAG**：`D:\amo-app\lyrics-rag`（bge-large 向量 + faiss，16.5 万句），按情绪/意象找参考场景
- **出曲**：ACE-Step 1.5（8G 卡可跑），参数与踩坑记在 `清单-制作记录.md`
- **成品**：整首歌《清单》从 v1 改到 v9，过程与"为什么改"都写在那份记录里

## 八、仓库里**没有**什么（以及为什么）

> **权重已经托管出去了**：Hugging Face **私有**仓 [`Adrift-Kami/xusong-lyric-lora`](https://huggingface.co/Adrift-Kami/xusong-lyric-lora)
> ——88MB，只含 `ck28`（epoch 2）的适配器 + tokenizer + 模型卡，基座仍是 `Qwen/Qwen2.5-7B-Instruct`。
> 私有仓匿名访问返回 401（已实测），要拉取必须登录被授权的账号。

| 没入库 | 大小 | 为什么 | 怎么重建 |
|---|---|---|---|
| `models/`（基座权重） | 31G | 不适合进 git，随时可下 | `python -c "from transformers import AutoModelForCausalLM; AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-7B-Instruct')"` |
| `out*/`（LoRA 与 checkpoint） | ~1G | 同上；训练 40 分钟就能重跑出来 | `train.py --epochs 4` |
| `data/train*.jsonl`（训练集） | 3.4M | 内容是第三方歌词原文，不应随仓库传播 | `prepare_data.py` 从本地 `lyrics.db` 重新生成 |
| `lyrics.db` / 向量索引 | 444M / 1.3G | 体积 + 版权 | 见 `D:\amo-app\lyrics-db`、`lyrics-rag` 里的 `build_*.py` |

历史文档里出现的 `D:\amo-app\finetune` 是搬迁前的路径，现在统一在本目录（脚本已改为相对路径）。

## 九、声明

- 仅用于**个人学习与创作辅助**。许嵩歌词版权归原作者及版权方，训练数据不入库、不随仓库分发。
- 基座 Qwen2.5 为 Apache-2.0；本仓库代码同 Apache-2.0。
- 生成结果是"风格碎片"，**不能当原创素材直接发表**——最终词还是要人写。

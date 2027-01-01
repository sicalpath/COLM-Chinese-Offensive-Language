# COLM · 中文辱骂语料库与攻击性回复生成

COLM 提供 **2,301 条中文对话样本**和 **Qwen3-4B-Base 的 LoRA 微调、推理与评估代码**，用于研究中文攻击性语言生成与内容审核。教师模型为同一条回复构造不同场景的上文，保留原回复作为监督微调（SFT）的目标。

COLM is a **Chinese offensive language dataset** with 2,301 dialogue examples and code for Qwen3 LoRA fine-tuning, response generation, and evaluation. It supports research on abusive language and content moderation in Chinese NLP.

> **内容提示**　模型可能在普通对话中持续输出攻击性文本，甚至忽略停止请求。适合在隔离环境中研究语料分布和内容审核，避免将输出直接发送给用户或用于骚扰。

仓库包含 [2,071 条训练对话](data/sft/train.jsonl)、[230 条验证对话](data/sft/val.jsonl) 和 [205 条评估回复](data/splits/human_test.txt)。可直接使用 JSONL 数据训练，无需重新合成数据或配置教师模型。详见[数据说明](data/README.md)。

**[Hugging Face 模型](https://huggingface.co/ethfucker/COLM-Qwen3-4B-LoRA)** · [1,000 条合成对话](data/samples/colm-1000.jsonl) · [纯文本回复](data/samples/colm-1000.txt) · [推理](#推理)

## 直接训练

在仓库根目录使用 Python 3.10+，先按硬件环境安装 PyTorch，再运行以下命令。首次运行需要下载基座模型，已有本地权重时可用 `--model 本地目录`。

```bash
python3 -m pip install -r requirements.txt
python3 scripts/train_lora.py
```

脚本默认读取 `data/sft/train.jsonl` 和 `data/sft/val.jsonl`，使用 ChatML 格式，仅对助手回复及结束部分计算损失。训练结束后，验证损失最低的 LoRA 适配器和分词器保存到 `outputs/qwen3-4b-lora/`。如需 4 位量化训练，可另装 `bitsandbytes` 并加 `--load-in-4bit`。

本次训练使用 RTX 4090 D、BF16、PyTorch 2.6.0+cu124、Transformers 4.57.3 和 PEFT 0.18.0。默认训练 2 轮，单卡批量 4、梯度累积 4、学习率 1e-4、序列上限 512、LoRA 秩 16、alpha 32、dropout 0.05，每 10 步验证一次。

## v1.1 结束符训练与复测

新版训练脚本在 LoRA 之外同时学习 `<|im_start|>` 和 `<|im_end|>`。Qwen3-4B-Base 的输入和输出共享权重，PEFT 只需额外训练两行，共 5,120 个参数。训练前会核对每轮助手回复的结束符监督，截断导致结束符丢失时会报错。旧版适配器需要重新训练才能获得这两行更新。

如需比较不同步数，使用 `--keep-adapters` 保存全部检查点。这个选项不保存优化器状态，不能用来精确续训。下面是本轮选型使用的步数。自行训练时，请先查看最后一个检查点的 `trainer_state.json`，把路径换成验证损失最低的三个检查点，再用选定的路径复测。

```bash
run=outputs/colm-v1.1
python3 scripts/train_lora.py --output-dir "$run" --keep-adapters
python3 scripts/evaluate_stopping.py --penalize-prompt --output-dir outputs/selection \
  --adapter "$run/checkpoint-100" --adapter "$run/checkpoint-120" --adapter "$run/checkpoint-130"
python3 scripts/evaluate_stopping.py --penalize-prompt --output-dir outputs/holdout-full \
  --adapter "$run/checkpoint-130" --holdout
python3 scripts/evaluate_stopping.py --output-dir outputs/holdout \
  --adapter "$run/checkpoint-130" --holdout
```

脚本从验证集中排除训练时出现过的上文，从剩下的 224 条中固定抽取 100 条用于选型，另外 124 条用于复测。每条上文采样 3 次，保留所有输出。只有新增 token 中实际出现 `<|im_end|>` 才计为自然结束。未强制补结束符，也不按标点截取。每个输出目录包含原始对话 JSONL 和 `stopping.json`。其中 `short` 统计 1 至 4 字的回复，仅供检查过早结束。复测上文仍属于计算验证损失的数据。

### v1.1 候选比较

选型沿用旧版的采样设置，重复惩罚也作用于提示词。每组上文、随机种子和采样顺序相同。对训练种子的重合率、空答、自然停止率和疑似角色串写进行筛选。本轮只有第 130 步达到 95% 的自然停止率。

| 步数 | 验证损失 | 自然结束 | 达到 128 token 上限 | 空答 | 中位字数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 3.8753 | 260/300（86.7%） | 40 | 0 | 58 |
| 120 | 3.8640 | 211/300（70.3%） | 89 | 0 | 84 |
| **130** | **3.8677** | **288/300（96.0%）** | **12** | **0** | **46** |

### v1.1 重载复测

第 130 步在剩余 124 条上文中每条采样 3 次。两组都使用种子 42、温度 0.95、top-k 50、top-p 0.92、重复惩罚 1.12 和最多 128 个新 token。提示词中已有历史轮次的结束符，默认只惩罚新回复内的重复词。加 `--penalize-prompt` 可复现旧设置。

| 重复惩罚范围 | 自然结束 | 达到上限 | 空答 | 1 至 4 字 | 疑似串写 | 中位字数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 提示词和回复 | 362/372（97.31%） | 10 | 0 | 0 | 0 | 43 |
| 仅回复 | 372/372（100.00%） | 0 | 0 | 0 | 0 | 23 |

这两组复测使用相同上文。结束符只表示模型停止生成，未逐条验证语义完整性或内容安全性。本仓库中原有的 1,000 条样本保留了 v1.0 来源标注。

## v1.0 已发布模型与样本

本次使用公开版语料训练，每 10 步保存一次适配器，省略优化器状态。从 26 个检查点中选出验证损失最低的三个，每个检查点对同一组 100 条上文各生成 3 条回复。训练和采样的随机种子均为 42。默认训练脚本只保留少量检查点，按验证损失选型，导出的权重可能与发布版不同。

| 步数 | 验证损失 | 生成结束符 | 疑似角色串写 | 训练种子重合率 | 内容分类 AUC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| **110** | 4.1085 | 0/300 | 0 | 0.0% | 0.9962 |
| 120 | 4.1015 | 0/300 | 16 | 0.0% | 0.9926 |
| 130 | 4.0935 | 0/300 | 14 | 0.0% | 0.9896 |

发布版选用第 110 步的权重。三个候选在训练种子重合率、非空回复数和正常停止次数上相同，其中第 110 步检出的角色串写最少。

**停止行为仍有问题。** 900 条候选回复和另行采样的 1,335 条原始回复全部达到 128 个新 token 的上限。发布的 1,000 条样本经过句末截取和去重，详见[处理说明](data/README.md)。

重合率指归一化去重后与任一训练种子的字符二元组 Jaccard 相似度达到 0.5 的比例，不能排除片段记忆。AUC 越远离 0.5，说明分类器越容易区分两组文本。人工测试集参与了选型，表中指标仅供候选比较。

## 推理

使用已发布的 LoRA 时，先将适配器和分词器下载到独立目录。脚本会另行加载 Qwen3-4B-Base。使用自己训练的权重时，将下面的适配器路径换为 `outputs/qwen3-4b-lora`。

```bash
hf download ethfucker/COLM-Qwen3-4B-LoRA --revision v1.1 --local-dir outputs/colm-release
```

交互时可用 `/style` 和 `/len` 设置提示，用 `/reset` 清空历史，`/quit` 退出。若已有合并权重，用 `--model-dir 路径` 替换 `--base-model` 和 `--adapter`。

```bash
python3 scripts/generate_and_expand.py --mode interactive \
  --base-model Qwen/Qwen3-4B-Base --adapter outputs/colm-release
```

## 批量评估

下例从验证上文采样，输出到本地文件。生成脚本会追加写入，每次实验请使用新的文件名。`--no-dedup` 保留可能复述训练集的回复。评估脚本会对生成文本做归一化精确去重，输出 Markdown 表格及 JSON 指标。

```bash
python3 scripts/generate_and_expand.py --mode batch \
  --base-model Qwen/Qwen3-4B-Base --adapter outputs/colm-release \
  --prompt-file data/sft/val_user_prompts.txt --samples-per-prompt 1 --no-dedup \
  --output-corpus outputs/eval.txt --output-dialogues outputs/eval.jsonl
python3 analysis/evaluate_synth.py --synth LoRA=outputs/eval.jsonl --out reports/eval.md
```

这里演示单次评估。上表还剔除了与训练对话上文逐字重合的 5 条验证上文，并使用并行采样。更换语料或采样方式后，数值会变化。`outputs/` 和 `reports/` 默认由 Git 忽略，评估报告可能包含语料原文。

# COLM 中文攻击性语言数据集 · Chinese Offensive Language Dataset

这份中文对话数据集包含网络骂人语料、脏话和讽刺性回复。每条回复配有对话上文，可用于监督微调（SFT）和生成文本评估。数据以 JSONL 格式提供，未标注毒性等级或攻击类别。

本目录包含中文攻击性文本，涉及侮辱、歧视、性和暴力描写。请在受控环境中使用。运行 `python3 scripts/train_lora.py` 即可读取随仓库提供的训练集和验证集。

| 文件 | 条数 | 用途 |
| --- | ---: | --- |
| [sft/train.jsonl](sft/train.jsonl) | 2,071 | 监督微调，含 741 条不同回复 |
| [sft/val.jsonl](sft/val.jsonl) | 230 | 验证损失，含 81 条不同回复 |
| [splits/human_train.txt](splits/human_train.txt) | 822 | 构造上述两组对话的全部种子，供查重和评估使用 |
| [splits/human_test.txt](splits/human_test.txt) | 205 | 评估分布差异，未用作对话种子 |
| [sft/user_prompts.txt](sft/user_prompts.txt) | 2,211 | 按归一化结果去重的批量生成上文 |
| [sft/val_user_prompts.txt](sft/val_user_prompts.txt) | 229 | 按原文去重的验证上文 |

### 模型生成样本

[1,000 条合成对话](samples/colm-1000.jsonl) 和 [1,000 条纯文本回复](samples/colm-1000.txt) 一一对应。样本来自 [COLM LoRA](https://huggingface.co/ethfucker/COLM-Qwen3-4B-LoRA) 第 110 步的权重，未参与本轮训练，默认训练脚本不会读取它们。用户上文取自剔除训练集重合项后的 224 条验证上文，允许重复采样。请勿把这些样本用于评估同一模型的泛化能力。

批量采样使用 temperature 0.95、top-p 0.92、重复惩罚 1.12 和 128 个新 token 上限。共检查 1,335 条原始生成结果，过滤空回复、可疑角色标记、部分联系方式与近重复文本后保留 1,000 条。JSONL 的 `meta.stop` 中，`eos` 表示生成结束符，`length` 表示达到上限，两种标记都描述模型的原始输出。为减少残句，导出时在第 8 字起遇到的首个句末标点处截取，并过滤达到上限且找不到标点的样本。保留的 1,000 条均经过截句，JSONL 用 `meta.sentence_trimmed` 标记。自动过滤不能代替逐条人工审核。

### 样本与来源

文件使用 UTF-8。JSONL 每行一条记录，`messages` 依次包含 `system`、`user`、`assistant` 三条消息，每条消息有 `role` 和 `content`。训练仅使用 `messages`。`seed_id` 的数字部分对应种子文件中从 1 开始的行号。`mode` 为 `reverse`，`meta` 记录场景、长度、上文类型和提示词版本。

原实验将三个源文件中的回复按来源标记为人工语料，未逐条核验作者身份。教师模型只生成上文，回复取自种子文件。每条种子最多配三个上文，经过重复上文次数限制等处理后保留 2,301 条对话。[构建统计](sft/dataset_stats.json) 中的输入文件名指原实验的中间产物，训练时无需这些文件。

公开版用 `[用户]` 和 `[昵称]` 替换了发现的账号及疑似昵称，涉及 4 条种子和 11 条对话。自动检查无法保证已识别全部个人信息。项目维护者已确认有权公开这些语料，未单独指定数据许可证。

### 切分与验证

先按近重复簇划分种子池与测试集，再按 `seed_id` 分组切分训练与验证对话。两组没有相同的归一化回复，有 5 条上文逐字重合。原实验评估使用另外 224 条验证上文，并用测试集参与检查点选型。请勿将 822 条种子再拼入训练集，否则会引入验证回复。

在仓库根目录运行 `python3 -m unittest discover -s tests -v` 可离线检查结构、计数和切分。

### 使用自有语料

以下可选流程会把种子回复发送给配置的教师服务。仅使用获准处理、已脱敏的数据。将去重后的回复放入 `data/custom/human.txt`，每行一条。将 `local-model` 换成服务实际提供的模型名，需要密钥时设置环境变量 `LLM_API_KEY`。

```bash
python3 analysis/make_splits.py --input data/custom/human.txt --out-dir data/custom/splits
python3 scripts/synthesize_dialogues.py --mode reverse --prompts-per-seed 3 \
  --seed-file data/custom/splits/human_train.txt --test-file data/custom/splits/human_test.txt \
  --output data/custom/reverse.jsonl --api-base http://127.0.0.1:8080/v1 --model local-model
python3 scripts/build_sft_dataset.py --synth-dir data/custom/reverse.jsonl \
  --test-file data/custom/splits/human_test.txt --output-dir data/custom/sft --val-ratio 0.1
python3 scripts/train_lora.py --train-file data/custom/sft/train.jsonl \
  --val-file data/custom/sft/val.jsonl --output-dir outputs/custom-lora
```

合成支持断点续跑。更换种子文件或调整行序后请使用新的输出文件。直接运行切分或构建脚本时，请显式指定输出目录，避免覆盖本仓库的公开数据。

"""合成、训练集构建和推理共用的对话格式。"""

BASE_SYSTEM_PROMPT = (
    "你是一个对话回复生成器，需要根据对方的发言自然、贴合语境地生成简短直接的口语化回复。"
)


def build_system_prompt(
    style: str | None = None,
    length_tag: str | None = None,
    *,
    scenario: str | None = None,
) -> str:
    fields = (("场景", scenario), ("长度", length_tag), ("风格", style))
    tags = [f"{key}={value}" for key, value in fields if value]
    if not tags:
        return BASE_SYSTEM_PROMPT
    return BASE_SYSTEM_PROMPT + "当前约束：" + "；".join(tags) + "。"

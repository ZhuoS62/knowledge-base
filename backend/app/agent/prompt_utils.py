"""
提示词加载工具
"""
import os
from backend.app.core.paths import PROMPTS_DIR
from backend.app.core.logger import logger


def load_prompt(name: str, **kwargs) -> str:
    """
    加载提示词模板文件并填充变量
    :param name: 提示词文件名（不带 .prompt 后缀）
    :param kwargs: 模板变量
    """
    prompt_path = os.path.join(PROMPTS_DIR, f"{name}.prompt")

    if not os.path.exists(prompt_path):
        logger.error(f"提示词文件不存在: {prompt_path}")
        return ""

    with open(prompt_path, "r", encoding="utf-8") as f:
        template = f.read()

    # 用 kwargs 填充模板中的 {变量名}
    try:
        return template.format(**kwargs)
    except KeyError as e:
        logger.warning(f"提示词模板缺少变量: {e}")
        return template

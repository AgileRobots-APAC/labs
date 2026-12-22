"""The MolmoAct2 base-model files a checkpoint bundles so inference can tell its serving base from the trained one."""

from __future__ import annotations

# All that serving reads from the base: a fine-tune carries its own full weights and normalization stats
BASE_CONFIG_FILES: tuple[str, ...] = (
    "config.json",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
)

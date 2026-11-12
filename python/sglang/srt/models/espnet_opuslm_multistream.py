# Copyright 2026 Haoran Wang
# SPDX-License-Identifier: Apache-2.0
"""Register ESPnet's nine-stream OpusLM architecture, which samples codec.

The text-only bridge lives in espnet_opuslm.py and stays as it is; this is a
separate architecture so a recipe chooses between them by the exported
config.json's ``architectures``, and the two never share a class name.
"""

from espnet2.speechlm.rl.sglang_multistream import (
    OpusLMDialogueMultiStreamForConditionalGeneration,
    OpusLMMultiStreamForConditionalGeneration,
)

EntryClass = [
    OpusLMMultiStreamForConditionalGeneration,
    OpusLMDialogueMultiStreamForConditionalGeneration,
]

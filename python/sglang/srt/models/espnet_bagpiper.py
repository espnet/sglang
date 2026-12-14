# Copyright 2026 Haoran Wang
# SPDX-License-Identifier: Apache-2.0
"""Register the ESPnet library's Bagpiper inference architecture."""

try:
    from espnet3.systems.speechlm.rl.bagpiper.sglang_model import (
        ESPnetBagpiperForCausalLM,
    )
except ImportError:  # ESPnet checkouts from before the move to ESPnet3
    from espnet2.speechlm.model.speechlm.rl.bagpiper.sglang_model import (
        ESPnetBagpiperForCausalLM,
    )

EntryClass = ESPnetBagpiperForCausalLM

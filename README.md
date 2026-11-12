# SGLang + ESPnet

An [SGLang](https://github.com/sgl-project/sglang) integration for ESPnet speech
and audio language models. This fork serves the same ESPnet models as the
[vLLM + ESPnet](https://github.com/espnet/vllm) integration, but on SGLang's
runtime. Its main use is as the rollout engine for ESPnet reinforcement
learning (GRPO with [Miles](https://github.com/radixark/miles)). It also
extends the engine to sample OpusLM's nine delayed codec streams, so RL can
cover speech generation as well as understanding.

The design follows the vLLM pipeline described in
[An Efficient vLLM-Based Inference Pipeline for Unified Audio Understanding and
Generation](https://arxiv.org/abs/2607.02119) (Interspeech 2026), ported to
SGLang. If you use this fork, please cite that work (see [Citation](#citation)).

## Base version

`main` is upstream SGLang **v0.5.21** (`e00930c54`) plus the ESPnet changes
listed below. v0.5.21 has a matching official image,
[`lmsysorg/sglang:v0.5.21`](https://hub.docker.com/r/lmsysorg/sglang/tags?name=v0.5.21)
(amd64 and arm64; CUDA 13.0, PyTorch 2.13), and it is the SGLang image that
Miles `a22fd8241` builds on.

## Supported models

| Model | Backbone | What SGLang runs | SGLang architecture |
| --- | --- | --- | --- |
| `owsm` | ESPnet Transformer / E-Branchformer encoder-decoder | Speech recognition (text decoder) | `ESPnetOWSMForCausalLM` |
| `bagpiper` | Qwen3-8B + Qwen3-Omni audio tower | Audio understanding (QA, transcription) and eight-stream codec speech generation | `ESPnetBagpiperForCausalLM` |
| `opuslm` / `opuslm_dialogue` | OLMo-2-7B / SmolLM2-1.7B | Text output (speech recognition, understanding) | `OpusLMForConditionalGeneration`, `OpusLMDialogueForConditionalGeneration` |
| `opuslm` / `opuslm_dialogue`, multi-stream | same | Nine-stream delayed codec sampling (speech generation) | `OpusLMMultiStreamForConditionalGeneration`, `OpusLMDialogueMultiStreamForConditionalGeneration` |

The model implementations live in ESPnet. Each file in
`python/sglang/srt/models/espnet_*.py` only registers an ESPnet class with
SGLang's model registry:

| SGLang file | ESPnet module |
| --- | --- |
| `espnet_owsm.py` | `espnet2.s2t.rl.sglang_model` |
| `espnet_bagpiper.py` | `espnet2.speechlm.model.speechlm.rl.bagpiper.sglang_model` |
| `espnet_opuslm.py` | `espnet2.speechlm.rl.sglang_model` |
| `espnet_opuslm_multistream.py` | `espnet2.speechlm.rl.sglang_multistream` |

ESPnet's exporters write a `config.json` whose `architectures` field selects one
of these classes. For OpusLM, the text and multi-stream variants are separate
architectures, so a recipe chooses between them through its exporter and the
two never share a class name.

## Changes from upstream SGLang v0.5.21

- `entrypoints/engine.py`, `model_executor/model_runner.py`: `Engine.generate`
  and `Engine.async_generate` accept `input_embeds`, and the model runner keeps
  the dtype a model declares for those embeddings instead of casting to
  bfloat16. ESPnet uses this to pass pre-computed audio and multi-stream prompt
  embeddings and to run FP32 models.
- `models/espnet_*.py`: the four registration files above.

## Installation

Use the `lmsysorg/sglang:v0.5.21` image, or any Python 3.12 / CUDA 13.0
environment, and install this checkout in place of the bundled SGLang:

```bash
git clone https://github.com/espnet/sglang.git
pip install -e "sglang/python"
```

Then add ESPnet (RL branch) and Miles to the same environment:

```bash
git clone https://github.com/whr-a/espnet.git -b rl-espnet espnet
git clone https://github.com/radixark/miles.git miles
git -C miles checkout --detach a22fd824191c64ba7c5d6c531f125406e4ce9cc6
export PYTHONPATH="$PWD/espnet:$PWD/miles:$PYTHONPATH"
```

ESPnet needs its two SGLang v0.5.21 compatibility changes (`7a8e60162`,
`0fac443de`): the OWSM bridge imports the tensor-parallel size from
`sglang.srt.distributed.parallel_state`, and a native weight transfer runs
inside SGLang's `begin_weight_update()` / `end_weight_update()` session.

Install ESPnet's own Python dependencies (for example `ray==2.58.0`,
`sglang-router==0.3.2`, `librosa`, `sentencepiece`) with pip. Do not install
`torchaudio`: it has no release for PyTorch 2.13, and ESPnet's RL path only
uses it for optional data preparation.

## Quickstart: RL rollout from ESPnet

You do not start an SGLang server by hand. ESPnet's RL trainer launches a
persistent SGLang engine, sends it each new policy version, and checks a tensor
digest of the received weights before sampling. Point a recipe at this
checkout and run one command:

```yaml
# excerpt from an ESPnet RL recipe
rollout_backend: sglang
sglang_source: /path/to/sglang          # this repository
rollout_python: /path/to/venv/bin/python
sglang_engine_kwargs:
  attention_backend: torch_native
  sampling_backend: pytorch
```

```bash
python -m espnet2.bin.rl_train --config egs2/owsm_v4/s2t1/conf/rl_miles_wer_1gpu.yaml
```

Recipes for each model are in the ESPnet branch:

| Model | Example recipes |
| --- | --- |
| OWSM v4 | `egs2/owsm_v4/s2t1/conf/rl_miles_wer_*.yaml`, `rl_miles_longform_wer_*.yaml` |
| Bagpiper | `egs2/bagpiper/speechlm1/conf/advanced/rl_west_4gpu.yaml`, `rl_multispeaker_cpwer.yaml`, `rl_speaker_id.yaml` |
| OpusLM / OpusLM-dialogue | `egs2/libritts/speechlm1/conf/rl_opuslm_*.yaml` |

See the [ESPnet RL guide](https://github.com/whr-a/espnet/blob/rl-espnet/espnet2/rl/README.md)
for data preparation, single- and multi-GPU layouts, rewards, and evaluation.

## Validation on v0.5.21

On one H100 (PyTorch 2.13.0+cu130, Ray 2.58.0, Transformers 5.12.1), short
GRPO runs with each model's recipe started the engine, synced weights,
trained, and exited cleanly. Step 1 matched a run on the previous SGLang base
exactly (reward, train/inference log-probability error, loss and gradient
norm); Bagpiper and the nine-stream OpusLM path matched at every step:

| Model / path | Steps | Max per-token log-probability error |
| --- | ---: | ---: |
| OWSM v4, text | 3 | 2.4e-04 |
| OpusLM-dialogue, text | 3 | 1.6e-04 |
| OpusLM-dialogue, nine-stream codec | 2 | 3.0e-03 |
| Bagpiper, audio QA (shared-memory weight sync) | 2 | 1.8e-04 |

Every rollout is checked against a drift gate (`score_tolerance`, 0.03 by
default), and a run stops if the gate is exceeded. These are functional
checks, not quality benchmarks.

## Documentation

- [ESPnet RL guide](https://github.com/whr-a/espnet/blob/rl-espnet/espnet2/rl/README.md)
- [vLLM + ESPnet (serving)](https://github.com/espnet/vllm)
- [Upstream SGLang documentation](README.sglang.md)

## Citation

If you use this work, please cite:

```bibtex
@article{wang2026efficient,
  title={An Efficient vLLM-Based Inference Pipeline for Unified Audio Understanding and Generation},
  author={Wang, Haoran and Tian, Jinchuan and Arora, Siddhant and Watanabe, Shinji},
  journal={arXiv preprint arXiv:2607.02119},
  year={2026}
}
```

## License

[Apache License 2.0](LICENSE). This repository is maintained as an ESPnet fork
of SGLang; the upstream README is preserved in [README.sglang.md](README.sglang.md).

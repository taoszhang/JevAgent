<div align="center">
  <h1>JevAgent: Bringing Decision Models into Agent Systems</h1>
  <div>
    <a href="https://arxiv.org/abs/2612.26255" title="Paper on arXiv"><img src="https://img.shields.io/badge/arXiv-2612.26255-B31B1B" width="116" height="20" alt=""></a>&nbsp;
    <a href="https://huggingface.co/collections/taoszhang/jevagent-6b1bb9b632b1485952849ebf" title="Public checkpoints &amp; SFT dataset on Hugging Face"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF-Models%20%26%20Data-FFD21E" width="128" height="20" alt=""></a>&nbsp;
    <a href="#-quickstart" title="Quickstart"><img src="https://img.shields.io/badge/%E2%9A%A1%20Quickstart-Infer%20%26%20SFT-5B3E90" width="154" height="20" alt=""></a>&nbsp;
    <a href="#-main-results" title="Benchmarks"><img src="https://img.shields.io/badge/%F0%9F%93%8A%20Benchmarks-Results-2E6B5A" width="142" height="20" alt=""></a>&nbsp;
    <a href="LICENSE" title="Code License"><img src="https://img.shields.io/badge/Code-Apache--2.0-blue" width="110" height="20" alt=""></a>&nbsp;
    <a href="https://creativecommons.org/licenses/by-nc/4.0/" title="Weights &amp; Data License"><img src="https://img.shields.io/badge/Weights-CC--BY--NC--4.0-64748B" width="144" height="20" alt=""></a>
  </div>
  <br>
  <img src="assets/highlights.png" width="820" alt="Progress, task success and decision latency">
</div>

**JevAgent** scores candidate actions in a **single forward pass**. The harness executes the selected action and incorporates the next observation. On Crafter, a 27B JevAgent policy selected an action in **0.69 s** on an A800 at batch size one, a **4.52×** speedup over the generative baseline.

---

## 🎬 Demo

<table>
  <tr>
    <th width="50%">Interactive Game — Crafter (Single-Pass Selection)</th>
    <th width="50%">Mobile GUI — Settings Control (Single-Pass Selection)</th>
  </tr>
  <tr>
    <td align="center"><img src="assets/crafter_demo.gif" width="380" alt="Crafter action selection"></td>
    <td align="center"><img src="assets/gui_demo.gif" width="380" alt="Wi-Fi and Bluetooth settings demo"></td>
  </tr>
</table>

<div align="center">
  <img src="assets/overview.png" width="820" alt="Decision head, training stages and environment interaction">
</div>

---

## 🤗 Model Zoo

All released checkpoints load directly via `AutoModel.from_pretrained(..., trust_remote_code=True)` or `jev_agent.load_decision_model(...)`:

| Model | Stage & Domain | Context | Hugging Face Link |
| --- | --- | ---: | --- |
| **JevAgent-Base-27B** | General multimodal decision base (Decision Index Vision `77.42` / Text `68.08`) | `8,192` | [`taoszhang/JevAgent-Base-27B`](https://huggingface.co/taoszhang/JevAgent-Base-27B) |
| **JevAgent-BALROG-SFT-27B** | Shared BALROG 6-game SFT policy | `16,384` | [`taoszhang/JevAgent-BALROG-SFT-27B`](https://huggingface.co/taoszhang/JevAgent-BALROG-SFT-27B) |
| **JevAgent-BALROG-Crafter-RL-27B** | BALROG Crafter RL policy | `16,384` | [`taoszhang/JevAgent-BALROG-Crafter-RL-27B`](https://huggingface.co/taoszhang/JevAgent-BALROG-Crafter-RL-27B) |
| **JevAgent-GUI-SFT-27B** | Mobile GUI SFT policy | `32,768` | [`taoszhang/JevAgent-GUI-SFT-27B`](https://huggingface.co/taoszhang/JevAgent-GUI-SFT-27B) |
| **JevAgent-GUI-RL-27B** | Mobile GUI RL policy | `32,768` | [`taoszhang/JevAgent-GUI-RL-27B`](https://huggingface.co/taoszhang/JevAgent-GUI-RL-27B) |

---

## ⚡ Quickstart

### 1. One-Command Installation

Requires Python `>=3.10` and PyTorch `>=2.6` (a single 80 GB GPU such as A100/A800/H100 is recommended for 27B BF16 inference):

```bash
git clone https://github.com/taoszhang/JevAgent.git
cd JevAgent
python -m pip install -e ".[all]"
# Offline tests use a tiny model and synthetic data.
python -m pytest -q

# Optional (recommended on CUDA GPUs to accelerate linear-attention layers):
pip install flash-linear-attention --no-build-isolation
```

*(For core inference only, `pip install -e .` is sufficient.)*

### 2. Minimal Python Inference

```python
from jev_agent import load_decision_model

model = load_decision_model("taoszhang/JevAgent-GUI-RL-27B")

result = model.decide(
    state="User goal: Open Settings and turn on Wi-Fi.",
    options=[
        'Click "Settings" at [120, 400, 260, 540]',
        "Scroll down",
        "Go home",
        "Wait",
    ],
    instructions="Choose the next operation to advance the user goal.",
    # Optionally provide a screenshot using images=["screen.png"].
)
print(result["choice"], result["choice_index"], result["confidence"])
```

The local loader uses the installed inference code and safetensors weights. The alternative `AutoModel` workflow executes checkpoint code when `trust_remote_code=True`. Review that code and pin a trusted revision before using it.

### 3. Runnable Demos & Benchmark Evaluations

```bash
# 1) Single-step & batch decision demo (supports choice / noul / score outputs)
python examples/quickstart_inference.py --model taoszhang/JevAgent-Base-27B

# 2) Mobile GUI screen candidate grounding & action decision demo
python examples/demo_gui_grounding.py --model taoszhang/JevAgent-GUI-RL-27B

# 3) Interactive Crafter game evaluation (10 test seeds 20000..20009, optional GIF export)
MODEL=taoszhang/JevAgent-BALROG-Crafter-RL-27B \
OUTPUT_DIR=./results/crafter_rl \
bash scripts/eval_crafter.sh --save-gif

# 4) Offline AndroidControl GUI step evaluation
MODEL=taoszhang/JevAgent-GUI-RL-27B \
INPUTS=/path/to/android_control_test.jsonl \
OUTPUT_DIR=./results/android_control_rl \
bash scripts/eval_android_control.sh
```

Use a fresh output directory for each run. The AndroidControl example needs your own test JSONL and screenshots. Each line is a step with a unique ID. For example, with `screen.png` beside the JSONL file, a minimal navigation step looks like this.

```json
{"id":"1","goal":"Go to the home screen.","history":[],"nodes":[],"image":"screen.png","reference":{"action_type":"navigate_home"},"subsplits":["app_unseen"]}
```

Store all screenshots under the JSONL directory or specify `--image-root`. For clicks and long presses, include the visible UI nodes and target coordinates. The [evaluation module](jev_agent/evaluation/android_control_eval.py) accepts raw observations and pre-rendered requests.

The default command runs locally without completing text and app parameters. To compare with full step accuracy, configure a trusted helper. It receives the state and screenshot for those operations. Keep predictions and screenshots out of public commits.

<details>
<summary><b>Click to expand: Local Dynamic-Batching HTTP Server & AndroidControl VLM Parameter Helper</b></summary>

- **Dynamic-batching HTTP server (share 1 GPU across multi-process rollouts):**
  ```bash
  python -m jev_agent.inference.server --model taoszhang/JevAgent-BALROG-Crafter-RL-27B --port 8786 --max-batch-size 8
  ```
- **AndroidControl parameter helper:** When JevAgent selects `input_text` or `open_app`, set `HELPER_BASE_URL=http://127.0.0.1:8000/v1 HELPER_MODEL=Qwen/Qwen3.5-9B` to complete free-form text arguments via an OpenAI-compatible VLM. Use HTTPS for remote helpers. If authentication is required, set `JEVAGENT_HELPER_API_KEY` in the process environment. Pass `--skip-helper` to disable the helper.

</details>

---

## 🛠️ Supervised Fine-Tuning (SFT)

Public SFT decision datasets (`480,434` BALROG steps + `114,100` unique Mobile GUI steps) are hosted at [`taoszhang/JevAgent-SFT`](https://huggingface.co/datasets/taoszhang/JevAgent-SFT) (you can also supply your own training files in the format below; option keys, descriptions and target probabilities must share the same order, and image paths are relative to the subset directory):

```json
{"id":"1","source":"android_control/high","state":"User goal: Go home.","images":["images/screen.png"],"question":{"type":"choice","options":["Go home","Wait"],"option_keys":["1","2"]},"target":[1,0]}
```

Distributed PyTorch `torchrun` + FSDP training scripts read `JevAgent-SFT` (`train.jsonl` + `images/`) directly and automatically export a standalone Hugging Face checkpoint to `OUTPUT_DIR/exported_model`:

```bash
# 1) BALROG 6-game SFT (recipe: configs/sft_balrog_27b.json)
DATA_DIR=/path/to/JevAgent-SFT/balrog \
OUTPUT_DIR=./outputs/jevagent-balrog-sft \
NPROC_PER_NODE=8 \
bash scripts/train_sft_balrog.sh

# 2) Mobile GUI SFT (recipe: configs/sft_mobile_gui_27b.json)
DATA_DIR=/path/to/JevAgent-SFT/mobile_gui \
OUTPUT_DIR=./outputs/jevagent-gui-sft \
NPROC_PER_NODE=8 \
bash scripts/train_sft_mobile_gui.sh
```

<details>
<summary><b>Click to expand: SFT Dataset Layout, TAR Shard Extraction & Multi-Node Training (e.g., 64 GPUs)</b></summary>

- **Dataset download, layout & extraction:** Download [`taoszhang/JevAgent-SFT`](https://huggingface.co/datasets/taoszhang/JevAgent-SFT) and extract image shards (`images-*.tar`) in place under each subset (`balrog/` with `480,434` steps, `mobile_gui/` with `114,100` unique steps) before training:
  ```bash
  huggingface-cli download taoszhang/JevAgent-SFT --repo-type dataset --local-dir ./JevAgent-SFT
  for subset in balrog mobile_gui; do
    for shard in ./JevAgent-SFT/${subset}/images-*.tar; do
      tar -xf "${shard}" -C "./JevAgent-SFT/${subset}"
    done
  done
  ```
- **Multi-node training:** Make the training data directory available at the same path on all nodes (each node resolves local or cached model snapshots automatically; rank 0 writes `OUTPUT_DIR`). Set `NNODES=8 NODE_RANK=<0..7> MASTER_ADDR=<master_ip> MASTER_PORT=29500` on each node (the trainer preserves global `batch_size=512` across arbitrary GPU counts via adaptive token-budget microbatch accumulation).

</details>

---

## 📊 Main Results

Latency measures model decision time after warm-up. GUI scores reflect the performance of each complete system.

### 1. Interactive Game — Crafter (BALROG Protocol, `scripts/eval_crafter.sh`)

| Method / Model | Mean Progress (%) ↑ | Latency / Step (A800) ↓ |
| --- | ---: | ---: |
| AutoMem (Qwen2.5-32B) | `51.36` | — |
| Generative Agent (27B, CoT + RL) | `55.00` | `3.12 s` |
| Claude-Opus-5-Max | `68.18` | — |
| GPT-6-Astra-Max | `76.82` | — |
| **JevAgent-Base-27B** | `34.09` | — |
| **JevAgent-BALROG-SFT-27B** | `59.55` | — |
| **JevAgent-BALROG-Crafter-RL-27B** | **`78.64`** | **`0.69 s` (4.52×)** |

### 2. Mobile GUI — AndroidControl & AndroidWorld ([Table 2](https://arxiv.org/pdf/2612.26255v2#page=7))

| Method / Model | AC-High Overall (%) ↑ | AC-High OOD (%) ↑ | AndroidWorld Success (%) ↑ |
| --- | ---: | ---: | ---: |
| UI-TARS (72B) | `74.70` | — | `46.60` |
| MAI-UI (32B) | `75.50` | — | `73.30` |
| MobileRL (SFT, 9B) | `77.50` | — | `66.20` |
| MobileRL (+RL, 9B) | `73.90` | — | `80.20` |
| **JevAgent-Base-27B** | `69.53` | `68.37` | `62.07` |
| **JevAgent-GUI-SFT-27B** | **`77.75`** | **`76.94`** | `69.83` |
| **JevAgent-GUI-RL-27B** | `77.58` | `76.63` | **`82.76`** |

---

## 📝 Citation

If you find JevAgent useful in your research, please consider citing our paper:

```bibtex
@article{zhang2026jevagent,
  title={JevAgent: Bringing Decision Models into Agent Systems},
  author={Zhang, Tao and Zhang, Ziqi and Ma, Zongyang and Rong, Kang and Yang, Yuxin and Liu, Nian and Li, Bing and Yuan, Chunfeng and Cai, Dongnuan and Sun, Yifan and Rao, Fengyun and Lyu, Jing and Hu, Weiming},
  journal={arXiv preprint arXiv:2612.26255},
  year={2026},
  url={https://arxiv.org/abs/2612.26255}
}
```

---

## 🙏 Acknowledgements & License

- **Acknowledgements:** JevAgent builds upon open-source contributions from [Qwen](https://github.com/QwenLM), [BALROG](https://github.com/balrog-ai/BALROG), [Crafter](https://github.com/danijar/crafter), [AndroidControl](https://github.com/google-research/google-research/tree/master/android_control), and [AndroidWorld](https://github.com/google-research/android_world). We thank the authors for their great work.
- **Code License:** Source code in this repository is released under the [Apache License 2.0](LICENSE) (the Crafter observation wrapper in `jev_agent/harness/crafter.py` is adapted from [BALROG](https://github.com/balrog-ai/BALROG), [MIT notice](THIRD_PARTY_NOTICES.txt)).
- **Weights License:** The public model checkpoints use **CC-BY-NC-4.0** for non-commercial research use, subject to the licenses and terms of the upstream datasets and environments.

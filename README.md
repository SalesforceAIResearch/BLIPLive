<h1 align="center">BLIP-Live (ICLR '27)</h1>

<p align="center">
  <strong>Balancing Timeliness &amp; Firing Precision in Proactive Streaming Video Agents</strong>
</p>

<p align="center">
  <a href="https://bliplive.salesforceresearch.ai/"><img alt="Project Page" src="https://img.shields.io/badge/Project_Page-0969DA?style=for-the-badge"></a>
  <a href="https://arxiv.org/abs/2611.21553v1"><img alt="Paper" src="https://img.shields.io/badge/Paper-A42C25?style=for-the-badge"></a>
  <a href="https://huggingface.co/datasets/Salesforce/BLIP-Live"><img alt="Dataset" src="https://img.shields.io/badge/Dataset-57606A?style=for-the-badge"></a>
  <a href="https://huggingface.co/Salesforce/BLIP-Live"><img alt="Qwen Checkpoint" src="https://img.shields.io/badge/Qwen_Checkpoint-57606A?style=for-the-badge"></a>
  <a href="https://huggingface.co/Salesforce/BLIP-Live-Gemma"><img alt="Gemma Checkpoint" src="https://img.shields.io/badge/Gemma_Checkpoint-57606A?style=for-the-badge"></a>
</p>

<p align="center">
  <a href="https://scholar.google.com/citations?user=K2WBZTwAAAAJ">Kanchana Ranasinghe</a>,
  <a href="https://scholar.google.com/citations?user=U-Uzcs8AAAAJ">Honglu Zhou</a>,
  <a href="https://scholar.google.com/citations?user=YlFKOTkAAAAJ">Dominick Reilly</a>,
  <a href="https://scholar.google.com/citations?user=2_SZkwMAAAAJ&amp;hl=en">Le Xue</a>,
  <a href="https://scholar.google.com/citations?user=v6dmW5cntoMC">Shusheng Yang</a>,
  <a href="https://scholar.google.com/citations?user=hqNhUCYAAAAJ">Juan Carlos Niebles</a>,
  <a href="https://scholar.google.com/citations?user=ImpbxLsAAAAJ">Silvio Savarese</a>,
  <a href="https://scholar.google.com/citations?user=sgBB2sUAAAAJ">Ran Xu</a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#web-evaluation">WEB Evaluation</a> ·
  <a href="#standalone-metrics">Standalone Metrics</a> ·
  <a href="#repository-layout">Repository Layout</a> ·
  <strong><a href="#citation">Citation</a></strong>
</p>

BLIP-Live studies when a streaming video agent should speak and when it should stay silent. **BLIP-Live-780K** provides human annotations for what to say and when to say it. **PAUC-F** measures whether responses arrive on time and how often the agent fires usefully.

This repository provides the standalone scorer and a streaming evaluation harness, with Qwen and Gemma examples for the WEB split of ProactiveVideoQA.

<a name="installation"></a>

## ⚙️ Installation

From the repository root, use [uv](https://docs.astral.sh/uv/) to install the package and run the offline tests.

```bash
uv sync
uv run python -m unittest discover -s tests -v
```

For model generation and API judging, install the harness dependencies in a CUDA environment.

```bash
uv sync --extra harness
```

<a name="web-evaluation"></a>

## 🎬 WEB Evaluation

Download the [ProactiveVideoQA dataset](https://huggingface.co/datasets/wangyueqian/ProactiveVideoQA) and use its released 2 FPS WEB videos. Authenticate to Hugging Face with `hf auth login` or `HF_TOKEN` after obtaining access to the models in the example configs. Weights download on first use.

Set `OPENAI_API_KEY` before running the examples. Each launcher generates predictions, makes paid judge API calls, and reports PAUC and PAUC-F.

```bash
bash examples/run_web_qwen.sh /path/to/WEB outputs/qwen_web
bash examples/run_web_gemma.sh /path/to/WEB outputs/gemma_web
```

The examples use BF16 full-size models and SDPA. Each GPU holds a complete model replica and processes a separate shard of videos. The recorded experiments used eight H200 GPUs.

[See the WEB quick start for the dataset layout, a generation-only smoke test, and offline scoring →](examples/README.md)

<a name="standalone-metrics"></a>

## 📏 Standalone Metrics

Use the scorer with saved predictions and judgments. PAUC measures response quality and timing. PAUC-F combines PAUC with firing precision, so redundant and out-of-window responses lower the score.

```bash
uv run python src/metrics.py --predictions predictions.jsonl \
  --scores judged_answers.json --omega 0.5
```

To use the scorer from Python, install this repository or copy [`src/metrics.py`](src/metrics.py) into your project.

```python
from metrics import score_pauc, score_pauc_f

raw = score_pauc("judged_answers.json", omega=0.5)
result = score_pauc_f("predictions.jsonl", "judged_answers.json", omega=0.5)
print(raw["pauc"], result["pauc_f"])
```

Both functions also accept lists of records. Public summary scores are percentages on a 0–100 scale.

<details>
<summary>Input formats and scoring rules</summary>

Predictions use the official JSONL schema.

```json
{"question_id":"video.mp4","model_response_list":[{"time":2.5,"content":"The person opens the door."}]}
```

Judged answers are a JSON list. Each record contains `question_id` and `answer`. Each answer contains `reply_timespan: [start, end]` and `judge_scores`, which maps timestamp strings to quality scores of 0, 1, or 2. The evaluation pipeline supplies those quality scores.

PAUC averages quality and timing area over gold turns, including the official 25-point no-reply score. PAUC-F takes the harmonic mean of PAUC and pooled firing precision. Each turn can credit at most its earliest positively judged fire, and each physical fire can be credited once. Repeated and out-of-window fires still count toward the precision denominator. PAUC-F is zero when there are no fires. The scorer rejects zero-duration windows. The scorer version is `pauc-f-v1`.

</details>

<a name="repository-layout"></a>

## 📂 Repository Layout

| Path | Contents |
| --- | --- |
| [`src/metrics.py`](src/metrics.py) | Standalone PAUC and PAUC-F scorer |
| [`src/harness/`](src/harness/) | Streaming protocol, fixed prompt, and latest-response memory |
| [`src/inference/`](src/inference/) | Gemma and Qwen model loading and generation |
| [`src/evaluation/`](src/evaluation/) | Shard validation, API judging, and reporting |
| [`src/data/`](src/data/) | WEB annotation loading and reference frame sampling |
| [`configs/`](configs/) | Editable reproduction settings |
| [`examples/`](examples/) | Qwen and Gemma WEB launchers |
| [`tests/test_metrics.py`](tests/test_metrics.py) | Offline scorer tests |
| [`src/train/`](src/train/) and [`src/inference/trained/`](src/inference/trained/) | Future release notes |

## Contributing and Responsible Use

See the [contribution guidelines](CONTRIBUTING.md), [Code of Conduct](CODE_OF_CONDUCT.md), and [AI ethics disclaimer](AI_ETHICS.md). Report security concerns using [SECURITY.md](SECURITY.md).

## License

The original code in this repository, including the inference harness, evaluation metrics, and benchmarking code, is licensed under the [Apache License, Version 2.0](LICENSE.txt). The training pipeline is planned for a future release under the same license.

Third-party dependencies, models, model weights, and datasets are subject to their respective licenses and terms.

Copyright (c) 2026 Salesforce, Inc.

## Citation

> ⭐ **Using BLIP-Live in your research?** Please cite our ICLR 2027 paper. If you found the project useful, we’d appreciate a [star on GitHub](https://github.com/SalesforceAIResearch/BLIPLive).

```bibtex
@inproceedings{ran27bliplive,
  title     = {{BLIP-Live}: Balancing Timeliness \& Firing Precision in Proactive Streaming Video Agents},
  author    = {Ranasinghe, Kanchana and Zhou, Honglu and Reilly, Dominick and Xue, Le and
               Yang, Shusheng and Niebles, Juan Carlos and Savarese, Silvio and Xu, Ran},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

<p align="center">
  <img src="https://img.shields.io/badge/Hermes%20Skill-local--inference--optimizer-7c3aed?style=for-the-badge" alt="Hermes Skill" />
  <img src="https://img.shields.io/badge/LLM-Inference-0ea5e9?style=for-the-badge" alt="LLM Inference" />
  <img src="https://img.shields.io/badge/License-MIT-10b981?style=for-the-badge" alt="MIT" />
</p>

# Local Inference Optimizer Skill

**Agent skill for choosing, installing, and tuning the right LLM inference stack for real hardware.**

It teaches Hermes / Claude Code / Codex-style agents to inspect your machine, choose an inference engine, create a `uv` + `.venv` project, tune kernels/quantization/batching/KV cache, and verify the server with a real smoke test.

> Inspired by Ahmad Osman's LLM inference engine decision guide: https://x.com/TheAhmadOsman/status/2057183854444843202

## What it does

- **Detects hardware:** Mac/Apple Silicon, NVIDIA CUDA, AMD ROCm, Intel, CPU-only.
- **Chooses an engine:** MLX, llama.cpp, ExLlama, vLLM, SGLang, TensorRT-LLM, OpenVINO/ONNX Runtime.
- **Sets up the project:** `uv`, `.venv`, configs, launch scripts, smoke tests, benchmark stubs.
- **Tunes inference:** context, batching, prefix cache, KV cache, tensor parallel, memory utilization, quantization.
- **Forces verification:** health check + OpenAI-compatible chat completion before claiming success.

## Decision map

| Hardware / workload | Primary engine |
|---|---|
| MacBook / Mac Studio | MLX first, llama.cpp fallback |
| Laptop / edge / GGUF / odd hardware | llama.cpp |
| Single consumer RTX | ExLlamaV2 or llama.cpp/vLLM |
| 2–4 NVIDIA GPUs | ExLlamaV3, vLLM, or SGLang |
| Production OpenAI-compatible API | vLLM |
| Long context / MoE / structured output | SGLang |
| NVIDIA H100/B200 max perf | TensorRT-LLM benchmark path |
| AMD ROCm | vLLM or SGLang |
| Intel CPU/GPU | OpenVINO or ONNX Runtime GenAI |

## Install in Hermes

### One-liner

```bash
curl -fsSL https://raw.githubusercontent.com/ForgetMeAI/local-inference-optimizer-skill/main/install.sh | bash
```

### Manual

```bash
git clone https://github.com/ForgetMeAI/local-inference-optimizer-skill.git
cd local-inference-optimizer-skill
./install.sh
```

Then start a fresh Hermes session:

```bash
hermes -s local-inference-optimizer
```

or load it in chat:

```text
/skill local-inference-optimizer
```

## Use with Claude Code / Codex

Generate agent instruction files from the skill:

```bash
./scripts/export-agent-instructions.sh
```

This creates:

- `AGENTS.md` for Codex-style agents
- `CLAUDE.md` for Claude Code

You can also copy `SKILL.md` directly into any project instruction system.

## Prompt to use

```text
Use the local-inference-optimizer skill.
Determine the best inference engine for my hardware, set up the project with uv + venv, choose kernels/quantization, tune flags, batching, KV cache, and optimize launch for my model and machine.

Model: <HF repo or local path>
Goal: <local chat / OpenAI API / production / long context / throughput / latency>
```

## Repo contents

```text
.
├── SKILL.md                         # Main Hermes skill
├── install.sh                       # Installs the skill into ~/.hermes/skills/mlops/
├── scripts/
│   ├── validate-skill.py            # Frontmatter/content sanity checks
│   └── export-agent-instructions.sh # Generates AGENTS.md + CLAUDE.md
├── templates/
│   ├── AGENTS.md                    # Codex/agent integration template
│   └── CLAUDE.md                    # Claude Code integration template
└── README.md
```

## Validate

```bash
python3 scripts/validate-skill.py
```

Expected result:

```text
OK local-inference-optimizer skill is valid
```

## License

MIT. Use it, fork it, improve it.

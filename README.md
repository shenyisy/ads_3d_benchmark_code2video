# Product Commercial 3D Code2Video Benchmark (`ads_3d_benchmark_code2video`)

A general-purpose **Product Commercial 3D Pre-vis, Lookdev, Layout & Downstream Readiness** system and benchmark built on **Google ADK**, **Gemini API**, and **Blender 5.3.0** (`bpy` + Eevee).

It generates and iteratively refines deterministic 3D product commercials conditioned on **reference images**, **structured shot storyboards**, and optional **external 3D assets**, then verifies both **visual quality** (Reference-Conditioned 5×5 BARS Vision Critic) and **Downstream Readiness** (objective checks for offline Cycles GPU rendering and generative I2V/V2V models such as Seedance).

See [Ads_3D_Code2Video_Benchmark_Design_v1.0.html](Ads_3D_Code2Video_Benchmark_Design_v1.0.html) for the full architecture and scope boundary.

## Key Capabilities

- **Reference Image Pipeline (`ads_video_agent/reference_tools.py`)**: Register product hero photos, orthographic sheets, material boards, or lighting mood references per job; automatically injected into both the Generator Agent and the Vision Critic.
- **Generalized Modular Agent (`ads_video_agent/`)**: 15 ADK tools covering storyboard planning, reference registration, 3D asset inspection (`.glb/.gltf/.fbx/.obj/.stl/.blend`), sandboxed Blender 5.3 execution, targeted `patch_job_script` with `diff.patch`, and final MP4 export.
- **Objective Downstream Readiness (`ads_video_agent/blender_runner.py`)**: Checks real-world meter scale, PBR `Principled BSDF` usage, scene naming hygiene, multi-frame camera/object displacement, framing visibility, highlight clipping, and crushed blacks (`cycles_ready`, `i2v_ready`, `readiness_score`).
- **Evidence-First Multi-Provider Vision Critic (`ads_video_agent/critic_tools.py`)**: 5×5 BARS rubric (`v2.0-commercial-bars`) with reference-conditioned fidelity scoring, `temperature=0.0`, 3-part pass gate, and native support for **Gemini** (default), **Unsloth Studio** (native local server on `http://127.0.0.1:8888/v1` with `UNSLOTH_STUDIO_AUTH_TOKEN` and `model="default"`), **OpenAI**, **Local Qwen-VL**, and **DeepSeek** via **both** `/v1/chat/completions` and `/v1/responses`.
- **3-Track Commercial Benchmark Suite (`benchmarks/`)**: 9 balanced commercial cases (3 per track across `procedural_from_ref`, `asset_conditioned`, and `incremental_edit`) evaluated across L1–L4 metrics with `summary.json` + `report.md`.
- **Commercial 3D Studio UI (`studio/`)**: FastAPI + dark-mode Lookdev & Benchmark web workspace (`Jobs & Lookdev Inspector`, Eevee vs. Colab Cycles video switcher, L2 Downstream Readiness & L3 5×5 BARS Critic breakdown, revision diff viewer, 9-case suite launcher, leaderboard, and 1-click Colab Free Tier `.ipynb` export).
- **Colab Free Tier Cycles GPU Render (`notebooks/colab_cycles_render.ipynb`, `scripts/cycles_render_entry.py`)**: Export any `final.blend` to Google Colab Free Tier (T4 GPU + Blender 5.3 OptiX + Denoiser) for crisp 1080p path-traced video output.

## Quick Setup

```bash
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY and preferred model IDs
.venv/bin/python -c "from ads_video_agent import root_agent; print(root_agent.name, len(root_agent.tools))"
```

## Running the Benchmark Harness

Validate all seed cases without API calls:

```bash
.venv/bin/python -m benchmarks.runner --suite benchmarks/cases --dry-run
```

Run live benchmark evaluation (with independent Critic provider/model — Gemini, OpenAI, Local Qwen via Unsloth/vLLM, or DeepSeek):

```bash
# Gemini Critic (default)
.venv/bin/python -m benchmarks.runner \
  --suite benchmarks/cases \
  --generator-model gemini-4-hydrogen \
  --critic-provider gemini \
  --critic-model gemini-4-hydrogen \
  --mode preview

# OpenAI Critic
.venv/bin/python -m benchmarks.runner \
  --suite benchmarks/cases --case case_01_perfume_bottle_procedural \
  --critic-provider openai --critic-model gpt-4o --mode preview

# Local Qwen-VL / DeepSeek-VL served natively by Unsloth Studio (no vLLM needed)
# Supports both --critic-api-mode chat_completions and --critic-api-mode responses
UNSLOTH_STUDIO_AUTH_TOKEN=sk-unsloth-xxxxxxxxxxxx .venv/bin/python -m benchmarks.runner \
  --suite benchmarks/cases --case case_01_perfume_bottle_procedural \
  --critic-provider unsloth \
  --critic-api-mode responses \
  --critic-base-url http://127.0.0.1:8888/v1 \
  --critic-model default \
  --mode preview
```

## Studio UI (Lookdev Inspector & Benchmark Console)

```bash
.venv/bin/python -m studio.app
# Open http://127.0.0.1:8765
```

## Interactive ADK Web Mode

```bash
.venv/bin/adk web .
```

Select `ads_video_agent` in the ADK Web UI.

## Running Tests

```bash
.venv/bin/python -W default -m unittest discover -s tests -p "test_*.py" -v
```

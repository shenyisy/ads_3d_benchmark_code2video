# Product Commercial 3D Code2Video Benchmark (`ads_3d_benchmark_code2video`)

A general-purpose **Product Commercial 3D Pre-vis, Lookdev, Layout & Downstream Readiness** system and benchmark built on **Google ADK**, **Gemini API**, and **Blender 5.3.0** (`bpy` + Eevee).

It generates and iteratively refines deterministic 3D product commercials conditioned on **reference images**, **structured shot storyboards**, and optional **external 3D assets**, then verifies both **visual quality** (Reference-Conditioned 5×5 BARS Vision Critic) and **Downstream Readiness** (objective checks for offline Cycles GPU rendering and generative I2V/V2V models such as Seedance).

See [Ads_3D_Code2Video_Benchmark_Design_v1.0.md](Ads_3D_Code2Video_Benchmark_Design_v1.0.md) for the full architecture and scope boundary.

## Key Capabilities

- **Reference Image Pipeline (`ads_video_agent/reference_tools.py`)**: Register product hero photos, orthographic sheets, material boards, or lighting mood references per job; automatically injected into both the Generator Agent and the Vision Critic.
- **Generalized Modular Agent (`ads_video_agent/`)**: 15 ADK tools covering storyboard planning, reference registration, 3D asset inspection (`.glb/.gltf/.fbx/.obj/.stl/.blend`), sandboxed Blender 5.3 execution, targeted `patch_job_script` with `diff.patch`, and final MP4 export.
- **Objective Downstream Readiness (`ads_video_agent/blender_runner.py`)**: Checks real-world meter scale, PBR `Principled BSDF` usage, scene naming hygiene, multi-frame camera/object displacement, framing visibility, highlight clipping, and crushed blacks (`cycles_ready`, `i2v_ready`, `readiness_score`).
- **Evidence-First Vision Critic (`ads_video_agent/critic_tools.py`)**: 5×5 BARS rubric (`v2.0-commercial-bars`) with reference-conditioned fidelity scoring, `temperature=0.0`, independent `GEMINI_CRITIC_MODEL`, and 3-part pass gate.
- **3-Track Benchmark Harness (`benchmarks/`)**: Evaluates `procedural_from_ref`, `asset_conditioned`, and `incremental_edit` cases across L1–L4 metrics and generates `summary.json` + `report.md`.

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

Run live benchmark evaluation (with independent Critic model):

```bash
.venv/bin/python -m benchmarks.runner \
  --suite benchmarks/cases \
  --generator-model gemini-4-hydrogen \
  --critic-model gemini-4-hydrogen \
  --mode preview
```

## Interactive ADK Web Mode

```bash
.venv/bin/adk web .
```

Select `ads_video_agent` in the ADK Web UI.

## Running Tests

```bash
.venv/bin/python -W default -m unittest discover -s tests -p "test_core.py" -v
```

# Product Commercial 3D Pre-vis & Downstream Readiness Code2Video Benchmark — Design v1.0

## 1. Strategic Positioning & Scope Boundary

This project evolves the `Keyboard Code2Video` prototype into a **general-purpose Product Commercial 3D Code2Video Benchmark** scoped to the deterministic **3D Pre-vis / Lookdev / Layout & Mechanical Animation** stage prior to heavy offline GPU rendering or generative video VFX enhancement.

### 1.1 Where Code2Video Fits in a Commercial Production Pipeline

```text
[Dual-Mode Studio Intake: Smart Brief Parse (Small Model) OR Manual Form + Brand Spec Import]
              │  (Customer Intent & Parameter Confirmation Gate + commercial_spec.json)
              ▼
[Reference Images + Compiled Commercial Directive + Optional 3D CAD/Mesh Asset]
              │
              ▼
    ┌─────────────────────────────────────────────────────────────────────┐
    │  Stage A (THIS PROJECT): Deterministic 3D Pre-vis & Spec Gates      │
    │  - Blender 5.3 Python (`bpy`) procedural/hybrid scene (Eevee RT)    │
    │  - Structured Shot Storyboard (`plan.json`) + `commercial_spec.json`│
    │  - Reference-Conditioned Multimodal Generation & Targeted Patching  │
    │  - Objective Downstream Readiness + 11 Hard Commercial Spec Gates   │
    │  - Evidence-First Multi-Provider 5×5 BARS Vision Critic             │
    └─────────────────────────────────────────────────────────────────────┘
               │                              │
               ▼ (`.blend` + PBR + Scale)     ▼ (`final.mp4` + 720p Keyframes)
    ┌──────────────────────────────┐  ┌──────────────────────────────┐
    │ Offline GPU Path Tracing     │  │ Generative Video / VFX       │
    │ (Colab Free Tier T4 Cycles   │  │ (e.g., Seedance I2V / V2V)   │
    │  OptiX 1080p / Studio Export)│  └──────────────────────────────┘
    └──────────────────────────────┘
```

### 1.2 Explicit In-Scope vs. Out-of-Scope Boundaries

| In Scope (Evaluated by This Benchmark) | Out of Scope (Downstream Responsibilities) |
| --- | --- |
| Rigid/articulated product assembly, exploded views, cutaways, hero reveals | Photorealistic heavy path-tracing (1000+ sample Cycles / caustics / SSS) |
| Reference-image conditioned silhouettes, proportions, colorways & PBR setup | Generative fluid, smoke, fire, condensation, or particle VFX (Seedance / Houdini) |
| Camera choreography (`TRACK_TO` rigs, smooth orbits, macro push-ins) | Final color grading, NLE audio mixing, or live-action human actors |
| Multi-part CAD/3D asset import, normalization & selective animation | Training/finetuning the downstream generative video model itself |
| Automated Downstream Readiness verification (`cycles_ready`, `i2v_ready`) | Executing paid external Seedance / cloud GPU render farm jobs |

---

## 2. Reference Image Conditioning Pipeline

1. **Persistent Job Storage (`jobs/generated/<job_id>/references/`)**:
   - Accepted formats: PNG, JPEG, WEBP (verified by magic bytes, max 15 MB).
   - Stored as `ref_XX_<slug>.<ext>` alongside `references/manifest.json` recording `role` (`product_hero`, `orthographic_sheet`, `material_finish`, `lighting_mood`, `composition`, `other`) and `notes`.
2. **Dual Injection**:
   - **Generator Agent (`before_model_callback`)**: `register_reference_image` saves ADK artifacts and queues `pending_reference_artifacts` so the generator LLM inspects reference visuals before planning/coding.
   - **Vision Critic (`evaluate_preview_with_critic`)**: Automatically loads all registered job reference images and places them ahead of the rendered Blender preview keyframes (`frame_XXXX.png`) during structured multimodal evaluation.

---

## 3. Objective Downstream Readiness Specification

Telemetry collected by `ads_video_agent/blender_runner.py` directly inside Blender 5.3 evaluates two downstream handoff gates:

1. **`cycles_ready`** (Handoff to offline GPU path tracing in `.blend`):
   - `scale_sanity`: Foreground world bounding box max dimension in `[0.02, 15.0]` meters (prevents millimeter/kilometer import units from breaking DOF, subsurface, and light falloff).
   - `material_pbr_sanity` (**M03**): At least 1 material on foreground meshes and `pbr_material_ratio >= 0.85` (configured in `benchmarks/code2video_optimization_metrics.json`; materials contain `Principled BSDF` nodes).
   - `scene_hygiene` (**M03**): Zero default primitive object names (`Cube`, `Sphere`, `Cylinder`, `Cone`, `Torus`, `Icosphere`, `Monkey`) on foreground meshes, `has_active_camera == True`, and `foreground_part_count >= 1`.
   - `collision_safety_sanity` (**M11**, Phase 1): World-space triangulated `BVHTree.FromBMesh` pairwise overlap check across sampled keyframes with `1.0 mm` triangle-plane crossing depth filter (`bvh_penetration_count == 0`; coplanar flush seams and fluid immersion such as dip-tube-in-liquid are separated from rigid-rigid collisions).
   - `contact_placement_sanity` (**M10**, Phase 1): Downward raycast from grounded foreground parts onto support meshes (`Studio_Plinth`/`Studio_Floor`/`Studio_Backdrop`) verifying `contact_vertical_gap_mm <= 0.5 mm` and `contact_tangential_slip_mm <= 0.1 mm`.

2. **`i2v_ready`** (Handoff to generative I2V/V2V models such as Seedance — evaluated when preview frames are rendered; `None` in `--telemetry-only`):
   - `exposure_sanity`: Every rendered preview keyframe satisfies `0.03 <= mean <= 0.90`, `std >= 0.03`, `highlight_clip_ratio <= 0.15` (pixels with luma > 0.98), and `crushed_black_ratio <= 0.75` (pixels with luma < 0.02).
   - `framing_sanity`: Minimum foreground camera frustum visibility across planned preview frames (`min_camera_view_ratio >= 0.7`).
   - `motion_sanity`: Evaluates camera and foreground object transforms across keyframe sweep (`camera_displacement_m > 1e-3`, `camera_rotation_delta_deg > 1.0`, or `max_object_displacement_m > 1e-3`).
   - `camera_trajectory_sanity` (**M01**, Phase 1): Dense camera sampling verifying `camera_trajectory_error_pct <= 2.0%` (planned waypoint ATE or 2nd-order smoothness residual) and `camera_heading_error_deg <= 1.5°`.
   - `timing_alignment_sanity` (**M06**, Phase 1): Blender 5.3 layered-action F-Curve & `timeline_markers` inspection verifying keyframes fall within `[frame_start, frame_end]`, `event_timing_error_frames <= 2`, and `cut_timing_error_frames <= 0` against `plan.json`.
   - `preview_frames_non_blank`: All preview PNGs pass non-blank thresholds.

3. **`readiness_score`**: Fraction of evaluated (non-`None`) boolean checks passing in `[0.0, 1.0]`. `overall_ready` is `cycles_ready` when `--telemetry-only`, or `cycles_ready and i2v_ready` in preview/final mode.
4. **Render Clarity & Commercial Aspect Support (`blender_runner.py`)**:
   - Supports landscape (`16:9` `1280x720` / `1920x1080`), vertical (`9:16` `1080x1920`), square (`1:1` `1080x1080`), and social (`4:5` `1080x1350`) deliverables within `MAX_RES_X = 1920`, `MAX_RES_Y = 1920`, and `MAX_PIXEL_AREA <= 1920 * 1080`.
   - Enables Blender 5.3 Eevee raytracing (`use_raytracing = True`, full-resolution denoised screen tracing, `use_raytrace_refraction = True` on transmissive materials), renders `1280x720` `32`-sample preview keyframes for high-clarity Critic inspection, and exports final MP4s at `PERC_LOSSLESS` H.264 (`ffmpeg_preset = 'GOOD'`, `gopsize = 12`) with `ffprobe` bitrate verification.
   - Automatically evaluates `commercial_spec.json` hard gates when present and persists `telemetry["spec_gate"]`.

---

## 4. Multi-Provider Reference-Conditioned 5×5 BARS Vision Critic (`v2.0-commercial-bars`)

The Vision Critic (`ads_video_agent/critic_tools.py`) is a **hard-enforced mandatory stage** in the generation workflow: `render_final_revision`, `benchmarks/evaluator.py`, `commercial_spec.evaluate_spec_gates`, and Studio UI final-render endpoints block final video/Colab export and benchmark `passed` status until `evaluate_preview_with_critic` has evaluated the revision and returned `render_final`, `handoff_downstream_early_stop`, or `max_rounds_reached`. It enforces **Evidence-First** structured output (`evidence` schema fields ordered before `scores`), runs at `temperature=0.0` over `1280x720` preview keyframes, supports up to `DEFAULT_MAX_CRITIC_ROUNDS = 3`, decouples judge provider/model from generator model, and applies a configurable pass gate (further tightened when `commercial_spec.json` defines `gates`):

`passed = (overall_score >= pass_threshold) and (min_score >= min_criterion_floor) and (zero critical issues) and (zero major issues if spec.gates.forbid_major_issues)`

### 4.1 Strict Art-Director Hard Score Caps
To prevent score inflation on preview renders, `CRITIC_SYSTEM_INSTRUCTION` enforces explicit caps:
- Transparent alpha-blended ghosting / backface sorting halos -> `lighting_and_materials <= 2` and `geometry_and_downstream_readiness <= 2`.
- Washed-out emissive / chalky pastel look on non-luminous glass or liquid -> `lighting_and_materials <= 3` and `reference_and_design_fidelity <= 3`.
- Grainy shadow/refraction stipple or over-lit washed-out grey floor breaking dark studio mood -> `lighting_and_materials <= 3`.
- Blurry hero focus (excessive DOF) or aliased bezels -> `framing_and_composition <= 3`.
- Overly primitive boxy geometry lacking physical glass wall thickness / craftsmanship -> `geometry_and_downstream_readiness <= 3`.

### 4.2 Pluggable Multi-Provider & Dual-Dialect Support
To eliminate same-family self-preference bias and support private deployments, `critic_tools.py` routes via `CRITIC_PROVIDER` and `CRITIC_API_MODE` (zero extra dependencies beyond `httpx`):
- **`gemini`** *(default)*: Native `google-genai` SDK (`GEMINI_CRITIC_MODEL` / `CRITIC_MODEL`, with 503 fallback to `GEMINI_FALLBACK_MODEL`).
- **`unsloth`**: Native **Unsloth Studio** local server (no vLLM proxy needed; defaults to `http://127.0.0.1:8888/v1`, `model="default"`, Bearer auth via `UNSLOTH_STUDIO_AUTH_TOKEN`).
- **`openai`**: OpenAI Vision models (`https://api.openai.com/v1`, `gpt-4o` / `gpt-4.1`, `OPENAI_API_KEY`).
- **`qwen_local` / `deepseek` / `openai_compatible`**: Local Qwen-VL, DeepSeek-VL2 (Unsloth Studio or cloud `https://api.deepseek.com/v1`), or custom OpenAI-compatible endpoints.
- **Dual OpenAI API Dialects (`CRITIC_API_MODE`)**:
  - `chat_completions` (`POST /v1/chat/completions`, `image_url` base64 blocks)
  - `responses` (`POST /v1/responses`, `instructions` + `input_text` / `input_image` blocks, parsing `output_text` / `output[].content[].text`)
- Includes automatic `<think>...</think>` reasoning-tag stripping (DeepSeek-R1 / Qwen3), Markdown fence unwrapping, `response_format` / `text.format` 400-retry fallback, and `probe_critic_endpoint()` (`GET /v1/models`) for live Studio UI endpoint testing.

### 4.3 Five Generalized Commercial Criteria (1–5 Anchors)

1. **`reference_and_design_fidelity`**: Silhouette, part proportions, colorway palette, and story beats vs. attached reference image(s) (or prompt/storyboard spec when no reference image is supplied).
2. **`framing_and_composition`**: Subject centering, razor-sharp focus, margin clearance across shots, negative space, and camera angle progression.
3. **`lighting_and_materials`**: Studio 3-point key/fill/rim separation, absence of clipped highlights, refraction grain, or crushed shadows, and clear PBR material contrast.
4. **`motion_and_temporal_coherence`**: Smoothness and readability of camera orbit, product assembly/exploded/articulation progression across keyframes.
5. **`geometry_and_downstream_readiness`**: Clean non-clipping topology, real-world proportions, authentic wall thickness/craftsmanship, named assembly plausibility, and zero z-fighting.

---

## 5. Three-Track Commercial Benchmark Architecture (`benchmarks/`)

The suite (`benchmarks/generate_seed_refs.py`, `benchmarks/cases/`) contains **9 balanced commercial cases (3 per track)** across luxury, cosmetics, audio, optics, appliances, electronics, and industrial lighting:

| Case ID | Track | Category | Key Inputs & Verification Focus |
| --- | --- | --- | --- |
| `case_01_perfume_bottle_procedural` | `procedural_from_ref` | `fragrance_bottle` | 1 hero ref; thick amber glass, magnetic cap lift |
| `case_04_chronograph_watch_procedural` | `procedural_from_ref` | `luxury_watch` | **2 refs** (`product_hero` + `material_finish`); turntable & sweeping hands |
| `case_05_skincare_serum_dropper` | `procedural_from_ref` | `cosmetics_skincare` | 1 hero ref; emerald glass bottle, unscrewing pipette dropper |
| `case_03_speaker_asset_commercial` | `asset_conditioned` | `smart_home_audio` | 3-part `smart_speaker.obj` + lighting mood ref; exploded reveal |
| `case_06_camera_lens_asset_exploded` | `asset_conditioned` | `photography_optics` | 4-part `cinema_lens.obj` + mood ref; axial exploded separation |
| `case_07_espresso_machine_asset_hero` | `asset_conditioned` | `kitchen_appliance` | 4-part `espresso_machine.obj` + mood ref; portafilter lock animation |
| `case_02_earbuds_case_edit` | `incremental_edit` | `audio_wearable` | 2-turn edit: add gold rim light + 40% lift increase (`max_diff_ratio <= 0.45`) |
| `case_08_mechanical_keyboard_edit` | `incremental_edit` | `consumer_electronics` | 2-turn edit: crimson accent keycaps + top-row wave (`max_diff_ratio <= 0.40`) |
| `case_09_architectural_lamp_edit` | `incremental_edit` | `industrial_lighting` | 2-turn edit: titanium silver joints + cyan rim kicker (`max_diff_ratio <= 0.40`) |

### 5.1 Four Evaluation Layers (L1–L4)

- **L1 (Execution & Artifacts)**: Python syntax check, Blender headless execution success, non-empty `final.blend`, `ffprobe`-validated `final.mp4` dimensions, frame count, and bitrate.
- **L2 (Downstream Readiness, Phase 1 Deterministic Gates, Spec Gates & Edit Locality)**: `cycles_ready`, `i2v_ready`, `readiness_score`, `spec_gate`, `pbr_material_ratio`, `min_camera_view_ratio`, `motion_detected`, Phase 1 gates (`bvh_penetration_count`, `contact_vertical_gap_mm`, `contact_tangential_slip_mm`, `camera_trajectory_error_pct`, `camera_heading_error_deg`, `event_timing_error_frames`), `diff_changed_lines`, and `diff_ratio` (Track C). All 18 Code2Video optimization thresholds (`M01`–`M18`) and Phase 1–4 rollout status are centrally configured in `benchmarks/code2video_optimization_metrics.json` (loaded via `ads_video_agent/metrics_config.py` and exposed at `GET /api/metrics/config`).
- **L2.5 (Open-Source VBench / VBench++ Video Benchmark — `ads_video_agent/video_benchmark.py`, `ads_video_agent/colab_cli_runner.py`)**: Objective MP4-level evaluation across 7 core VBench `custom_input` dimensions (`subject_consistency`, `background_consistency`, `temporal_flickering`, `motion_smoothness`, `dynamic_degree`, `aesthetic_quality`, `imaging_quality`) plus VBench++ reference subject fidelity (`i2v_subject`). Supports **three backends**: (1) **Local M1 GPU (`vbench_local_m1`)** running official VBench via isolated Python 3.11 `.venv-vbench` on PyTorch MPS (`PYTORCH_ENABLE_MPS_FALLBACK=1`), (2) **Colab Free Tier T4 GPU Auto-Push (`vbench_colab_t4`)** via `google-colab-cli` (auto-provisions T4 CUDA, uploads MP4 + ref, runs official VBench, downloads scores, and releases session; plus manual `GET .../vbench-colab-notebook` `.ipynb` fallback), and (3) **Fast Local VBench-Lite (`builtin_vbench_lite`)** (~0.4s CPU/`ffmpeg` zero-GPU fallback). Auto-runs after local/Colab MP4 synthesis (`CODE2VIDEO_AUTO_VIDEO_BENCHMARK=1`), exports OTel spans/metrics (`code2video.video_benchmark.eval`, `code2video.colab.vbench`, `code2video.vbench.overall_score`), and provides an interactive **VBench / VBench++** card in Studio UI (`POST /api/jobs/{job_id}/revisions/{rev}/video-benchmark`) with backend selector, dimension toggles, and side-by-side Local vs. Colab MP4 comparison.
- **L3 (Multi-Provider Vision Critic)**: `critic_passed`, `overall_score`, `min_score`, per-criterion breakdown under independent `CRITIC_PROVIDER` / `CRITIC_MODEL`.
- **L4 (Closed-Loop Refinement & Phase 2 Governance — `ads_video_agent/code_governance.py`)**:
  - `critic_rounds`, score improvement delta (`last_round - first_round`), end-to-end latency.
  - **M14 (AST Parameterization)**: Python `ast` static check of top-level `SCENE_PARAMS` & `named_numeric_param_ratio >= 0.70`.
  - **M15 (100% Patch Regression Re-Check & Auto-Rollback)**: Every `patch_job_script` re-runs L1/L2/Phase 1/Spec gates against the active baseline; any previously passing check that regresses (`True -> False` or execution failure) triggers `status = "rolled_back_regression"` and restores `active_revision` while preserving audit diffs.
  - **M16 (Median Parameter Tuning Step Size)**: AST diff tracks `median_step_size_pct` (target `10%–25%`) and `line_diff_ratio <= 0.40`.
  - **M17 (Defect Classification & Early-Stop Handoff)**: Vision Critic classifies every issue as `structural_code` vs `visual_prior_only`; once L2 gates pass and only `visual_prior_only` defects remain (or marginal gain `< 0.25` for 2 consecutive rounds), `evaluate_preview_with_critic` returns `next_action = "handoff_downstream_early_stop"` routing to Cycles GPU / Seedance I2V.

---

## 6. Structured Commercial Ad Specification, Brand Spec Import & Hard Spec Gates (`ads_video_agent/commercial_spec.py`)

To move beyond unconstrained free-text prompting and align with real advertiser brand bibles, `CommercialAdSpec` formalizes **6 core commercial parameter groups** persisted as `jobs/generated/<job_id>/commercial_spec.json`:

1. **`DeliverableSpec`**: `aspect_preset` (`16:9_hd`, `16:9_fhd`, `9:16_vertical`, `1:1_square`, `4:5_social`), exact `width`/`height`, `fps` (`24`/`30`/`60`), `duration_seconds` (`3–15s`), and `safe_margin_ratio` (`0.70–0.95`).
2. **`MotionSpec`**: `camera_movement` (`orbit_then_push_in`, `hero_orbit_34`, `macro_push_in`, `turntable_360`, `low_angle_sweep`, `static_packshot`), `product_action`, `motion_pacing`, `lens_mm` (`24–105mm`), `require_motion`.
3. **`ColorSpec`**: Validated `#RRGGBB` brand palette (`primary_hex`, `accent_hex`, `backdrop_hex`), `color_mood` (`dark_luxury`, `bright_minimal_studio`, `warm_editorial`, `cool_tech_cyber`, `natural_organic`), and AgX `view_look`.
4. **`SurfaceSpec`**: `hero_material_class`, `smoothness_preset` (`mirror_gloss` 0.04, `satin_brushed` 0.22, `velvet_matte` 0.48, `architectural_rough` 0.72, or `custom`) + continuous `roughness_target` (`0.0–1.0`), `metallic_finish`, `bevel_precision`, `forbid_emissive_washout`.
5. **`LightingSpec`**: `lighting_rig`, `reflection_environment`, `dof_policy` (`tack_sharp_off` default), `min_light_count`.
6. **`GateConstraints` + Brand Rules**: `brand_name`, `physical_height_m`, `mandatory_elements`, `forbidden_elements`, `min_pbr_ratio`, `min_vertex_count`, `min_critic_overall_score`, `min_critic_criterion_score`, `forbid_critical_issues`, `forbid_major_issues`.

### 6.1 Brand Spec Import, Presets & Prompt Compilation
- **Built-in Presets**: `luxury_fragrance_dark` (16:9), `consumer_tech_sleek` (16:9 FHD), `clean_skincare_vertical` (9:16 Vertical).
- **Importer (`parse_brand_spec_document`)**: Imports advertiser guidelines in **JSON**, **YAML** (`.yaml`/`.yml`), or **Markdown/plain-text** (`.md`/`.txt`) and normalizes them into `CommercialAdSpec`.
- **Compiler (`compile_commercial_prompt`)**: Merges the customer's creative brief with a deterministic `=== COMMERCIAL AD SPECIFICATION & MANDATORY HARD GATES ===` directive block.
- **11 Objective Spec Gate Checks (`evaluate_spec_gates`)**: Enforces `resolution_exact`, `fps_exact`, `frame_count_exact`, `framing_safe_margin`, `motion_gate`, `pbr_material_gate`, `geometry_craft_gate`, `lighting_rig_gate`, `scale_target_gate`, `exposure_mood_gate` (matched to `color_mood` luminance/clipping envelopes), and `critic_score_gate`.

---

## 7. Commercial 3D Studio UI & Dual-Mode Customer Workflow (`studio/`, `ads_video_agent/spec_extractor.py`)

A FastAPI + dark-mode Lookdev & Benchmark web workspace (`studio/app.py`, `studio/static/`) providing 5 workspaces (`Jobs & Lookdev Inspector`, `+ New Job`, `Benchmark Suite`, `Leaderboard`, `Traces & OTel`) and two explicit job creation flows:

### 7.1 Dual-Mode Customer Creation & Confirmation Gate
- **Mode 1 — Smart Prompt Parse & Confirm (`smart_parse`)**:
  1. Customer provides a rich commercial video prompt containing scene, video goal, format/pixels, motion, colors, smoothness, brand rules, and quality requirements.
  2. A dedicated lightweight decision model (`ads_video_agent/spec_extractor.py`, configurable via `EXTRACTOR_PROVIDER` / `EXTRACTOR_MODEL` — defaults to `gemini-flash-lite-latest`, also supports local `unsloth`, `openai`, `deepseek`, and automatic offline `deterministic_fallback`) extracts `BriefExtractionResult` (`scene_summary`, `video_goal`, `normalized_scene_prompt`, `spec`, `extracted_fields`, `assumptions`) via `POST /api/specs/extract`.
  3. Studio UI auto-maps all extracted parameters into the structured controls and displays an **Intent & Parameter Confirmation Card** highlighting understood intent and inferred assumptions.
  4. The customer reviews/modifies any parameter and must explicitly check the **Confirmation Gate** before `Launch Autonomous Generation` unlocks.
- **Mode 2 — Simple Scene + Manual Form (`manual_form`)**:
  1. Customer enters a brief scene description, selects a Brand Preset or imports a Brand Spec file (`.json`/`.yaml`/`.md`), and configures the 5 structured parameter groups directly.
  2. Reviews the live compiled directive preview (`POST /api/specs/compile`), checks **Confirm OK**, and launches generation.

### 7.2 Key Studio UI Inspection & Handoff Features
- **Jobs & Lookdev Inspector**: Side-by-side playback switcher between **Local Eevee (`final.mp4`)** and **Colab Cycles 1080p (`final_cycles_1080p.mp4`)**, reference vs. keyframe lightbox filmstrip, L2 Downstream Readiness matrix, **Brand Spec & Hard Gate Compliance** card, L3 5×5 BARS Critic breakdown, Storyboard approval, `scene.py` viewer, interactive revision-to-revision unified diff, and inline `patch_job_script` follow-up revision form.
- **Critic Endpoint Tester**: `POST /api/critic/test-connection` probes Unsloth Studio / OpenAI / DeepSeek `/v1/models` live from the UI.

---

## 8. Offline Cycles GPU Handoff via Google Colab Free Tier (`scripts/cycles_render_entry.py`, `notebooks/colab_cycles_render.ipynb`)

To bridge deterministic local Eevee pre-vis (`final.blend`) to photorealistic glass/liquid path tracing without requiring local NVIDIA GPUs:
- **`scripts/cycles_render_entry.py`**: Headless Blender 5.3 Cycles GPU renderer supporting `OPTIX` -> `CUDA` auto-detection, GPU denoising (`OPTIX` / `OPENIMAGEDENOISE`), adaptive sampling, resumable PNG frame sequences (`--skip-existing`), fast keyframe pre-checks (`--only-frames 1,240`), and `--upgrade-cycles-glass` (restoring physical `IOR=1.50` crystal refraction, translucent `Volume Absorption` liquid lookdev, and multi-light shadows).
- **`notebooks/colab_cycles_render.ipynb`**: Reusable Google Colab Free Tier (**Tesla T4 GPU**) notebook that installs Blender 5.3.0 Linux x64, runs a 2-frame speed check, auto-paces 240-frame 1920×1080 rendering within Free Tier limits, encodes `CRF 17` H.264 MP4 via `ffmpeg`, and downloads the result.
- **1-Click Studio UI Local MP4 & Official Colab CLI / Notebook Workflow**:
  - `POST /api/jobs/{job_id}/revisions/{rev}/render-video`: 1-click local H.264 MP4 synthesis from any preview revision directly in Studio UI.
  - **Official `google-colab-cli` Direct T4 GPU Execution (`ads_video_agent/colab_cli_runner.py`)**: Installed via `uv tool install google-colab-cli` (`colab new --gpu T4`, `colab upload`, `colab exec --timeout 0`, `colab download`, `colab stop`). Exposed via `GET /api/colab/status` and `POST /api/jobs/{job_id}/revisions/{rev}/render-colab-cli` for zero-manual-upload Free Tier T4 Cycles rendering once signed in (`colab sessions`).
  - `+ New Job` `colab_cycles` mode & **Push to Colab Free Tier (T4 GPU)** modal (`GET /api/jobs/{job_id}/revisions/{rev}/colab-notebook?width=&height=&fps=&samples=&upgrade_glass=&save_to_drive=`): also supports manual `.ipynb` export + `POST /api/jobs/{job_id}/revisions/{rev}/upload-cycles-video` back-import.

---

## 9. OpenTelemetry (OTel) Standard Agent Tracing & Observability (`ads_video_agent/telemetry_otel.py`)

To make autonomous ADK agent runs, multi-provider LLM/Critic calls, Blender 5.3 renders, and L2/L4 governance decisions fully debuggable and auditable, the platform integrates **OpenTelemetry (OTel)** natively (`opentelemetry-api`, `opentelemetry-sdk`) with zero additional runtime dependencies.

### 9.1 Unified OTel Architecture & W3C Span Hierarchy

`init_otel_telemetry()` initializes a process-wide `TracerProvider` and `MeterProvider` tagged with standard OTel `Resource` attributes (`service.name`, `service.version`, `deployment.environment`, `host.arch`, `os.type`). Because Google ADK emits GenAI semantic-convention spans directly to the global `TracerProvider`, both **ADK native spans** (`invocation`, `agent_run`, `call_llm`, `execute_tool`) and **domain pipeline spans** share a single unified W3C 32-hex `trace_id`:

```text
code2video.agent.session / code2video.benchmark.case   [Root Span · W3C trace_id]
 ├── ADK invocation / agent_run / call_llm             [Google ADK native GenAI spans + events]
 │    ├── event: code2video.artifacts_injected         (ref_count, preview_count)
 │    └── event: gen_ai.model_fallback                 (503 primary -> fallback model)
 ├── code2video.spec.extract                           [Small-model or heuristic brief extraction]
 ├── code2video.blender.run / patch / render_final     [Blender 5.3 + L2 gates + M14/M15/M16]
 ├── gen_ai.chat.critic                                [Multi-provider 5×5 BARS Vision Critic]
 └── code2video.colab.render                           [Colab Free Tier T4 GPU remote render]
```

### 9.2 Full-Pipeline Span Coverage & Security Redaction

| Span Name | Source Module | Key OTel Semantic Attributes (`gen_ai.*` / `code2video.*`) |
| --- | --- | --- |
| `code2video.agent.session` / `code2video.benchmark.case` | `studio/app.py`, `benchmarks/runner.py` | `code2video.job_id`, `code2video.task_id`, `code2video.case_id`, `code2video.track`, `code2video.render.mode`, `gen_ai.request.model`, `code2video.status` |
| `code2video.spec.extract` | `ads_video_agent/spec_extractor.py` | `gen_ai.operation.name="chat"`, `gen_ai.system`, `gen_ai.request.model`, `gen_ai.response.model`, `code2video.extractor.provider`, `code2video.extractor.fallback_used`, `code2video.extractor.extracted_field_count` |
| `code2video.blender.run` / `patch` / `render_final` | `ads_video_agent/blender_tools.py` | `code2video.job_id`, `code2video.revision`, `code2video.render.mode`, `code2video.render.engine`, `code2video.render.backend`, `code2video.render.profile`, `code2video.l2.readiness_score`, `code2video.l2.cycles_ready`, `code2video.l2.bvh_penetrations`, `code2video.l4.param_ratio`, `code2video.l4.median_step_pct`, `code2video.l4.rollback_triggered` |
| `gen_ai.chat.critic` | `ads_video_agent/critic_tools.py` | `gen_ai.operation.name="chat"`, `gen_ai.system`, `gen_ai.request.model`, `gen_ai.response.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `code2video.critic.api_mode`, `code2video.critic.round`, `code2video.critic.image_max_dim`, `code2video.critic.reasoning_effort`, `code2video.critic.raw_image_bytes`, `code2video.critic.sent_image_bytes`, `code2video.critic.overall_score`, `code2video.critic.passed`, `code2video.critic.next_action`, `code2video.critic.structural_issues`, `code2video.critic.visual_prior_issues`, `code2video.critic.early_stop_triggered` |
| `code2video.colab.render` | `ads_video_agent/colab_cli_runner.py` | `code2video.colab.gpu`, `code2video.colab.samples`, `code2video.colab.width`, `code2video.colab.height`, `code2video.colab.fps`, `code2video.colab.session_name` |
| `HTTP {method} {path}` | `studio/app.py` (ASGI middleware) | `http.request.method`, `url.path`, `http.response.status_code`; extracts incoming W3C `traceparent` header, returns `X-Trace-Id` response header, and skips high-frequency polling paths (`/api/health`, `/api/tasks`, `/api/otel/*`) unless `OTEL_TRACE_POLLING=1` |

- **Secret Redaction**: `set_span_attributes()` and exporters automatically drop secret-like attribute keys (`api_key`, `apikey`, `authorization`, `auth_token`, `access_token`, `refresh_token`, `secret`, `password`, `cookie`) and never record raw base64 image payloads (only byte sizes), while preserving standard GenAI token metrics (`gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`).

### 9.3 Exporters, Standard OTel Metrics & Log Correlation

1. **Local JSONL & Ring Buffer (`LocalJsonlSpanExporter`, enabled by default)**:
   - Persists normalized OTel spans to `jobs/_otel/traces.jsonl` (overridable via `OTEL_LOCAL_TRACE_FILE`), archives job-tagged spans into `jobs/generated/<job_id>/otel_traces.jsonl`, and maintains a 600-span thread-safe in-memory ring buffer for instant Studio UI queries.
2. **Standard OTLP/HTTP JSON v1.3 (`OtlpHttpJsonSpanExporter`, opt-in)**:
   - Activated automatically when `OTEL_EXPORTER_OTLP_ENDPOINT` (or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`) is configured; exports `resourceSpans -> scopeSpans -> spans` JSON over `httpx` via `BatchSpanProcessor` with `OTEL_EXPORTER_OTLP_HEADERS` authentication—compatible out of the box with **Jaeger**, **Grafana Tempo**, **Arize Phoenix**, **Langfuse**, and **OpenTelemetry Collector**.
   - Optional terminal debugging via `OTEL_CONSOLE_EXPORT=true` (`ConsoleSpanExporter`).
3. **Standard OTel Metrics (`MeterProvider` + `InMemoryMetricReader`)**:
   - Counters: `code2video.agent.runs` (`status`, `mode`), `code2video.l4.rollbacks` (`reason`).
   - Histograms: `code2video.blender.duration_ms` (`mode`, `engine`, `backend`, `profile`, `status`), `code2video.critic.duration_ms` (`provider`, `api_mode`, `passed`), `code2video.critic.overall_score` (`provider`), `code2video.spec_extractor.duration_ms` (`provider`, `fallback`).
4. **Log Correlation (`OtelTraceLogFilter`)**:
   - Injects `otelTraceID`, `otelSpanID`, and `otelServiceName` onto Python `logging.LogRecord` objects whenever a span is active.

### 9.4 Studio UI Trace Waterfall Inspector & OTel APIs

- **Backend Endpoints (`studio/app.py`)**:
  - `GET /api/otel/status`: active OTel config, exporter status, trace/span counts, and live metrics snapshot.
  - `GET /api/otel/traces?job_id=&limit=50`: grouped traces ordered newest-first with root span name, duration, span/error counts, models, and `job_id`.
  - `GET /api/otel/traces/{trace_id}?format=ui|otlp`: full parent-child waterfall tree (`depth`, `offset_ms`, `duration_ms`, attributes, events) or downloadable standard OTLP `trace_<id>.otlp.json` (`?format=otlp`).
  - `GET /api/otel/metrics`: live OTel counter & histogram summary.
- **Studio UI (`Traces & OTel` Tab)**:
  - Displays OTel status, live metric KPIs, `job_id`-filterable trace list, color-coded parent-child timeline waterfall (LLM/ADK, Blender, Critic, Colab, HTTP, Error), clickable Span Attribute & Event inspector, 1-click **↓ Export OTLP JSON**, and a **📡 OTel Traces** jump button from any Job Workspace.
- **Configuration (`.env`)**: `OTEL_TRACES_ENABLED`, `OTEL_SERVICE_NAME`, `OTEL_DEPLOYMENT_ENV`, `OTEL_LOCAL_TRACE_FILE`, `OTEL_EXPORTER_OTLP_ENDPOINT`, `OTEL_EXPORTER_OTLP_HEADERS`, `OTEL_CONSOLE_EXPORT`.

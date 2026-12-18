/* Commercial 3D Code2Video Studio Frontend */

const state = {
  jobs: [],
  selectedJobId: null,
  selectedJobDetail: null,
  selectedRevision: null,
  selectedVideoUrl: null,
  activeCodeTab: "script",
  benchmarkCases: [],
  benchmarkTrackFilter: "",
  runs: [],
  tasks: [],
  specPresets: {},
  creationMode: "smart_parse",
  smartParsedOnce: false,
  vbenchStatus: null,
};

function esc(str) {
  if (str === null || str === undefined) return "";
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function fmtBytes(n) {
  if (!n && n !== 0) return "—";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MB`;
}

function fmtBitrate(bps) {
  if (!bps) return "—";
  return `${Math.round(bps / 1000).toLocaleString()} kbps`;
}

async function apiJson(url, opts = {}) {
  const resp = await fetch(url, opts);
  if (!resp.ok) {
    let detail = `${resp.status} ${resp.statusText}`;
    try {
      const j = await resp.json();
      if (j.detail) detail = j.detail;
    } catch (_) {}
    throw new Error(detail);
  }
  return resp.json();
}

/* ---------- Navigation & Health ---------- */

function switchTab(tabName) {
  document.querySelectorAll(".nav-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tabName);
  });
  document.querySelectorAll(".tab-panel").forEach((p) => {
    p.classList.toggle("active", p.id === `tab-${tabName}`);
  });
  if (tabName === "traces") {
    loadOtelTraces();
  }
}

async function loadHealth() {
  try {
    const h = await apiJson("/api/health");
    const elB = document.getElementById("health-blender");
    elB.textContent = h.blender_available ? "Blender 5.3 Ready" : "Blender Missing";
    elB.className = `status-chip ${h.blender_available ? "ok" : "warn"}`;

    const elM = document.getElementById("health-model");
    elM.textContent = `Gen: ${h.default_generator_model} · Critic: ${h.default_critic_provider}:${h.default_critic_model}`;
    elM.className = `status-chip ${h.api_key_configured ? "ok" : "warn"}`;

    const extBadge = document.getElementById("extractor-model-badge");
    if (extBadge && h.default_extractor_provider) {
      extBadge.textContent = `Extractor: ${h.default_extractor_provider}:${h.default_extractor_model}`;
    }

    document.getElementById("badge-case-count").textContent = h.benchmark_case_count;
    document.getElementById("badge-run-count").textContent = h.benchmark_run_count;
    const badgeTrace = document.getElementById("badge-trace-count");
    if (badgeTrace && h.otel_trace_count !== undefined) {
      badgeTrace.textContent = h.otel_trace_count;
    }
    document.getElementById("active-task-count").textContent = h.active_tasks;

    const genInput = document.getElementById("create-gen-model");
    const critInput = document.getElementById("create-critic-model");
    const baseInput = document.getElementById("create-critic-base-url");
    if (genInput && !genInput.value) genInput.placeholder = h.default_generator_model;
    if (critInput && !critInput.value) critInput.placeholder = h.default_critic_model;
    if (baseInput && !baseInput.value && h.default_critic_base_url) baseInput.placeholder = h.default_critic_base_url;
  } catch (err) {
    console.error("Health check failed:", err);
  }
}

/* ---------- Jobs List & Inspector ---------- */

async function loadJobs(autoSelect = true) {
  const listEl = document.getElementById("job-list");
  try {
    const data = await apiJson("/api/jobs");
    state.jobs = data.jobs || [];
    renderJobList();
    if (autoSelect && state.jobs.length > 0 && !state.selectedJobId) {
      await selectJob(state.jobs[0].job_id);
    }
  } catch (err) {
    listEl.innerHTML = `<div class="empty-state">Failed loading jobs: ${esc(err.message)}</div>`;
  }
}

function renderJobList() {
  const listEl = document.getElementById("job-list");
  const query = (document.getElementById("job-search").value || "").trim().toLowerCase();
  const filtered = state.jobs.filter((j) => {
    if (!query) return true;
    return (
      j.job_id.toLowerCase().includes(query) ||
      (j.product_name || "").toLowerCase().includes(query) ||
      (j.product_category || "").toLowerCase().includes(query)
    );
  });

  if (!filtered.length) {
    listEl.innerHTML = `<div class="empty-state">No matching jobs found.</div>`;
    return;
  }

  listEl.innerHTML = filtered
    .map((j) => {
      const active = j.job_id === state.selectedJobId ? "active" : "";
      const score =
        j.latest_critic_score !== null && j.latest_critic_score !== undefined
          ? `<span class="badge gold">Critic ${Number(j.latest_critic_score).toFixed(1)}</span>`
          : "";
      const cycles = j.has_cycles_video ? `<span class="badge cycles">Cycles 1080p</span>` : "";
      const statusCls = j.status === "success" ? "pass" : j.status === "error" ? "fail" : "";
      return `
        <div class="job-item ${active}" data-job-id="${esc(j.job_id)}">
          <div class="job-item-top">
            <span class="job-id">${esc(j.job_id)}</span>
            <span class="badge ${statusCls}">${esc(j.status)}</span>
          </div>
          <div class="job-product">${esc(j.product_name || "Untitled Commercial")} ${j.product_category ? `· ${esc(j.product_category)}` : ""}</div>
          <div class="job-meta-row">
            <span class="badge">${j.revision_count} rev${j.revision_count === 1 ? "" : "s"}</span>
            ${score}
            ${cycles}
          </div>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll(".job-item").forEach((el) => {
    el.addEventListener("click", () => selectJob(el.dataset.jobId));
  });
}

async function selectJob(jobId, preferredRev = null) {
  state.selectedJobId = jobId;
  renderJobList();
  const ws = document.getElementById("job-workspace");
  ws.innerHTML = `<div class="empty-state large">Loading ${esc(jobId)}…</div>`;

  try {
    const detail = await apiJson(`/api/jobs/${encodeURIComponent(jobId)}`);
    state.selectedJobDetail = detail;
    const revs = detail.revisions || [];
    if (preferredRev && revs.some((r) => r.revision === preferredRev)) {
      state.selectedRevision = preferredRev;
    } else if (revs.length) {
      state.selectedRevision = revs[revs.length - 1].revision;
    } else {
      state.selectedRevision = null;
    }
    state.selectedVideoUrl = null;
    await renderJobWorkspace();
  } catch (err) {
    ws.innerHTML = `<div class="empty-state large">Error loading job: ${esc(err.message)}</div>`;
  }
}

function findBestCriticForDisplay(detail, revObj) {
  if (revObj && revObj.critic) return revObj.critic;
  const revs = detail.revisions || [];
  for (let i = revs.length - 1; i >= 0; i--) {
    if (revs[i].critic) return revs[i].critic;
  }
  return null;
}

function findPreviewFramesForDisplay(detail, revObj) {
  if (revObj && revObj.preview_frame_urls && revObj.preview_frame_urls.length) {
    return { rev: revObj.revision, frames: revObj.preview_frame_urls };
  }
  const revs = detail.revisions || [];
  for (let i = revs.length - 1; i >= 0; i--) {
    if (revs[i].preview_frame_urls && revs[i].preview_frame_urls.length) {
      return { rev: revs[i].revision, frames: revs[i].preview_frame_urls };
    }
  }
  return { rev: null, frames: [] };
}

async function renderJobWorkspace() {
  const ws = document.getElementById("job-workspace");
  const detail = state.selectedJobDetail;
  if (!detail) return;

  const revs = detail.revisions || [];
  const revObj = revs.find((r) => r.revision === state.selectedRevision) || revs[revs.length - 1] || null;
  const plan = detail.plan || null;
  const telemetry = (revObj && revObj.telemetry) || {};
  const readiness = telemetry.downstream_readiness || {};
  const meta = (revObj && revObj.meta) || {};
  const videoMeta = meta.video_metadata || null;
  const critic = findBestCriticForDisplay(detail, revObj);
  const previewPack = findPreviewFramesForDisplay(detail, revObj);

  const videos = (revObj && revObj.videos) || [];
  if (!state.selectedVideoUrl && videos.length) {
    state.selectedVideoUrl = videos[0].url;
  }

  const revPillsHtml = revs
    .map((r) => {
      const act = revObj && r.revision === revObj.revision ? "active" : "";
      const isRolledBack = r.meta && r.meta.status === "rolled_back_regression";
      const hasCyc = (r.videos || []).some((v) => v.filename.includes("cycles"));
      const suffix = isRolledBack ? " ↩" : hasCyc ? " ★" : r.has_video ? " ▶" : "";
      return `<button class="rev-pill ${act}" data-rev="${esc(r.revision)}" title="${isRolledBack ? "Rolled back due to L2/Spec regression" : ""}">${esc(r.revision)}${suffix}</button>`;
    })
    .join("");

  const hasLocalMp4 = videos.some((v) => v.filename === "final.mp4");
  const videoSwitcherHtml = videos.length
    ? videos
        .map((v) => {
          const isCur = v.url === state.selectedVideoUrl;
          const cls = v.filename.includes("cycles")
            ? isCur
              ? "btn btn-primary"
              : "btn btn-cyan"
            : isCur
            ? "btn btn-primary"
            : "btn";
          return `<button class="${cls}" data-video-url="${esc(v.url)}">${esc(v.label)} (${fmtBytes(v.size_bytes)})</button>`;
        })
        .join("")
    : `<span class="muted">No final MP4 yet (preview keyframes only).</span>
       ${revObj ? `<button id="btn-render-local-video-inline" class="btn btn-primary" type="button">▶ Synthesize Local MP4 (Eevee)</button>` : ""}`;

  const hasPreviewFrames = Boolean(revObj && revObj.preview_frame_urls && revObj.preview_frame_urls.length);
  const criticCleared = Boolean(
    critic &&
      (critic.passed ||
        ["render_final", "handoff_downstream_early_stop", "max_rounds_reached"].includes(critic.next_action))
  );
  const actionBtns = `
    ${hasPreviewFrames ? `<button id="btn-run-critic" class="btn ${criticCleared ? "" : "btn-primary"}" type="button">🔍 ${critic ? "Re-run Vision Critic" : "Run Vision Critic (Required)"}</button>` : ""}
    ${revObj ? `<select id="local-render-preset" class="btn" style="padding:5px 8px;font-size:12px" title="Local Apple Silicon / GPU Render Preset">
      <option value="CYCLES:fast" selected>Cycles Metal Fast (~2.2s/f, 75%→HD)</option>
      <option value="CYCLES:balanced">Cycles Metal Balanced (~3.7s/f, 100%)</option>
      <option value="BLENDER_EEVEE:balanced">Eevee Metal Optimized (~2.8s/f)</option>
      <option value="CYCLES:quality">Cycles Metal Quality (64spp)</option>
    </select>` : ""}
    ${revObj ? `<button id="btn-render-local-video" class="btn ${hasLocalMp4 || !criticCleared ? "" : "btn-primary"}" type="button" title="${criticCleared ? "" : "Run Vision Critic first to unlock final video render"}">${hasLocalMp4 ? "↻ Re-render Local MP4" : "▶ Render Local MP4"}</button>` : ""}
    ${revObj && revObj.blend_url ? `<a class="btn" href="${esc(revObj.blend_url)}" download>↓ final.blend</a>` : ""}
    ${revObj && revObj.colab_notebook_url ? `<button id="btn-open-colab-modal" class="btn btn-cyan" type="button">🚀 Push to Colab Free Tier (T4 GPU)</button>` : ""}
    <button id="btn-view-job-traces" class="btn" type="button" title="Inspect OpenTelemetry traces for this job">📡 OTel Traces</button>
  `;

  // Readiness Checks Matrix
  const checks = readiness.checks || {};
  const checkEntries = Object.entries(checks)
    .map(([k, v]) => {
      const cls = v === true ? "pass" : v === false ? "fail" : "";
      const lbl = v === true ? "PASS" : v === false ? "FAIL" : "N/A";
      return `<div class="check-item"><span>${esc(k)}</span><span class="badge ${cls}">${lbl}</span></div>`;
    })
    .join("");

  // Critic Bars
  let criticHtml = `
    <div class="card-header">
      <div>
        <h3>L3 Vision Critic (Mandatory Stage)</h3>
        <div class="muted">Vision Critic must evaluate preview keyframes before final video or Colab GPU export.</div>
      </div>
      <span class="badge major">REQUIRED</span>
    </div>
    <div class="empty-state" style="padding:18px">
      No Vision Critic evaluation recorded for this revision yet.
      ${hasPreviewFrames ? `<div style="margin-top:12px"><button id="btn-run-critic-inline" class="btn btn-primary" type="button">🔍 Run Vision Critic Now</button></div>` : ""}
    </div>
  `;
  if (critic) {
    const scores = critic.scores || {};
    const evidence = critic.evidence || {};
    const barsHtml = Object.entries(scores)
      .map(([k, val]) => {
        const pct = Math.min(100, Math.max(0, (Number(val) / 5) * 100));
        return `
          <div class="bar-row">
            <div class="bar-row-head">
              <span>${esc(k)}</span>
              <strong>${esc(val)} / 5</strong>
            </div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
            ${evidence[k] ? `<div class="bar-evidence">${esc(evidence[k])}</div>` : ""}
          </div>
        `;
      })
      .join("");

    const issuesHtml = (critic.issues || [])
      .map(
        (iss) => `
        <div class="issue-card ${esc(iss.severity)}">
          <div class="job-item-top">
            <strong>${esc(iss.category)}</strong>
            <div class="flex-row" style="gap:6px">
              ${iss.defect_class ? `<span class="badge">${esc(iss.defect_class)}</span>` : ""}
              <span class="badge ${esc(iss.severity)}">${esc(iss.severity)}</span>
            </div>
          </div>
          <div style="margin-top:4px">${esc(iss.description)}</div>
          <div class="muted" style="margin-top:4px">Fix: ${esc(iss.actionable_fix)}</div>
        </div>
      `
      )
      .join("");

    const historyPills = (detail.critic_history || [])
      .map(
        (h) =>
          `<span class="badge ${h.passed ? "pass" : "major"}">R${esc(h.critic_round)} (${esc(h.revision)}): ${Number(h.overall_score).toFixed(1)}</span>`
      )
      .join(" ");

    criticHtml = `
      <div class="card-header">
        <div>
          <h3>L3 Vision Critic (${esc(critic.revision)} · Round ${esc(critic.critic_round)}/${esc(critic.max_rounds)})</h3>
          <div class="muted">Model: ${esc(critic.model_used)} · Rubric: ${esc(critic.rubric_version)}</div>
        </div>
        <div class="flex-row">
          <span class="badge ${critic.passed ? "pass" : "major"}">${critic.passed ? "PASSED" : "BELOW GATE"}</span>
          <strong style="font-size:18px;color:var(--accent)">${Number(critic.overall_score).toFixed(2)} / 5.00</strong>
        </div>
      </div>
      ${historyPills ? `<div style="margin-bottom:12px;display:flex;gap:6px;flex-wrap:wrap">${historyPills}</div>` : ""}
      ${
        critic.early_stop_triggered
          ? `<div class="issue-card minor" style="margin-bottom:12px">
              <div class="job-item-top">
                <strong>M17 Early-Stop Handoff Triggered</strong>
                <span class="badge pass">→ ${esc(critic.recommended_downstream_handoff || "cycles_gpu")}</span>
              </div>
              <div class="muted" style="margin-top:4px">${esc(critic.early_stop_reason || "")}</div>
            </div>`
          : ""
      }
      <div>${barsHtml}</div>
      ${critic.summary ? `<p class="muted" style="margin-top:10px">${esc(critic.summary)}</p>` : ""}
      ${issuesHtml}
    `;
  }

  // Reference & Preview Filmstrip
  const refCards = (detail.references || [])
    .map(
      (r) => `
      <div class="thumb-card" data-lightbox-src="${esc(r.url)}" data-lightbox-cap="REF (${esc(r.role)}): ${esc(r.filename)}">
        <img src="${esc(r.url)}" alt="${esc(r.filename)}" />
        <div class="thumb-caption">REF · ${esc(r.role)}</div>
      </div>
    `
    )
    .join("");

  const previewCards = previewPack.frames
    .map(
      (f) => `
      <div class="thumb-card" data-lightbox-src="${esc(f.url)}" data-lightbox-cap="${esc(previewPack.rev)} / ${esc(f.filename)}">
        <img src="${esc(f.url)}" alt="${esc(f.filename)}" />
        <div class="thumb-caption">${esc(previewPack.rev)} · ${esc(f.filename)}</div>
      </div>
    `
    )
    .join("");

  // Storyboard Plan Section
  let planHtml = `<div class="muted">No plan.json persisted for this job.</div>`;
  if (plan) {
    const shotsHtml = (plan.scenes || [])
      .map(
        (s) => `
        <div class="shot-card">
          <div class="job-item-top">
            <strong>${esc(s.id)}</strong>
            <span class="badge mono">F${esc(s.start_frame)}–${esc(s.end_frame)}</span>
          </div>
          <div style="margin-top:6px;font-size:12.5px">${esc(s.visual_goal)}</div>
          <div class="muted" style="margin-top:4px">Camera: ${esc(s.camera_action)}</div>
          ${s.lighting_mood ? `<div class="muted">Mood: ${esc(s.lighting_mood)}</div>` : ""}
        </div>
      `
      )
      .join("");
    const approveBtn =
      plan.approval_status === "draft"
        ? `<button id="btn-approve-plan" class="btn btn-primary">Approve Storyboard</button>`
        : "";
    planHtml = `
      <div class="card-header">
        <div>
          <h3>Storyboard Plan · ${esc(plan.product_name || "")}</h3>
          <div class="muted">${esc(plan.duration_seconds)}s @ ${esc(plan.fps)}fps · ${(plan.resolution || []).join("×")} · Approval: <strong>${esc(plan.approval_status)}</strong></div>
        </div>
        ${approveBtn}
      </div>
      <p class="muted" style="margin-top:0">${esc(plan.design_spec || "")}</p>
      <div class="shot-list">${shotsHtml}</div>
    `;
  }

  const stagePlanCls = plan ? "pass" : "";
  const stageL2Cls = readiness.cycles_ready ? "pass" : revObj ? "fail" : "";
  const stageCriticCls = criticCleared ? "pass" : critic ? "fail" : "major";
  const stageCriticLbl = criticCleared ? "CLEARED" : critic ? "NEEDS FIX" : "REQUIRED";
  const stageVideoCls = videos.length ? "pass" : "";

  ws.innerHTML = `
    <!-- Header Card -->
    <div class="card">
      <div class="card-header">
        <div>
          <h2 class="mono">${esc(detail.job_id)} ${plan && plan.product_name ? `· ${esc(plan.product_name)}` : ""}</h2>
          <div class="muted">${esc(meta.revision_note || (detail.request && detail.request.raw_prompt) || "")}</div>
        </div>
        <div class="flex-row">${actionBtns}</div>
      </div>
      <div class="flex-row" style="gap:8px;flex-wrap:wrap;margin:10px 0 12px;font-size:12px">
        <span class="badge ${stagePlanCls}">1. Storyboard ${plan ? "✓" : "—"}</span>
        <span class="muted">→</span>
        <span class="badge ${stageL2Cls}">2. Preview + L2 Gates ${readiness.cycles_ready ? "✓" : "…"}</span>
        <span class="muted">→</span>
        <span class="badge ${stageCriticCls}">3. Vision Critic (Mandatory): ${stageCriticLbl}</span>
        <span class="muted">→</span>
        <span class="badge ${stageVideoCls}">4. Final Video / Colab GPU ${videos.length ? "✓" : "—"}</span>
      </div>
      <div class="rev-strip">${revPillsHtml}</div>
    </div>

    <!-- Video & Keyframes Stage -->
    <div class="card">
      <div class="card-header">
        <h3>Render Output &amp; Keyframe Comparison</h3>
        <div class="video-switcher">${videoSwitcherHtml}</div>
      </div>
      ${
        state.selectedVideoUrl
          ? `<div class="video-stage" style="margin-bottom:14px"><video controls playsinline preload="metadata" src="${esc(state.selectedVideoUrl)}"></video></div>`
          : ""
      }
      <div class="filmstrip">${refCards}${previewCards || `<div class="muted">No preview frames.</div>`}</div>
    </div>

    <!-- L2 Downstream Readiness + L3 Vision Critic -->
    <div class="two-col">
      <div class="card">
        <div class="card-header">
          <h3>L2 Downstream Readiness</h3>
          <div class="flex-row">
            <span class="badge ${readiness.cycles_ready ? "pass" : "fail"}">Cycles: ${readiness.cycles_ready ? "READY" : "NO"}</span>
            <span class="badge ${readiness.i2v_ready === true ? "pass" : readiness.i2v_ready === false ? "fail" : ""}">I2V: ${readiness.i2v_ready === true ? "READY" : readiness.i2v_ready === false ? "NO" : "N/A"}</span>
          </div>
        </div>
        <div class="three-col">
          <div class="kpi-card">
            <div class="kpi-label">Readiness Score</div>
            <div class="kpi-val" style="color:var(--green)">${readiness.readiness_score !== undefined ? Number(readiness.readiness_score).toFixed(2) : "—"}</div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Geometry</div>
            <div class="kpi-val">${telemetry.total_vertex_count ?? "—"} <span class="muted">verts</span></div>
          </div>
          <div class="kpi-card">
            <div class="kpi-label">Video Bitrate</div>
            <div class="kpi-val">${videoMeta ? fmtBitrate(videoMeta.bit_rate) : "—"}</div>
          </div>
        </div>
        <div class="check-grid">${checkEntries}</div>
        ${
          telemetry.phase1_metrics
            ? `<div class="muted" style="margin-top:8px;font-size:12px">
                <strong>Phase 1 L2:</strong>
                M11 Penetrations: ${telemetry.bvh_penetration_count ?? "—"} (max ${telemetry.max_penetration_depth_mm ?? 0}mm) ·
                M10 Contact: gap ${telemetry.contact_vertical_gap_mm ?? "—"}mm / slip ${telemetry.contact_tangential_slip_mm ?? "—"}mm ·
                M01 Cam: ${telemetry.camera_trajectory_error_pct ?? "—"}% / ${telemetry.camera_heading_error_deg ?? "—"}° ·
                M06 Timing: ±${telemetry.event_timing_error_frames ?? "—"}f
              </div>`
            : ""
        }
        ${
          meta && meta.code_governance
            ? `<div class="muted" style="margin-top:6px;font-size:12px">
                <strong>Phase 2 L4 Gov:</strong>
                M14 Named Params: ${
                  meta.code_governance.M14_parameterization
                    ? `${Math.round(Number(meta.code_governance.M14_parameterization.named_numeric_param_ratio || 0) * 100)}%`
                    : "—"
                }${
                  meta.code_governance.M16_refinement_step &&
                  meta.code_governance.M16_refinement_step.median_step_size_pct !== null &&
                  meta.code_governance.M16_refinement_step.median_step_size_pct !== undefined
                    ? ` · M16 Step: ${meta.code_governance.M16_refinement_step.median_step_size_pct}%`
                    : ""
                }${
                  meta.status === "rolled_back_regression"
                    ? ` · <span style="color:var(--red)">M15 ROLLED BACK → ${esc(meta.rolled_back_to || "")}</span>`
                    : meta.code_governance.M15_regression
                    ? ` · M15 Regressions: ${(meta.code_governance.M15_regression.regressed_checks || []).length}`
                    : ""
                }
              </div>`
            : ""
        }
        <div class="muted" style="margin-top:10px">
          Scale: ${telemetry.max_dimension_m ?? "—"}m · Engine: ${esc(telemetry.render_engine || "—")}${telemetry.render_backend ? ` (${esc(telemetry.render_backend)}${telemetry.render_profile ? `/${esc(telemetry.render_profile)}` : ""})` : ""} · Raytracing: ${telemetry.eevee_raytracing ? "ON" : "OFF"} · PBR: ${telemetry.pbr_material_ratio ?? "—"} · Motion: ${telemetry.motion_detected ? "YES" : "NO"}
        </div>
      </div>

      <div class="card">${criticHtml}</div>
    </div>

    <!-- L2.5 Open-Source Video Benchmark (VBench / VBench++) -->
    <div class="card" id="vbench-card">${_renderVbenchCardHtml(revObj, videos)}</div>

    <!-- Storyboard -->
    <div class="card">${planHtml}</div>

    ${
      detail.commercial_spec
        ? `<div class="card">
            <div class="card-header">
              <h3>Brand Spec &amp; Hard Gate Compliance · ${esc(detail.commercial_spec.brand_name || "")}</h3>
              ${
                detail.spec_gate
                  ? `<span class="badge ${detail.spec_gate.passed ? "pass" : "fail"}">${detail.spec_gate.passed ? "SPEC GATES PASSED" : "SPEC GATE FAILED"} (${Number(detail.spec_gate.score || 0).toFixed(2)})</span>`
                  : ""
              }
            </div>
            <div class="check-grid">
              ${Object.entries((detail.spec_gate && detail.spec_gate.checks) || {})
                .map(([k, v]) => {
                  const cls = v === true ? "pass" : v === false ? "fail" : "";
                  const lbl = v === true ? "PASS" : v === false ? "FAIL" : "N/A";
                  return `<div class="check-item"><span>${esc(k)}</span><span class="badge ${cls}">${lbl}</span></div>`;
                })
                .join("")}
            </div>
          </div>`
        : ""
    }

    <!-- Code & Diff Inspector + Targeted Edit -->
    <div class="card">
      <div class="card-header">
        <h3>Script, Diff &amp; Logs (${esc(revObj ? revObj.revision : "")})</h3>
        <div class="subtabs">
          <button class="subtab ${state.activeCodeTab === "script" ? "active" : ""}" data-code-tab="script">scene.py</button>
          <button class="subtab ${state.activeCodeTab === "diff" ? "active" : ""}" data-code-tab="diff">Revision Diff</button>
          <button class="subtab ${state.activeCodeTab === "log" ? "active" : ""}" data-code-tab="log">blender.log</button>
        </div>
      </div>
      <div id="diff-controls" class="${state.activeCodeTab === "diff" ? "flex-row" : "hidden"}" style="margin-bottom:10px">
        <span class="muted">From:</span>
        <select id="diff-from"></select>
        <span class="muted">To:</span>
        <select id="diff-to"></select>
        <button id="btn-compute-diff" class="btn">Compare</button>
        <span id="diff-stats" class="muted"></span>
      </div>
      <pre id="code-viewer" class="code-box">Loading…</pre>
    </div>

    <!-- Incremental Edit Form -->
    <div class="card">
      <div class="card-header">
        <h3>Targeted Incremental Edit (patch_job_script)</h3>
        <span class="muted">Modify lighting, materials, or animation on ${esc(detail.job_id)} while preserving untouched geometry.</span>
      </div>
      <form id="revise-job-form" class="form-stack">
        <textarea id="revise-prompt" rows="2" required placeholder="e.g. Add a cool cyan rim kicker light in setup_stage_and_lighting and increase cap lift height by 20%…"></textarea>
        <div class="flex-row">
          <select id="revise-mode">
            <option value="preview">preview</option>
            <option value="final">final</option>
            <option value="colab_cycles">colab_cycles (Colab T4 GPU)</option>
          </select>
          <button type="submit" class="btn btn-primary">Submit Incremental Revision</button>
          <span id="revise-feedback" class="muted"></span>
        </div>
      </form>
    </div>
  `;

  // Bind workspace events
  ws.querySelectorAll(".rev-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.selectedRevision = b.dataset.rev;
      state.selectedVideoUrl = null;
      renderJobWorkspace();
    });
  });

  ws.querySelectorAll("[data-video-url]").forEach((b) => {
    b.addEventListener("click", () => {
      state.selectedVideoUrl = b.dataset.videoUrl;
      renderJobWorkspace();
    });
  });

  ws.querySelectorAll("[data-lightbox-src]").forEach((el) => {
    el.addEventListener("click", () => openLightbox(el.dataset.lightboxSrc, el.dataset.lightboxCap));
  });

  const btnViewTraces = document.getElementById("btn-view-job-traces");
  if (btnViewTraces) {
    btnViewTraces.addEventListener("click", () => {
      const filterInput = document.getElementById("trace-job-filter");
      if (filterInput) filterInput.value = detail.job_id;
      switchTab("traces");
    });
  }

  _bindVbenchCardEvents(detail.job_id, revObj, videos);

  const triggerLocalVideoRender = async (btnEl) => {
    if (!revObj) return;
    const origText = btnEl.textContent;
    btnEl.disabled = true;
    btnEl.textContent = "Rendering MP4…";
    try {
      const presetEl = document.getElementById("local-render-preset");
      const presetVal = (presetEl && presetEl.value) ? presetEl.value : "CYCLES:fast";
      const [renderEngine, renderProfile] = presetVal.split(":");
      const res = await apiJson(
        `/api/jobs/${encodeURIComponent(detail.job_id)}/revisions/${encodeURIComponent(revObj.revision)}/render-video`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            render_engine: renderEngine || "CYCLES",
            render_profile: renderProfile || "fast",
          }),
        }
      );
      document.getElementById("tasks-drawer").classList.remove("hidden");
      loadTasks();
      const poll = setInterval(async () => {
        try {
          const t = await apiJson(`/api/tasks/${encodeURIComponent(res.task_id)}`);
          loadTasks();
          if (t.status === "completed" || t.status === "failed") {
            clearInterval(poll);
            btnEl.disabled = false;
            btnEl.textContent = origText;
            if (t.status === "completed") {
              await loadJobs(false);
              await selectJob(detail.job_id, revObj.revision);
            } else {
              alert(`Video render failed: ${t.error || "Unknown error"}`);
            }
          }
        } catch (_) {
          clearInterval(poll);
          btnEl.disabled = false;
          btnEl.textContent = origText;
        }
      }, 3000);
    } catch (err) {
      btnEl.disabled = false;
      btnEl.textContent = origText;
      alert(`Failed to start video render: ${err.message}`);
    }
  };

  const triggerVisionCritic = async (btnEl) => {
    if (!revObj) return;
    const origText = btnEl.textContent;
    btnEl.disabled = true;
    btnEl.textContent = "Running Vision Critic…";
    try {
      const res = await apiJson(
        `/api/jobs/${encodeURIComponent(detail.job_id)}/revisions/${encodeURIComponent(revObj.revision)}/run-critic`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({}),
        }
      );
      document.getElementById("tasks-drawer").classList.remove("hidden");
      loadTasks();
      const poll = setInterval(async () => {
        try {
          const t = await apiJson(`/api/tasks/${encodeURIComponent(res.task_id)}`);
          loadTasks();
          if (t.status === "completed" || t.status === "failed") {
            clearInterval(poll);
            btnEl.disabled = false;
            btnEl.textContent = origText;
            if (t.status === "completed") {
              await loadJobs(false);
              await selectJob(detail.job_id, revObj.revision);
            } else {
              alert(`Vision Critic failed: ${t.error || "Unknown error"}`);
            }
          }
        } catch (_) {
          clearInterval(poll);
          btnEl.disabled = false;
          btnEl.textContent = origText;
        }
      }, 2500);
    } catch (err) {
      btnEl.disabled = false;
      btnEl.textContent = origText;
      alert(`Failed to run Vision Critic: ${err.message}`);
    }
  };

  const criticBtn = document.getElementById("btn-run-critic");
  if (criticBtn) criticBtn.addEventListener("click", () => triggerVisionCritic(criticBtn));
  const criticBtnInline = document.getElementById("btn-run-critic-inline");
  if (criticBtnInline) criticBtnInline.addEventListener("click", () => triggerVisionCritic(criticBtnInline));

  const renderBtn = document.getElementById("btn-render-local-video");
  if (renderBtn) renderBtn.addEventListener("click", () => triggerLocalVideoRender(renderBtn));
  const renderBtnInline = document.getElementById("btn-render-local-video-inline");
  if (renderBtnInline) renderBtnInline.addEventListener("click", () => triggerLocalVideoRender(renderBtnInline));

  const colabBtn = document.getElementById("btn-open-colab-modal");
  if (colabBtn && revObj) {
    colabBtn.addEventListener("click", () => openColabModal(detail.job_id, revObj, telemetry));
  }

  const approveBtn = document.getElementById("btn-approve-plan");
  if (approveBtn) {
    approveBtn.addEventListener("click", async () => {
      await apiJson(`/api/jobs/${encodeURIComponent(detail.job_id)}/plan/approval`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ approval_status: "approved" }),
      });
      await selectJob(detail.job_id, state.selectedRevision);
    });
  }

  // Populate diff selectors
  const diffFrom = document.getElementById("diff-from");
  const diffTo = document.getElementById("diff-to");
  revs.forEach((r) => {
    diffFrom.add(new Option(r.revision, r.revision));
    diffTo.add(new Option(r.revision, r.revision));
  });
  if (revs.length >= 2) {
    const curIdx = revs.findIndex((r) => r.revision === (revObj && revObj.revision));
    const prevIdx = Math.max(0, curIdx - 1);
    diffFrom.value = revs[prevIdx].revision;
    diffTo.value = revs[Math.max(0, curIdx)].revision;
  }

  ws.querySelectorAll("[data-code-tab]").forEach((b) => {
    b.addEventListener("click", () => {
      state.activeCodeTab = b.dataset.codeTab;
      ws.querySelectorAll("[data-code-tab]").forEach((x) => x.classList.toggle("active", x === b));
      document.getElementById("diff-controls").classList.toggle("hidden", state.activeCodeTab !== "diff");
      loadCodePanel();
    });
  });

  document.getElementById("btn-compute-diff").addEventListener("click", loadCodePanel);

  document.getElementById("revise-job-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("revise-feedback");
    fb.textContent = "Submitting…";
    try {
      const res = await apiJson(`/api/jobs/${encodeURIComponent(detail.job_id)}/revise`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          edit_prompt: document.getElementById("revise-prompt").value,
          mode: document.getElementById("revise-mode").value,
        }),
      });
      fb.textContent = `Queued task ${res.task_id}`;
      openTasksDrawer();
      await loadTasks();
    } catch (err) {
      fb.textContent = `Error: ${err.message}`;
    }
  });

  await loadCodePanel();
}

async function loadCodePanel() {
  const viewer = document.getElementById("code-viewer");
  if (!viewer || !state.selectedJobId || !state.selectedRevision) return;
  viewer.textContent = "Loading…";

  try {
    if (state.activeCodeTab === "diff") {
      const fromRev = document.getElementById("diff-from").value;
      const toRev = document.getElementById("diff-to").value;
      if (!fromRev || !toRev) {
        viewer.textContent = "Need at least 2 revisions to compare.";
        return;
      }
      const d = await apiJson(
        `/api/jobs/${encodeURIComponent(state.selectedJobId)}/diff?from_rev=${encodeURIComponent(fromRev)}&to_rev=${encodeURIComponent(toRev)}`
      );
      document.getElementById("diff-stats").textContent = d.identical
        ? "Identical scripts"
        : `+${d.added_lines} / -${d.removed_lines} lines`;
      if (!d.diff) {
        viewer.textContent = "(No differences)";
        return;
      }
      viewer.innerHTML = d.diff
        .split("\n")
        .map((line) => {
          if (line.startsWith("+") && !line.startsWith("+++")) return `<span class="diff-add">${esc(line)}</span>`;
          if (line.startsWith("-") && !line.startsWith("---")) return `<span class="diff-del">${esc(line)}</span>`;
          if (line.startsWith("@@")) return `<span class="diff-hunk">${esc(line)}</span>`;
          return `<span>${esc(line)}</span>\n`;
        })
        .join("");
    } else {
      const data = await apiJson(
        `/api/jobs/${encodeURIComponent(state.selectedJobId)}/revisions/${encodeURIComponent(state.selectedRevision)}/script`
      );
      viewer.textContent =
        state.activeCodeTab === "log" ? data.blender_log || "(Empty log)" : data.script || "(Empty script)";
    }
  } catch (err) {
    viewer.textContent = `Failed to load: ${err.message}`;
  }
}

/* ---------- Structured Commercial Spec & Create New Job ---------- */

function readSpecFromForm() {
  const aspect = document.getElementById("spec-aspect").value;
  const dims = {
    "16:9_hd": [1280, 720],
    "16:9_fhd": [1920, 1080],
    "9:16_vertical": [1080, 1920],
    "1:1_square": [1080, 1080],
    "4:5_social": [1080, 1350],
  }[aspect] || [1280, 720];

  const heightRaw = document.getElementById("spec-height-m").value.trim();
  const mandatory = document.getElementById("spec-mandatory").value
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);
  const forbidden = document.getElementById("spec-forbidden").value
    .split("\n")
    .map((s) => s.trim())
    .filter(Boolean);

  return {
    spec_version: "1.0",
    brand_name: document.getElementById("spec-brand-name").value.trim() || "Studio Brand",
    product_name: "hero_product",
    product_category: "consumer_product",
    physical_height_m: heightRaw ? parseFloat(heightRaw) : null,
    deliverable: {
      aspect_preset: aspect,
      width: dims[0],
      height: dims[1],
      fps: parseInt(document.getElementById("spec-fps").value, 10),
      duration_seconds: parseFloat(document.getElementById("spec-duration").value),
      safe_margin_ratio: parseFloat(document.getElementById("spec-margin").value),
    },
    motion: {
      camera_movement: document.getElementById("spec-camera").value,
      product_action: document.getElementById("spec-action").value,
      motion_pacing: document.getElementById("spec-pacing").value,
      lens_mm: parseInt(document.getElementById("spec-lens").value, 10) || 42,
      require_motion:
        document.getElementById("spec-camera").value !== "static_packshot" ||
        document.getElementById("spec-action").value !== "none_hero_still",
    },
    color: {
      primary_hex: document.getElementById("spec-hex-primary").value.trim() || "#E08E26",
      accent_hex: document.getElementById("spec-hex-accent").value.trim() || "#E2C058",
      backdrop_hex: document.getElementById("spec-hex-backdrop").value.trim() || "#14171D",
      color_mood: document.getElementById("spec-mood").value,
      view_look: document.getElementById("spec-look").value,
    },
    surface: {
      hero_material_class: document.getElementById("spec-mat-class").value,
      smoothness_preset: document.getElementById("spec-smoothness").value,
      roughness_target: parseFloat(document.getElementById("spec-roughness").value),
      metallic_finish: document.getElementById("spec-metallic").value,
      bevel_precision: "crisp_micro",
      forbid_emissive_washout: true,
    },
    lighting: {
      lighting_rig: document.getElementById("spec-lighting").value,
      reflection_environment: "studio_softbox_strips",
      dof_policy: document.getElementById("spec-dof").value,
      min_light_count: parseInt(document.getElementById("spec-min-lights").value, 10) || 3,
    },
    gates: {
      require_cycles_ready: true,
      require_i2v_ready: true,
      min_pbr_ratio: parseFloat(document.getElementById("spec-min-pbr").value) || 0.9,
      min_vertex_count: parseInt(document.getElementById("spec-min-verts").value, 10) || 400,
      min_critic_overall_score: parseFloat(document.getElementById("spec-min-critic").value) || 4.0,
      min_critic_criterion_score: 3,
      forbid_critical_issues: true,
      forbid_major_issues: false,
    },
    mandatory_elements: mandatory,
    forbidden_elements: forbidden,
  };
}

function applySpecToForm(spec) {
  if (!spec) return;
  const d = spec.deliverable || {};
  const m = spec.motion || {};
  const c = spec.color || {};
  const s = spec.surface || {};
  const lt = spec.lighting || {};
  const g = spec.gates || {};

  if (d.aspect_preset) document.getElementById("spec-aspect").value = d.aspect_preset;
  if (d.fps) document.getElementById("spec-fps").value = String(d.fps);
  if (d.duration_seconds) document.getElementById("spec-duration").value = String(d.duration_seconds);
  if (d.safe_margin_ratio) document.getElementById("spec-margin").value = String(d.safe_margin_ratio);

  if (m.camera_movement) document.getElementById("spec-camera").value = m.camera_movement;
  if (m.product_action) document.getElementById("spec-action").value = m.product_action;
  if (m.motion_pacing) document.getElementById("spec-pacing").value = m.motion_pacing;
  if (m.lens_mm) document.getElementById("spec-lens").value = String(m.lens_mm);

  if (c.color_mood) document.getElementById("spec-mood").value = c.color_mood;
  if (c.view_look) document.getElementById("spec-look").value = c.view_look;
  if (c.primary_hex) {
    document.getElementById("spec-color-primary").value = c.primary_hex;
    document.getElementById("spec-hex-primary").value = c.primary_hex;
  }
  if (c.accent_hex) {
    document.getElementById("spec-color-accent").value = c.accent_hex;
    document.getElementById("spec-hex-accent").value = c.accent_hex;
  }
  if (c.backdrop_hex) {
    document.getElementById("spec-color-backdrop").value = c.backdrop_hex;
    document.getElementById("spec-hex-backdrop").value = c.backdrop_hex;
  }

  if (s.hero_material_class) document.getElementById("spec-mat-class").value = s.hero_material_class;
  if (s.smoothness_preset) document.getElementById("spec-smoothness").value = s.smoothness_preset;
  if (s.roughness_target !== undefined) document.getElementById("spec-roughness").value = String(s.roughness_target);
  if (s.metallic_finish) document.getElementById("spec-metallic").value = s.metallic_finish;

  if (lt.lighting_rig) document.getElementById("spec-lighting").value = lt.lighting_rig;
  if (lt.dof_policy) document.getElementById("spec-dof").value = lt.dof_policy;
  if (lt.min_light_count) document.getElementById("spec-min-lights").value = String(lt.min_light_count);

  if (spec.brand_name) document.getElementById("spec-brand-name").value = spec.brand_name;
  document.getElementById("spec-height-m").value = spec.physical_height_m ?? "";
  if (g.min_vertex_count) document.getElementById("spec-min-verts").value = String(g.min_vertex_count);
  if (g.min_pbr_ratio) document.getElementById("spec-min-pbr").value = String(g.min_pbr_ratio);
  if (g.min_critic_overall_score) document.getElementById("spec-min-critic").value = String(g.min_critic_overall_score);

  document.getElementById("spec-mandatory").value = (spec.mandatory_elements || []).join("\n");
  document.getElementById("spec-forbidden").value = (spec.forbidden_elements || []).join("\n");
  syncSpecLabels();
}

function syncSpecLabels() {
  const dur = parseFloat(document.getElementById("spec-duration").value);
  const fps = parseInt(document.getElementById("spec-fps").value, 10);
  const frames = Math.min(360, Math.round(dur * fps));
  document.getElementById("spec-duration-val").textContent = `${dur.toFixed(1)}s (${frames}f)`;
  const margin = parseFloat(document.getElementById("spec-margin").value);
  document.getElementById("spec-margin-val").textContent = `${Math.round(margin * 100)}%`;
  const rough = parseFloat(document.getElementById("spec-roughness").value);
  document.getElementById("spec-roughness-val").textContent = rough.toFixed(2);
}

async function refreshCompiledPreview() {
  const box = document.getElementById("compiled-prompt-preview");
  try {
    const spec = readSpecFromForm();
    const prompt = document.getElementById("create-prompt").value.trim() || "Showcase hero commercial product.";
    const res = await apiJson("/api/specs/compile", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, spec }),
    });
    box.textContent = res.compiled_prompt;
  } catch (err) {
    box.textContent = `Spec validation error: ${err.message}`;
  }
}

async function loadSpecPresets() {
  try {
    const data = await apiJson("/api/specs/presets");
    state.specPresets = data.presets || {};
    if (state.specPresets.luxury_fragrance_dark) {
      applySpecToForm(state.specPresets.luxury_fragrance_dark);
      await refreshCompiledPreview();
    }
  } catch (err) {
    console.error("Failed loading spec presets:", err);
  }
}

function updateLaunchGateState() {
  const checked = document.getElementById("confirm-spec-ok").checked;
  const btn = document.getElementById("btn-launch-job");
  if (state.creationMode === "smart_parse") {
    btn.disabled = !(checked && state.smartParsedOnce);
  } else {
    btn.disabled = !checked;
  }
}

function setCreationMode(mode) {
  state.creationMode = mode;
  document.querySelectorAll(".mode-card").forEach((c) => {
    c.classList.toggle("active", c.dataset.createMode === mode);
  });
  document.getElementById("smart-parse-panel").classList.toggle("hidden", mode !== "smart_parse");
  document.getElementById("manual-presets-bar").classList.toggle("hidden", mode !== "manual_form");
  document.getElementById("create-prompt-label").textContent =
    mode === "smart_parse"
      ? "Parsed Scene Description (auto-filled after Step 1 Smart Parse; editable)"
      : "Simple Scene Description (describe your product & scene briefly, then configure parameters below)";
  document.getElementById("confirm-spec-label").textContent =
    mode === "smart_parse"
      ? "✓ 我已核对并确认小模型拆解的意图与下方映射参数无误，可以开始生成任务"
      : "✓ 我已确认场景描述与下方表单参数/Gate配置 OK，开始生成任务";
  updateLaunchGateState();
}

function setupCreateJobForm() {
  const fileInput = document.getElementById("create-files");
  const listEl = document.getElementById("selected-files-list");

  document.querySelectorAll(".mode-card").forEach((card) => {
    card.addEventListener("click", () => setCreationMode(card.dataset.createMode));
  });
  document.getElementById("confirm-spec-ok").addEventListener("change", updateLaunchGateState);

  document.getElementById("btn-load-sample-brief").addEventListener("click", () => {
    document.getElementById("smart-brief-input").value =
      "为品牌 Atelier Amber 制作一条 10秒、1920x1080、24fps 的暗黑奢华香水瓶商业广告。主体为高0.16m的镜面抛光厚壁琥珀水晶玻璃瓶（主色 #E08E26，拉丝香槟金磁吸瓶盖 #E2C058，深炭黑背景 #14171D）。先 3/4 低机位环绕，随后平滑推近并垂直提盖露出雾化喷头。必须包含黑底金框前铭牌与厚玻璃底座，禁止地面过曝发灰或非自发光液体冲白，Vision Critic 评分不低于 4.2。";
  });

  document.getElementById("btn-extract-spec").addEventListener("click", async () => {
    const rawPrompt = document.getElementById("smart-brief-input").value.trim();
    const statusEl = document.getElementById("extract-status");
    if (!rawPrompt) {
      statusEl.textContent = "请先输入一段广告视频生成提示词。";
      return;
    }
    statusEl.textContent = "正在调用决策小模型拆解意图与参数…";
    document.getElementById("confirm-spec-ok").checked = false;
    state.smartParsedOnce = false;
    updateLaunchGateState();

    try {
      const res = await apiJson("/api/specs/extract", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: rawPrompt }),
      });
      const ext = res.extraction;
      applySpecToForm(ext.spec);
      document.getElementById("create-prompt").value = ext.normalized_scene_prompt || rawPrompt;
      document.getElementById("compiled-prompt-preview").textContent = res.compiled_prompt;

      document.getElementById("extracted-by-badge").textContent = `Parsed by ${res.extractor_used}`;
      document.getElementById("intent-scene-summary").textContent = ext.scene_summary;
      document.getElementById("intent-video-goal").textContent = ext.video_goal;
      document.getElementById("intent-extracted-fields").innerHTML = (ext.extracted_fields || [])
        .map((f) => `<span class="badge gold">${esc(f)}</span>`)
        .join("");

      const assumpWrap = document.getElementById("intent-assumptions-wrap");
      const assumpList = document.getElementById("intent-assumptions-list");
      if (ext.assumptions && ext.assumptions.length) {
        assumpWrap.classList.remove("hidden");
        assumpList.innerHTML = ext.assumptions.map((a) => `<li>${esc(a)}</li>`).join("");
      } else {
        assumpWrap.classList.add("hidden");
      }

      document.getElementById("intent-confirm-card").classList.remove("hidden");
      state.smartParsedOnce = true;
      statusEl.textContent = "拆解完成！请核对上方理解结果及下方映射参数，确认无误后勾选确认框启动生成。";
      updateLaunchGateState();
    } catch (err) {
      statusEl.textContent = `解析失败：${err.message}`;
    }
  });

  // Sync color pickers <-> hex inputs
  [
    ["spec-color-primary", "spec-hex-primary"],
    ["spec-color-accent", "spec-hex-accent"],
    ["spec-color-backdrop", "spec-hex-backdrop"],
  ].forEach(([cId, hId]) => {
    const cEl = document.getElementById(cId);
    const hEl = document.getElementById(hId);
    cEl.addEventListener("input", () => {
      hEl.value = cEl.value.toUpperCase();
      refreshCompiledPreview();
    });
    hEl.addEventListener("change", () => {
      if (/^#[0-9A-Fa-f]{6}$/.test(hEl.value.trim())) {
        cEl.value = hEl.value.trim();
        refreshCompiledPreview();
      }
    });
  });

  // Sync smoothness preset <-> roughness slider
  const smoothMap = { mirror_gloss: 0.04, satin_brushed: 0.22, velvet_matte: 0.48, architectural_rough: 0.72 };
  document.getElementById("spec-smoothness").addEventListener("change", (e) => {
    if (smoothMap[e.target.value] !== undefined) {
      document.getElementById("spec-roughness").value = String(smoothMap[e.target.value]);
    }
    syncSpecLabels();
    refreshCompiledPreview();
  });
  document.getElementById("spec-roughness").addEventListener("input", () => {
    document.getElementById("spec-smoothness").value = "custom";
    syncSpecLabels();
  });

  ["spec-duration", "spec-fps", "spec-margin"].forEach((id) => {
    document.getElementById(id).addEventListener("input", syncSpecLabels);
  });

  document.querySelectorAll(".btn-preset").forEach((btn) => {
    btn.addEventListener("click", () => {
      const p = state.specPresets[btn.dataset.preset];
      if (p) {
        applySpecToForm(p);
        document.getElementById("spec-import-feedback").textContent = `Loaded preset: ${p.brand_name}`;
        refreshCompiledPreview();
      }
    });
  });

  document.getElementById("import-spec-file").addEventListener("change", async (e) => {
    const f = e.target.files && e.target.files[0];
    if (!f) return;
    const fb = document.getElementById("spec-import-feedback");
    fb.textContent = `Importing ${f.name}…`;
    const fd = new FormData();
    fd.append("file", f);
    fd.append("prompt", document.getElementById("create-prompt").value);
    try {
      const res = await apiJson("/api/specs/import", { method: "POST", body: fd });
      applySpecToForm(res.spec);
      document.getElementById("compiled-prompt-preview").textContent = res.compiled_preview;
      fb.textContent = `Imported ${f.name} (${res.spec.brand_name})${res.warnings && res.warnings.length ? ` · ${res.warnings[0]}` : ""}`;
    } catch (err) {
      fb.textContent = `Import failed: ${err.message}`;
    }
  });

  document.getElementById("btn-export-spec").addEventListener("click", () => {
    const spec = readSpecFromForm();
    const blob = new Blob([JSON.stringify(spec, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `${(spec.brand_name || "brand").toLowerCase().replace(/[^a-z0-9]+/g, "_")}_commercial_spec.json`;
    a.click();
  });

  document.getElementById("btn-compile-preview").addEventListener("click", refreshCompiledPreview);

  fileInput.addEventListener("change", () => {
    const files = Array.from(fileInput.files || []);
    listEl.innerHTML = files
      .map(
        (f, idx) => `
        <div class="file-row">
          <span class="mono" style="font-size:12px">${esc(f.name)} (${fmtBytes(f.size)})</span>
          <select class="ref-role" data-idx="${idx}">
            <option value="product_hero">product_hero</option>
            <option value="orthographic_sheet">orthographic_sheet</option>
            <option value="material_finish">material_finish</option>
            <option value="lighting_mood">lighting_mood</option>
            <option value="composition">composition</option>
            <option value="other">other</option>
          </select>
          <input class="ref-note" data-idx="${idx}" type="text" placeholder="Optional visual notes…" />
        </div>
      `
      )
      .join("");
  });

  const providerPresets = {
    gemini: { model: "gemini-4-hydrogen", base: "" },
    unsloth: { model: "default", base: "http://127.0.0.1:8888/v1" },
    openai: { model: "gpt-4o", base: "https://api.openai.com/v1" },
    qwen_local: { model: "default", base: "http://127.0.0.1:8888/v1" },
    deepseek: { model: "deepseek-vl2", base: "http://127.0.0.1:8888/v1" },
    openai_compatible: { model: "default", base: "http://127.0.0.1:8888/v1" },
  };
  const providerSel = document.getElementById("create-critic-provider");
  providerSel.addEventListener("change", () => {
    const p = providerPresets[providerSel.value];
    if (p) {
      document.getElementById("create-critic-model").placeholder = p.model;
      document.getElementById("create-critic-base-url").placeholder = p.base || "(Gemini native API)";
    }
  });

  document.getElementById("btn-test-critic").addEventListener("click", async () => {
    const out = document.getElementById("critic-probe-result");
    out.textContent = "Probing Critic endpoint…";
    try {
      const res = await apiJson("/api/critic/test-connection", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: document.getElementById("create-critic-provider").value || null,
          model: document.getElementById("create-critic-model").value || null,
          base_url: document.getElementById("create-critic-base-url").value || null,
          api_mode: document.getElementById("create-critic-api-mode").value || null,
        }),
      });
      const modelsStr = (res.available_models || []).slice(0, 6).join(", ");
      out.textContent = `${res.ok ? "✓" : "✕"} [${res.provider}] ${res.message}${modelsStr ? ` · Models: ${modelsStr}` : ""}`;
    } catch (err) {
      out.textContent = `✕ Probe error: ${err.message}`;
    }
  });

  document.getElementById("create-job-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fb = document.getElementById("create-job-feedback");
    fb.textContent = "Launching job…";
    const fd = new FormData();
    fd.append("prompt", document.getElementById("create-prompt").value);
    fd.append("mode", document.getElementById("create-mode").value);
    fd.append("generator_model", document.getElementById("create-gen-model").value);
    fd.append("critic_provider", document.getElementById("create-critic-provider").value);
    fd.append("critic_model", document.getElementById("create-critic-model").value);
    fd.append("critic_base_url", document.getElementById("create-critic-base-url").value);
    fd.append("critic_api_mode", document.getElementById("create-critic-api-mode").value);
    fd.append("commercial_spec_json", JSON.stringify(readSpecFromForm()));
    fd.append("creation_mode", state.creationMode);
    fd.append("intent_confirmed", document.getElementById("confirm-spec-ok").checked ? "true" : "false");

    const files = Array.from(fileInput.files || []);
    files.forEach((f, idx) => {
      fd.append("files", f);
      const roleEl = listEl.querySelector(`.ref-role[data-idx="${idx}"]`);
      const noteEl = listEl.querySelector(`.ref-note[data-idx="${idx}"]`);
      fd.append("roles", roleEl ? roleEl.value : "product_hero");
      fd.append("notes", noteEl ? noteEl.value : "");
    });

    try {
      const res = await apiJson("/api/jobs/create", { method: "POST", body: fd });
      fb.textContent = `Launched job ${res.job_id} (task ${res.task_id})`;
      openTasksDrawer();
      await loadTasks();
      await loadJobs(false);
    } catch (err) {
      fb.textContent = `Error: ${err.message}`;
    }
  });
}

/* ---------- Benchmark Suite ---------- */

async function loadBenchmarkCases() {
  try {
    const data = await apiJson("/api/benchmarks/cases");
    state.benchmarkCases = data.cases || [];
    renderBenchmarkGrid();
  } catch (err) {
    document.getElementById("benchmark-grid").innerHTML = `<div class="empty-state">Error: ${esc(err.message)}</div>`;
  }
}

function renderBenchmarkGrid() {
  const grid = document.getElementById("benchmark-grid");
  const filtered = state.benchmarkCases.filter(
    (c) => !state.benchmarkTrackFilter || c.track === state.benchmarkTrackFilter
  );
  if (!filtered.length) {
    grid.innerHTML = `<div class="empty-state">No benchmark cases match this track.</div>`;
    return;
  }

  grid.innerHTML = filtered
    .map((c) => {
      const thumbs = (c.reference_images || [])
        .map(
          (r) =>
            `<img src="${esc(r.url)}" alt="${esc(c.case_id)}" data-lightbox-src="${esc(r.url)}" data-lightbox-cap="${esc(c.case_id)} · ${esc(r.role)}" />`
        )
        .join("");
      const trackBadge =
        c.track === "procedural_from_ref"
          ? "gold"
          : c.track === "asset_conditioned"
          ? "cycles"
          : "pass";
      return `
        <div class="bench-card">
          <div class="bench-thumbs">${thumbs}</div>
          <div class="bench-body">
            <div class="job-item-top">
              <span class="badge ${trackBadge}">${esc(c.track)}</span>
              <span class="badge">${esc(c.product_category)}</span>
            </div>
            <div class="bench-title">${esc(c.title)}</div>
            <div class="mono muted">${esc(c.case_id)}</div>
            <div class="bench-prompt">${esc(c.prompt.slice(0, 175))}${c.prompt.length > 175 ? "…" : ""}</div>
            <div class="job-meta-row">
              <span class="badge">${(c.reference_images || []).length} ref(s)</span>
              ${c.asset_source ? `<span class="badge cycles">3D Asset: ${esc(c.asset_source.split("/").pop())}</span>` : ""}
              ${c.edit_prompt ? `<span class="badge major">2-Turn Edit</span>` : ""}
            </div>
          </div>
          <div class="bench-footer">
            <span class="muted">${esc(c.product_name)}</span>
            <button class="btn btn-primary btn-run-case" data-case-id="${esc(c.case_id)}">Run Case</button>
          </div>
        </div>
      `;
    })
    .join("");

  grid.querySelectorAll("[data-lightbox-src]").forEach((img) => {
    img.addEventListener("click", () => openLightbox(img.dataset.lightboxSrc, img.dataset.lightboxCap));
  });
  grid.querySelectorAll(".btn-run-case").forEach((btn) => {
    btn.addEventListener("click", () => triggerBenchmarkRun(btn.dataset.caseId));
  });
}

async function triggerBenchmarkRun(caseId = null) {
  const mode = document.getElementById("bench-run-mode").value;
  try {
    await apiJson("/api/benchmarks/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ case_id: caseId, mode }),
    });
    openTasksDrawer();
    await loadTasks();
  } catch (err) {
    alert(`Failed to start benchmark run: ${err.message}`);
  }
}

/* ---------- Leaderboard ---------- */

async function loadRuns() {
  const sel = document.getElementById("run-selector");
  try {
    const data = await apiJson("/api/benchmarks/runs");
    state.runs = data.runs || [];
    sel.innerHTML = "";
    if (!state.runs.length) {
      document.getElementById("leaderboard-content").innerHTML = `<div class="empty-state">No benchmark runs recorded yet.</div>`;
      return;
    }
    state.runs.forEach((r) => {
      sel.add(new Option(`${r.run_id} (${r.mode} · ${r.total_cases} case${r.total_cases === 1 ? "" : "s"})`, r.run_id));
    });
    renderSelectedRun(state.runs[0]);
  } catch (err) {
    document.getElementById("leaderboard-content").innerHTML = `<div class="empty-state">Error: ${esc(err.message)}</div>`;
  }
}

function renderSelectedRun(run) {
  const el = document.getElementById("leaderboard-content");
  if (!run) return;
  const rows = (run.results || [])
    .map((r) => {
      const cls = r.status === "passed" ? "pass" : r.status === "completed_below_gate" ? "major" : "fail";
      const jobBtn = r.job_id
        ? `<button class="btn btn-jump-job" data-job-id="${esc(r.job_id)}">Inspect ${esc(r.job_id)}</button>`
        : "—";
      return `
        <tr>
          <td class="mono">${esc(r.case_id)}</td>
          <td><span class="badge">${esc(r.track)}</span></td>
          <td><span class="badge ${cls}">${esc(r.status)}</span></td>
          <td>${r.exec_success ? "OK" : "FAIL"}</td>
          <td>${Number(r.readiness_score || 0).toFixed(2)}</td>
          <td>${r.critic_overall_score !== null && r.critic_overall_score !== undefined ? Number(r.critic_overall_score).toFixed(2) : "—"}</td>
          <td>${r.critic_rounds}</td>
          <td>${r.score_delta !== null && r.score_delta !== undefined ? (r.score_delta >= 0 ? "+" : "") + Number(r.score_delta).toFixed(2) : "—"}</td>
          <td>${Number(r.elapsed_seconds || 0).toFixed(1)}s</td>
          <td>${jobBtn}</td>
        </tr>
      `;
    })
    .join("");

  el.innerHTML = `
    <div class="four-col">
      <div class="kpi-card">
        <div class="kpi-label">L1 Exec Pass Rate</div>
        <div class="kpi-val">${(Number(run.exec_pass_rate || 0) * 100).toFixed(1)}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">L2 Readiness Pass</div>
        <div class="kpi-val" style="color:var(--green)">${(Number(run.readiness_pass_rate || 0) * 100).toFixed(1)}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">L3 Critic Pass</div>
        <div class="kpi-val" style="color:var(--accent)">${(Number(run.critic_pass_rate || 0) * 100).toFixed(1)}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Avg Critic Score</div>
        <div class="kpi-val">${run.avg_overall_score !== null && run.avg_overall_score !== undefined ? `${Number(run.avg_overall_score).toFixed(2)} / 5` : "N/A"}</div>
      </div>
    </div>

    <div class="card">
      <div class="card-header">
        <h3>Run ${esc(run.run_id)} · ${esc(run.generator_model)} / Critic ${esc(run.critic_model)}</h3>
        <span class="muted">Mode: ${esc(run.mode)} · ${esc(run.timestamp)}</span>
      </div>
      <div style="overflow-x:auto">
        <table class="data-table">
          <thead>
            <tr>
              <th>Case ID</th><th>Track</th><th>Status</th><th>Exec</th><th>Readiness</th><th>Critic</th><th>Rounds</th><th>Delta</th><th>Elapsed</th><th>Action</th>
            </tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
      </div>
    </div>
  `;

  el.querySelectorAll(".btn-jump-job").forEach((b) => {
    b.addEventListener("click", async () => {
      switchTab("jobs");
      await selectJob(b.dataset.jobId);
    });
  });
}

/* ---------- Tasks Drawer & Lightbox ---------- */

function openTasksDrawer() {
  document.getElementById("tasks-drawer").classList.remove("hidden");
}

async function loadTasks() {
  try {
    const data = await apiJson("/api/tasks");
    state.tasks = data.tasks || [];
    const activeCount = state.tasks.filter((t) => t.status === "running").length;
    document.getElementById("active-task-count").textContent = activeCount;
    const list = document.getElementById("tasks-list");
    if (!state.tasks.length) {
      list.innerHTML = `<div class="empty-state">No tasks launched in this session.</div>`;
      return;
    }
    list.innerHTML = state.tasks
      .map((t) => {
        const cls = t.status === "completed" ? "pass" : t.status === "failed" ? "fail" : "cycles";
        const lastEv = (t.events || []).slice(-3).map((e) => `<div>• ${esc(e)}</div>`).join("");
        return `
          <div class="task-item">
            <div class="job-item-top">
              <strong class="mono">${esc(t.task_id)}</strong>
              <span class="badge ${cls}">${esc(t.status)}</span>
            </div>
            <div class="muted">${esc(t.kind)} · ${esc(t.job_id || t.run_id || "")}</div>
            <div style="margin-top:6px;font-size:11.5px">${lastEv}</div>
            ${t.error ? `<div style="color:var(--red);margin-top:4px">${esc(t.error)}</div>` : ""}
          </div>
        `;
      })
      .join("");
  } catch (_) {}
}

function openLightbox(src, caption) {
  document.getElementById("lightbox-img").src = src;
  document.getElementById("lightbox-caption").textContent = caption || "";
  document.getElementById("lightbox").classList.remove("hidden");
}

let _activeColabCtx = null;
let _activeColabAuthSessionId = null;

function _updateColabDownloadLink() {
  if (!_activeColabCtx) return;
  const { jobId, rev, fps } = _activeColabCtx;
  const resVal = document.getElementById("colab-res").value;
  const samples = document.getElementById("colab-samples").value;
  const upgradeGlass = document.getElementById("colab-upgrade-glass").checked;
  const saveDrive = document.getElementById("colab-save-drive").checked;
  const params = new URLSearchParams();
  if (resVal && resVal.includes("x")) {
    const [w, h] = resVal.split("x");
    params.set("width", w);
    params.set("height", h);
  }
  if (fps) params.set("fps", String(fps));
  params.set("samples", samples);
  params.set("upgrade_glass", String(upgradeGlass));
  params.set("save_to_drive", String(saveDrive));
  const url = `/api/jobs/${encodeURIComponent(jobId)}/revisions/${encodeURIComponent(rev)}/colab-notebook?${params.toString()}`;
  const link = document.getElementById("btn-colab-download-nb");
  link.href = url;
  link.download = `colab_cycles_${jobId}_${rev}.ipynb`;
}

async function refreshColabCliStatus() {
  const badge = document.getElementById("colab-cli-status-badge");
  const msg = document.getElementById("colab-cli-status-msg");
  const runBtn = document.getElementById("btn-colab-cli-run");
  const signInBtn = document.getElementById("btn-colab-auth-start");
  const logoutBtn = document.getElementById("btn-colab-auth-logout");
  const authBox = document.getElementById("colab-auth-box");
  badge.className = "badge";
  badge.textContent = "Checking…";
  try {
    const st = await apiJson("/api/colab/status");
    if (st.installed && st.authenticated) {
      badge.className = "badge pass";
      badge.textContent = `Colab CLI ${st.version || ""} · Ready`;
      msg.textContent = st.message || "Authenticated and ready for 1-click Free Tier T4 GPU rendering.";
      runBtn.disabled = false;
      signInBtn.classList.add("hidden");
      logoutBtn.classList.remove("hidden");
      authBox.classList.add("hidden");
      _activeColabAuthSessionId = null;
    } else if (st.installed) {
      badge.className = "badge major";
      badge.textContent = `Colab CLI ${st.version || ""} · Sign-In Needed`;
      msg.textContent = "Click 'Sign In to Google Colab' below to authorize once (token is stored securely in macOS Keychain).";
      runBtn.disabled = true;
      signInBtn.classList.remove("hidden");
      logoutBtn.classList.add("hidden");
    } else {
      badge.className = "badge fail";
      badge.textContent = "Not Installed";
      msg.textContent = st.message || "Install via: uv tool install google-colab-cli";
      runBtn.disabled = true;
      signInBtn.classList.add("hidden");
      logoutBtn.classList.add("hidden");
      authBox.classList.add("hidden");
    }
  } catch (err) {
    badge.className = "badge fail";
    badge.textContent = "Error";
    msg.textContent = err.message;
    runBtn.disabled = true;
  }
}

function openColabModal(jobId, revObj, telemetry) {
  const fr = (telemetry && telemetry.frame_range) || [1, 240];
  const fps = (telemetry && telemetry.fps) || 24;
  _activeColabCtx = { jobId, rev: revObj.revision, fps };
  document.getElementById("colab-modal-subtitle").textContent =
    `Job ${jobId} / ${revObj.revision} · Frames ${fr[0]}–${fr[1]} @ ${fps} fps · Free Tier Tesla T4 GPU`;
  document.getElementById("colab-upload-feedback").textContent = "";
  document.getElementById("colab-cli-feedback").textContent = "";
  document.getElementById("colab-upload-mp4-input").value = "";
  _updateColabDownloadLink();
  document.getElementById("colab-modal").classList.remove("hidden");
  refreshColabCliStatus();
}

/* ---------- Bootstrap ---------- */

function init() {
  document.querySelectorAll(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  document.getElementById("job-search").addEventListener("input", renderJobList);
  document.getElementById("btn-refresh-jobs").addEventListener("click", () => loadJobs(false));
  document.getElementById("btn-refresh-runs").addEventListener("click", loadRuns);
  document.getElementById("btn-run-all-bench").addEventListener("click", () => triggerBenchmarkRun(null));

  document.getElementById("track-filters").querySelectorAll(".pill").forEach((p) => {
    p.addEventListener("click", () => {
      state.benchmarkTrackFilter = p.dataset.track;
      document.getElementById("track-filters").querySelectorAll(".pill").forEach((x) => x.classList.toggle("active", x === p));
      renderBenchmarkGrid();
    });
  });

  document.getElementById("run-selector").addEventListener("change", (e) => {
    const found = state.runs.find((r) => r.run_id === e.target.value);
    if (found) renderSelectedRun(found);
  });

  document.getElementById("btn-tasks-drawer").addEventListener("click", () => {
    document.getElementById("tasks-drawer").classList.toggle("hidden");
    loadTasks();
  });
  document.getElementById("btn-close-tasks").addEventListener("click", () => {
    document.getElementById("tasks-drawer").classList.add("hidden");
  });
  document.getElementById("btn-close-lightbox").addEventListener("click", () => {
    document.getElementById("lightbox").classList.add("hidden");
  });
  document.getElementById("lightbox").addEventListener("click", (e) => {
    if (e.target.id === "lightbox") document.getElementById("lightbox").classList.add("hidden");
  });

  // Colab Free Tier Modal listeners
  const closeColab = () => document.getElementById("colab-modal").classList.add("hidden");
  document.getElementById("btn-close-colab-modal").addEventListener("click", closeColab);
  document.getElementById("colab-modal").addEventListener("click", (e) => {
    if (e.target.id === "colab-modal") closeColab();
  });
  ["colab-res", "colab-samples", "colab-upgrade-glass", "colab-save-drive"].forEach((id) => {
    document.getElementById(id).addEventListener("change", _updateColabDownloadLink);
  });
  document.getElementById("btn-colab-cli-refresh").addEventListener("click", refreshColabCliStatus);

  document.getElementById("btn-colab-auth-start").addEventListener("click", async () => {
    const btn = document.getElementById("btn-colab-auth-start");
    const fb = document.getElementById("colab-cli-feedback");
    const authBox = document.getElementById("colab-auth-box");
    const linkEl = document.getElementById("link-colab-auth-url");
    const codeInput = document.getElementById("colab-auth-code-input");
    btn.disabled = true;
    fb.style.color = "";
    fb.textContent = "Generating Google OAuth2 authorization URL…";

    // Open popup synchronously inside the click gesture so Chrome/Safari does not block it
    let authPopup = null;
    try {
      authPopup = window.open("", "_blank");
      if (authPopup && authPopup.document) {
        authPopup.document.title = "Connecting to Google Colab Sign-In…";
        authPopup.document.body.innerHTML =
          '<div style="font-family:system-ui,sans-serif;padding:40px;color:#e2e8f0;background:#0f172a;min-height:100vh"><h2>Connecting to Google Sign-In…</h2><p>Please wait 1–2 seconds while Studio obtains your Google Colab authorization URL.</p></div>';
      }
    } catch (_) {
      authPopup = null;
    }

    try {
      const res = await apiJson("/api/colab/auth/start", { method: "POST" });
      if (res.already_authenticated) {
        if (authPopup && !authPopup.closed) authPopup.close();
        fb.textContent = res.message || "Already signed in!";
        await refreshColabCliStatus();
        return;
      }
      _activeColabAuthSessionId = res.auth_session_id;
      linkEl.href = res.auth_url;
      codeInput.value = "";
      authBox.classList.remove("hidden");
      fb.textContent = res.message || "Approve access in the Google tab, then paste the authorization code above.";
      if (authPopup && !authPopup.closed) {
        authPopup.location.href = res.auth_url;
      } else {
        window.open(res.auth_url, "_blank", "noopener");
      }
      codeInput.focus();
    } catch (err) {
      if (authPopup && !authPopup.closed) authPopup.close();
      fb.style.color = "var(--red)";
      fb.textContent = `Could not start Google sign-in: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("colab-auth-code-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      document.getElementById("btn-colab-auth-submit").click();
    }
  });

  document.getElementById("btn-colab-auth-submit").addEventListener("click", async () => {
    const btn = document.getElementById("btn-colab-auth-submit");
    const fb = document.getElementById("colab-cli-feedback");
    const code = (document.getElementById("colab-auth-code-input").value || "").trim();
    if (!_activeColabAuthSessionId) {
      fb.textContent = "Click 'Sign In to Google Colab' first to start a login session.";
      return;
    }
    if (!code) {
      fb.textContent = "Please paste the authorization code from Google first.";
      return;
    }
    btn.disabled = true;
    fb.textContent = "Exchanging authorization code with Google…";
    try {
      const res = await apiJson("/api/colab/auth/submit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auth_session_id: _activeColabAuthSessionId, code }),
      });
      _activeColabAuthSessionId = null;
      fb.textContent = res.message || "Signed in! Ready to render on Colab T4 GPU.";
      await refreshColabCliStatus();
    } catch (err) {
      fb.textContent = `Sign-in failed: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById("btn-colab-auth-logout").addEventListener("click", async () => {
    const fb = document.getElementById("colab-cli-feedback");
    fb.textContent = "Signing out of Google Colab CLI…";
    try {
      const res = await apiJson("/api/colab/auth/logout", { method: "POST" });
      fb.textContent = res.message || "Signed out.";
      await refreshColabCliStatus();
    } catch (err) {
      fb.textContent = `Sign-out failed: ${err.message}`;
    }
  });
  document.getElementById("btn-colab-cli-run").addEventListener("click", async () => {
    if (!_activeColabCtx) return;
    const { jobId, rev, fps } = _activeColabCtx;
    const fb = document.getElementById("colab-cli-feedback");
    const runBtn = document.getElementById("btn-colab-cli-run");
    const resVal = document.getElementById("colab-res").value;
    const payload = {
      fps: fps || 24,
      samples: document.getElementById("colab-samples").value,
      upgrade_glass: document.getElementById("colab-upgrade-glass").checked,
      gpu: "T4",
    };
    if (resVal && resVal.includes("x")) {
      const [w, h] = resVal.split("x");
      payload.width = parseInt(w, 10);
      payload.height = parseInt(h, 10);
    }
    runBtn.disabled = true;
    fb.textContent = "Launching Colab CLI T4 GPU render task…";
    try {
      const res = await apiJson(
        `/api/jobs/${encodeURIComponent(jobId)}/revisions/${encodeURIComponent(rev)}/render-colab-cli`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        }
      );
      fb.textContent = `Task ${res.task_id} started on Colab Free Tier T4 GPU. Tracking live progress in Background Tasks…`;
      document.getElementById("tasks-drawer").classList.remove("hidden");
      loadTasks();
      const poll = setInterval(async () => {
        try {
          const t = await apiJson(`/api/tasks/${encodeURIComponent(res.task_id)}`);
          loadTasks();
          if (t.status === "completed" || t.status === "failed") {
            clearInterval(poll);
            runBtn.disabled = false;
            if (t.status === "completed") {
              fb.textContent = "Colab Cycles MP4 downloaded! Refreshing Studio player…";
              await loadJobs(false);
              await selectJob(jobId, rev);
              setTimeout(closeColab, 800);
            } else {
              fb.textContent = `Colab CLI render failed: ${t.error || "Unknown error"}`;
            }
          }
        } catch (_) {
          clearInterval(poll);
          runBtn.disabled = false;
        }
      }, 4000);
    } catch (err) {
      runBtn.disabled = false;
      fb.textContent = `Failed: ${err.message}`;
    }
  });
  document.getElementById("btn-colab-upload-mp4").addEventListener("click", async () => {
    if (!_activeColabCtx) return;
    const input = document.getElementById("colab-upload-mp4-input");
    const fb = document.getElementById("colab-upload-feedback");
    if (!input.files || !input.files.length) {
      fb.textContent = "Please choose the rendered .mp4 file downloaded from Colab first.";
      return;
    }
    const fd = new FormData();
    fd.append("file", input.files[0]);
    fb.textContent = "Uploading Cycles MP4…";
    try {
      const { jobId, rev } = _activeColabCtx;
      const res = await apiJson(
        `/api/jobs/${encodeURIComponent(jobId)}/revisions/${encodeURIComponent(rev)}/upload-cycles-video`,
        { method: "POST", body: fd }
      );
      fb.textContent = `Uploaded ${res.filename} (${fmtBytes(res.size_bytes)}). Refreshing player…`;
      await loadJobs(false);
      await selectJob(jobId, rev);
      setTimeout(closeColab, 800);
    } catch (err) {
      fb.textContent = `Upload failed: ${err.message}`;
    }
  });

  document.getElementById("btn-refresh-traces").addEventListener("click", () => loadOtelTraces());
  document.getElementById("trace-job-filter").addEventListener("input", () => loadOtelTraces());

  setupCreateJobForm();
  loadSpecPresets();
  loadVbenchStatus();
  loadHealth();
  loadJobs(true);
  loadBenchmarkCases();
  loadRuns();
  loadTasks();
  setInterval(() => {
    if (state.tasks.some((t) => t.status === "running")) {
      loadTasks();
      loadHealth();
    }
  }, 5000);
}

/* ---------- OpenTelemetry Traces & Waterfall Inspector ---------- */

function _classifySpanKind(name, status) {
  if (status === "ERROR") return "wf-err";
  const low = String(name || "").toLowerCase();
  if (low.includes("critic")) return "wf-critic";
  if (low.includes("blender") || low.includes("render")) return "wf-blender";
  if (low.includes("colab")) return "wf-colab";
  if (low.includes("llm") || low.includes("gen_ai") || low.includes("agent") || low.includes("spec.extract")) return "wf-llm";
  return "wf-http";
}

function _fmtMs(ms) {
  if (ms === null || ms === undefined) return "—";
  const v = Number(ms);
  if (v < 1000) return `${v.toFixed(1)} ms`;
  return `${(v / 1000).toFixed(2)} s`;
}

async function loadOtelTraces() {
  const listEl = document.getElementById("trace-list");
  const filterEl = document.getElementById("trace-job-filter");
  const jobFilter = filterEl ? filterEl.value.trim() : "";

  try {
    const [statusData, tracesData] = await Promise.all([
      apiJson("/api/otel/status"),
      apiJson(`/api/otel/traces?limit=60${jobFilter ? `&job_id=${encodeURIComponent(jobFilter)}` : ""}`),
    ]);

    const badge = document.getElementById("otel-status-badge");
    const meta = document.getElementById("otel-service-meta");
    if (badge) {
      badge.textContent = statusData.enabled ? "OTel Active" : "OTel Disabled";
      badge.className = `badge ${statusData.enabled ? "pass" : "fail"}`;
    }
    if (meta) {
      const otlpTxt = statusData.otlp_configured
        ? `OTLP → ${statusData.otlp_endpoint}`
        : "Local JSONL + In-Memory (set OTEL_EXPORTER_OTLP_ENDPOINT for Jaeger/Phoenix/Tempo)";
      meta.textContent = `Service: ${statusData.service_name} · ${otlpTxt}`;
    }

    const strip = document.getElementById("otel-metrics-strip");
    if (strip) {
      const mList = (statusData.metrics_snapshot && statusData.metrics_snapshot.metrics) || [];
      const cards = [
        `<div class="kpi-card"><div class="kpi-label">Total Traces</div><div class="kpi-val">${esc(statusData.trace_count)}</div></div>`,
        `<div class="kpi-card"><div class="kpi-label">Buffered Spans</div><div class="kpi-val">${esc(statusData.buffered_span_count)}</div></div>`,
      ];
      mList.forEach((m) => {
        const pts = m.data_points || [];
        if (!pts.length) return;
        const first = pts[0];
        let valTxt = "—";
        if (first.type === "histogram") {
          const totalCount = pts.reduce((a, p) => a + (p.count || 0), 0);
          const totalSum = pts.reduce((a, p) => a + (p.sum || 0), 0);
          const avg = totalCount ? totalSum / totalCount : 0;
          valTxt = m.unit === "ms" ? `${_fmtMs(avg)} (${totalCount})` : `${avg.toFixed(2)} (${totalCount})`;
        } else {
          const sumVal = pts.reduce((a, p) => a + Number(p.value || 0), 0);
          valTxt = String(sumVal);
        }
        cards.push(
          `<div class="kpi-card"><div class="kpi-label">${esc(m.name.replace("code2video.", ""))}</div><div class="kpi-val" style="font-size:15px">${esc(valTxt)}</div></div>`
        );
      });
      strip.innerHTML = cards.join("");
    }

    const traces = tracesData.traces || [];
    const badgeCount = document.getElementById("badge-trace-count");
    if (badgeCount && !jobFilter) badgeCount.textContent = traces.length;

    if (!traces.length) {
      listEl.innerHTML = `<div class="empty-state">No OTel traces recorded yet${jobFilter ? ` for job ${esc(jobFilter)}` : ""}. Run a Spec Extraction, Vision Critic, or Agent Job to see live traces.</div>`;
      return;
    }

    listEl.innerHTML = traces
      .map(
        (t) => `
      <div class="job-item ${state.selectedTraceId === t.trace_id ? "active" : ""}" data-trace-id="${esc(t.trace_id)}">
        <div class="job-item-top">
          <strong class="mono" style="font-size:12px">${esc(t.root_name)}</strong>
          <span class="badge ${t.status === "ERROR" ? "fail" : "pass"}">${esc(t.status)}</span>
        </div>
        <div class="muted" style="font-size:11.5px;margin-top:4px">
          ${_fmtMs(t.duration_ms)} · ${t.span_count} spans${t.job_id ? ` · ${esc(t.job_id)}` : ""}
        </div>
        <div class="mono muted" style="font-size:10.5px;margin-top:2px">${esc(t.trace_id.slice(0, 16))}… · ${esc(t.start_time)}</div>
      </div>`
      )
      .join("");

    listEl.querySelectorAll("[data-trace-id]").forEach((el) => {
      el.addEventListener("click", () => selectTrace(el.dataset.traceId));
    });

    if (!state.selectedTraceId && traces.length) {
      selectTrace(traces[0].trace_id);
    }
  } catch (err) {
    if (listEl) listEl.innerHTML = `<div class="empty-state">Failed loading traces: ${esc(err.message)}</div>`;
  }
}

async function selectTrace(traceId) {
  state.selectedTraceId = traceId;
  document.querySelectorAll("#trace-list [data-trace-id]").forEach((el) => {
    el.classList.toggle("active", el.dataset.traceId === traceId);
  });
  const detailEl = document.getElementById("trace-detail");
  if (!detailEl) return;
  detailEl.innerHTML = `<div class="empty-state">Loading trace ${esc(traceId)}…</div>`;

  try {
    const tr = await apiJson(`/api/otel/traces/${encodeURIComponent(traceId)}`);
    const totalMs = Math.max(Number(tr.duration_ms) || 1, 0.1);
    const spans = tr.spans || [];

    const rowsHtml = spans
      .map((sp, idx) => {
        const leftPct = Math.min(98, Math.max(0, (Number(sp.offset_ms || 0) / totalMs) * 100));
        const widthPct = Math.min(100 - leftPct, Math.max(1.2, (Number(sp.duration_ms || 0) / totalMs) * 100));
        const cls = _classifySpanKind(sp.name, sp.status_code);
        const indent = Number(sp.depth || 0) * 16;
        return `
          <div class="waterfall-row ${idx === 0 ? "selected" : ""}" data-span-idx="${idx}">
            <div class="waterfall-label" style="padding-left:${indent}px" title="${esc(sp.name)}">
              <span class="mono">${esc(sp.name)}</span>
              <span class="muted" style="font-size:11px;margin-left:6px">${_fmtMs(sp.duration_ms)}</span>
            </div>
            <div class="waterfall-track">
              <div class="waterfall-bar ${cls}" style="left:${leftPct.toFixed(2)}%;width:${widthPct.toFixed(2)}%"></div>
            </div>
          </div>`;
      })
      .join("");

    detailEl.innerHTML = `
      <div class="card">
        <div class="card-header">
          <div>
            <h3 class="mono">${esc(tr.root_name)}</h3>
            <div class="muted mono" style="font-size:12px">
              trace_id: ${esc(tr.trace_id)} · ${_fmtMs(tr.duration_ms)} · ${tr.span_count} spans${tr.job_id ? ` · job: ${esc(tr.job_id)}` : ""}
            </div>
          </div>
          <div class="flex-row">
            <span class="badge ${tr.status === "ERROR" ? "fail" : "pass"}">${esc(tr.status)}</span>
            <a class="btn btn-cyan" href="/api/otel/traces/${encodeURIComponent(tr.trace_id)}?format=otlp" download>↓ Export OTLP JSON</a>
          </div>
        </div>
        <div class="waterfall-container">${rowsHtml}</div>
      </div>
      <div class="card" id="span-inspector-card"></div>
    `;

    const renderInspector = (idx) => {
      const sp = spans[idx];
      const card = document.getElementById("span-inspector-card");
      if (!sp || !card) return;
      const attrs = sp.attributes || {};
      const attrRows = Object.entries(attrs)
        .map(
          ([k, v]) => `<tr><td class="mono">${esc(k)}</td><td class="mono">${esc(typeof v === "object" ? JSON.stringify(v) : v)}</td></tr>`
        )
        .join("");
      const eventsHtml = (sp.events || [])
        .map(
          (ev) => `<div class="muted mono" style="font-size:12px;margin-top:4px">• <strong>${esc(ev.name)}</strong> ${esc(JSON.stringify(ev.attributes || {}))}</div>`
        )
        .join("");
      card.innerHTML = `
        <div class="card-header">
          <div>
            <h3 class="mono">Span Inspector · ${esc(sp.name)}</h3>
            <div class="muted mono" style="font-size:11.5px">span_id: ${esc(sp.span_id)} · parent: ${esc(sp.parent_span_id || "root")} · kind: ${esc(sp.kind)} · duration: ${_fmtMs(sp.duration_ms)}</div>
          </div>
          <span class="badge ${sp.status_code === "ERROR" ? "fail" : "pass"}">${esc(sp.status_code)}</span>
        </div>
        ${sp.status_message ? `<div class="muted" style="color:var(--red);margin-bottom:8px">${esc(sp.status_message)}</div>` : ""}
        <table class="data-table span-attr-table">
          <thead><tr><th>OTel Attribute</th><th>Value</th></tr></thead>
          <tbody>${attrRows || `<tr><td colspan="2" class="muted">No attributes recorded.</td></tr>`}</tbody>
        </table>
        ${eventsHtml ? `<div style="margin-top:10px"><strong style="font-size:12px">Span Events</strong>${eventsHtml}</div>` : ""}
      `;
    };

    detailEl.querySelectorAll(".waterfall-row").forEach((row) => {
      row.addEventListener("click", () => {
        detailEl.querySelectorAll(".waterfall-row").forEach((r) => r.classList.remove("selected"));
        row.classList.add("selected");
        renderInspector(Number(row.dataset.spanIdx));
      });
    });
    if (spans.length) renderInspector(0);
  } catch (err) {
    detailEl.innerHTML = `<div class="empty-state">Failed loading trace detail: ${esc(err.message)}</div>`;
  }
}

window.addEventListener("DOMContentLoaded", init);

/* ---------- Interactive VBench / VBench++ Video Evaluation ---------- */

const _DEFAULT_VBENCH_DIMS = [
  { key: "subject_consistency", label: "Subject Consistency", threshold: 0.75 },
  { key: "background_consistency", label: "Background Consistency", threshold: 0.75 },
  { key: "temporal_flickering", label: "Temporal Flickering", threshold: 0.85 },
  { key: "motion_smoothness", label: "Motion Smoothness", threshold: 0.75 },
  { key: "dynamic_degree", label: "Dynamic Degree", threshold: 0.25 },
  { key: "aesthetic_quality", label: "Aesthetic Quality", threshold: 0.55 },
  { key: "imaging_quality", label: "Imaging Quality", threshold: 0.60 },
  { key: "i2v_subject", label: "Ref Subject (VBench++)", threshold: 0.55 },
];

async function loadVbenchStatus() {
  try {
    state.vbenchStatus = await apiJson("/api/video-benchmark/status");
  } catch (_) {
    state.vbenchStatus = null;
  }
}

function _renderVbenchReportBody(report) {
  if (!report) {
    return `<div class="muted" style="margin-top:10px;font-size:12.5px">No VBench evaluation recorded for this video yet. Select dimensions above and click <strong>Run VBench Evaluation</strong>.</div>`;
  }
  const overallPct = (Number(report.overall_score || 0) * 100).toFixed(1);
  const perDim = report.per_dimension || {};
  const barsHtml = Object.entries(perDim)
    .map(([k, info]) => {
      if (info.skipped || info.score === null || info.score === undefined) {
        return `<div class="bar-row">
          <div class="bar-row-head"><span>${esc(info.label || k)}</span><span class="muted">SKIPPED (${esc(info.note || "")})</span></div>
        </div>`;
      }
      const pct = Math.min(100, Math.max(0, Number(info.score) * 100));
      const thPct = Math.min(100, Math.max(0, Number(info.threshold || 0.5) * 100));
      const badgeCls = info.passed ? "pass" : "fail";
      return `<div class="bar-row">
        <div class="bar-row-head">
          <span><strong>${esc(info.label || k)}</strong> <span class="muted" style="font-size:11px">(${esc(k)})</span></span>
          <span><strong class="mono">${pct.toFixed(1)}%</strong> <span class="muted" style="font-size:11px">/ gate ${thPct.toFixed(0)}%</span> <span class="badge ${badgeCls}" style="margin-left:4px">${info.passed ? "PASS" : "LOW"}</span></span>
        </div>
        <div class="bar-track" style="position:relative">
          <div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${info.passed ? "var(--green)" : "var(--accent)"}"></div>
          <div style="position:absolute;top:0;bottom:0;left:${thPct.toFixed(1)}%;width:2px;background:rgba(255,255,255,0.45)" title="Pass threshold ${thPct.toFixed(0)}%"></div>
        </div>
        <div class="bar-evidence">${esc(info.method || "")}${info.note ? ` — ${esc(info.note)}` : ""}</div>
      </div>`;
    })
    .join("");

  return `
    <div class="three-col" style="margin-top:12px">
      <div class="kpi-card">
        <div class="kpi-label">Overall VBench Score</div>
        <div class="kpi-val" style="color:${report.passed ? "var(--green)" : "var(--accent)"}">${overallPct}%</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Gate &amp; Backend</div>
        <div style="margin-top:4px">
          <span class="badge ${report.passed ? "pass" : "fail"}">${report.passed ? "PASSED" : "NEEDS IMPROVEMENT"}</span>
          <span class="badge cycles" style="margin-left:4px">${esc(report.backend_used)}${report.device ? ` · ${esc(report.device)}` : ""}</span>
        </div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Evaluated Video</div>
        <div class="mono" style="font-size:12px;margin-top:4px">${esc(report.video_filename)} · ${esc(report.elapsed_seconds)}s</div>
      </div>
    </div>
    <div style="margin-top:12px">${barsHtml}</div>
  `;
}

function _renderVbenchComparisonTable(reportsMap) {
  const keys = Object.keys(reportsMap || {});
  if (keys.length < 2) return "";
  const [vA, vB] = keys;
  const rA = reportsMap[vA];
  const rB = reportsMap[vB];
  const dimKeys = Array.from(new Set([...Object.keys(rA.per_dimension || {}), ...Object.keys(rB.per_dimension || {})]));
  const rows = dimKeys
    .map((dk) => {
      const sA = rA.per_dimension && rA.per_dimension[dk] ? rA.per_dimension[dk].score : null;
      const sB = rB.per_dimension && rB.per_dimension[dk] ? rB.per_dimension[dk].score : null;
      const fmt = (v) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(1)}%`);
      let deltaHtml = "—";
      if (sA !== null && sA !== undefined && sB !== null && sB !== undefined) {
        const d = (sB - sA) * 100;
        const cls = d >= 0 ? "delta-pos" : "delta-neg";
        deltaHtml = `<span class="mono ${cls}">${d >= 0 ? "+" : ""}${d.toFixed(1)}%</span>`;
      }
      return `<tr><td class="mono">${esc(dk)}</td><td class="mono">${fmt(sA)}</td><td class="mono">${fmt(sB)}</td><td>${deltaHtml}</td></tr>`;
    })
    .join("");
  return `
    <div style="margin-top:14px">
      <h4 style="margin:0 0 8px;font-size:13px">Side-by-Side VBench Comparison (${esc(vA)} vs ${esc(vB)})</h4>
      <table class="data-table">
        <thead><tr><th>Dimension</th><th>${esc(vA)}</th><th>${esc(vB)}</th><th>Delta (${esc(vB)} − ${esc(vA)})</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>
    </div>
  `;
}

function _renderVbenchCardHtml(revObj, videos) {
  const reportsMap = (revObj && revObj.video_benchmarks) || {};
  const dims = (state.vbenchStatus && state.vbenchStatus.dimensions) || _DEFAULT_VBENCH_DIMS;
  const officialOk = Boolean(state.vbenchStatus && state.vbenchStatus.official_vbench_available);
  const colabT4Ok = Boolean(state.vbenchStatus && state.vbenchStatus.colab_t4_available);
  const installCmd = (state.vbenchStatus && state.vbenchStatus.install_command) || "uv venv --python 3.11 .venv-vbench && uv pip install --python .venv-vbench/bin/python eva-decord vbench";

  const videoOptions = (videos || [])
    .map((v) => `<option value="${esc(v.filename)}">${esc(v.label)} (${esc(v.filename)})</option>`)
    .join("");
  const defaultVideo = videos && videos.length ? videos[0].filename : null;
  const activeReport = (defaultVideo && reportsMap[defaultVideo]) || Object.values(reportsMap)[0] || null;
  const jobId = state.selectedJobId || "";
  const revName = revObj ? revObj.revision : "";
  const nbHref =
    jobId && revName && defaultVideo
      ? `/api/jobs/${encodeURIComponent(jobId)}/revisions/${encodeURIComponent(revName)}/vbench-colab-notebook?video_filename=${encodeURIComponent(defaultVideo)}`
      : "#";

  const dimCheckboxes = dims
    .map(
      (d) => `<label class="vbench-dim-pill" title="${esc(d.description || d.label)}">
        <input type="checkbox" class="vbench-dim-check" value="${esc(d.key)}" checked />
        <span>${esc(d.label)}</span>
      </label>`
    )
    .join("");

  return `
    <div class="card-header">
      <div>
        <h3>L2.5 Open-Source Video Benchmark (VBench / VBench++)</h3>
        <div class="muted">Supports GPU Official VBench via <strong>Local M1 (PyTorch MPS)</strong> or <strong>Auto-Push to Colab Free Tier (T4 CUDA)</strong>, plus instant CPU VBench-Lite.</div>
      </div>
      <div class="flex-row" style="gap:6px;flex-wrap:wrap">
        <span class="badge ${officialOk ? "pass" : "cycles"}">${officialOk ? "M1 MPS VBench Ready" : "Local Lite Ready"}</span>
        <span class="badge ${colabT4Ok ? "pass" : "major"}">${colabT4Ok ? "Colab T4 GPU Ready" : "Colab T4: Sign In"}</span>
      </div>
    </div>
    <div class="vbench-controls">
      <select id="vbench-video-select" ${videos && videos.length ? "" : "disabled"}>
        ${videoOptions || `<option value="">No rendered MP4 in this revision yet</option>`}
      </select>
      <select id="vbench-backend-select">
        <option value="auto">Auto (${officialOk ? "Local M1 MPS VBench" : "Fast Local Lite"})</option>
        <option value="vbench_local_m1">Local M1 GPU · Official VBench (PyTorch MPS)</option>
        <option value="vbench_colab_t4">🚀 Colab Free Tier · T4 GPU Official VBench (Auto Push)</option>
        <option value="builtin_vbench_lite">Fast Local VBench-Lite (~0.4s, No GPU)</option>
      </select>
      <button id="btn-run-vbench" type="button" class="btn btn-primary" ${videos && videos.length ? "" : "disabled"}>📊 Run VBench Evaluation</button>
      ${
        videos && videos.length
          ? `<a id="btn-vbench-colab-nb" class="btn btn-cyan" href="${esc(nbHref)}" download title="Download ready-to-run Colab Free Tier T4 VBench notebook">↓ Colab VBench .ipynb</a>`
          : ""
      }
      ${
        !colabT4Ok
          ? `<button id="btn-vbench-colab-signin" type="button" class="btn" title="Sign in to Google Colab CLI for 1-click Free Tier T4 GPU VBench">🔑 Sign In Colab T4</button>`
          : ""
      }
      <span id="vbench-feedback" class="muted" style="font-size:12px"></span>
    </div>
    <div class="vbench-dim-grid">${dimCheckboxes}</div>
    ${
      !officialOk
        ? `<details class="muted" style="margin-top:8px;font-size:12px"><summary style="cursor:pointer">Setup Local M1 GPU Official VBench (.venv-vbench, PyTorch MPS) — or use 🚀 Colab Free Tier T4 GPU above with zero local install</summary><pre class="code-box" style="margin-top:6px;padding:8px">${esc(installCmd)}</pre></details>`
        : ""
    }
    <div id="vbench-report-container">${_renderVbenchReportBody(activeReport)}</div>
    ${_renderVbenchComparisonTable(reportsMap)}
  `;
}

function _bindVbenchCardEvents(jobId, revObj, videos) {
  if (!revObj) return;
  const reportsMap = revObj.video_benchmarks || {};
  const vidSel = document.getElementById("vbench-video-select");
  const backSel = document.getElementById("vbench-backend-select");
  const runBtn = document.getElementById("btn-run-vbench");
  const fb = document.getElementById("vbench-feedback");
  const container = document.getElementById("vbench-report-container");
  const nbLink = document.getElementById("btn-vbench-colab-nb");
  const signInBtn = document.getElementById("btn-vbench-colab-signin");

  const syncNbHref = () => {
    if (!nbLink || !vidSel || !vidSel.value) return;
    const dims = Array.from(document.querySelectorAll(".vbench-dim-check:checked")).map((el) => el.value);
    nbLink.href =
      `/api/jobs/${encodeURIComponent(jobId)}/revisions/${encodeURIComponent(revObj.revision)}/vbench-colab-notebook` +
      `?video_filename=${encodeURIComponent(vidSel.value)}` +
      (dims.length ? `&dimensions=${encodeURIComponent(dims.join(","))}` : "");
  };

  if (vidSel && container) {
    vidSel.addEventListener("change", () => {
      const rep = reportsMap[vidSel.value] || null;
      container.innerHTML = _renderVbenchReportBody(rep);
      syncNbHref();
    });
  }
  document.querySelectorAll(".vbench-dim-check").forEach((cb) => cb.addEventListener("change", syncNbHref));

  if (signInBtn) {
    signInBtn.addEventListener("click", () => {
      const openColabBtn = document.getElementById("btn-open-colab-modal");
      if (openColabBtn) openColabBtn.click();
    });
  }

  if (runBtn) {
    runBtn.addEventListener("click", async () => {
      const videoFilename = vidSel ? vidSel.value : "";
      if (!videoFilename) return;
      const backend = backSel ? backSel.value : "auto";
      const dims = Array.from(document.querySelectorAll(".vbench-dim-check:checked")).map((el) => el.value);
      if (!dims.length) {
        if (fb) fb.textContent = "Please select at least 1 VBench dimension.";
        return;
      }
      runBtn.disabled = true;
      if (fb) {
        fb.textContent =
          backend === "vbench_colab_t4"
            ? `Pushing ${videoFilename} to Colab Free Tier T4 GPU (${dims.length} dims)…`
            : `Evaluating ${videoFilename} (${backend}, ${dims.length} dims)…`;
      }
      try {
        const res = await apiJson(
          `/api/jobs/${encodeURIComponent(jobId)}/revisions/${encodeURIComponent(revObj.revision)}/video-benchmark`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ video_filename: videoFilename, backend, dimensions: dims }),
          }
        );
        document.getElementById("tasks-drawer").classList.remove("hidden");
        loadTasks();
        const poll = setInterval(async () => {
          try {
            const t = await apiJson(`/api/tasks/${encodeURIComponent(res.task_id)}`);
            loadTasks();
            if (fb && t.events && t.events.length && t.status === "running") {
              fb.textContent = t.events[t.events.length - 1];
            }
            if (t.status === "completed" || t.status === "failed") {
              clearInterval(poll);
              runBtn.disabled = false;
              if (t.status === "completed") {
                if (fb) fb.textContent = "VBench evaluation complete! Refreshing…";
                await selectJob(jobId, revObj.revision);
              } else {
                if (fb) fb.textContent = `VBench failed: ${t.error || "Unknown error"}`;
              }
            }
          } catch (_) {
            clearInterval(poll);
            runBtn.disabled = false;
          }
        }, 1500);
      } catch (err) {
        runBtn.disabled = false;
        if (fb) fb.textContent = `Error: ${err.message}`;
      }
    });
  }
}

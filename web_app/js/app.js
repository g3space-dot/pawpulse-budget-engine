/**
 * PawPulse Budget Engine — Client-Side UI Controller
 * Connects static UI views cleanly to PawPulseEngine & pawpulse_weights.json.
 * Zero server calls, zero live scraping, zero paid APIs.
 */

(function () {
  "use strict";

  const Engine = window.PawPulseEngine;
  const Demo = window.PAWPULSE_DEMO_DATA;

  const state = {
    bundle: null,
    weightsBytes: 0,
    pets: Demo.pets.map((p) => Object.assign({}, p, { flags: p.flags.slice() })),
    activeFlags: Demo.pets[0].flags.slice(),
    botSignals: Object.assign({}, Demo.botPresets.viral_whatsapp),
    auditOverrides: new Set(),
    pledgedMYR: 0,
    pledgedCount: 0,
    customCounter: 200,
    activeModalPet: null,
    activeModalScore: null,
  };

  const FLAG_META = [
    { name: "Subject Focus", hint: "Single clear subject", defect: false },
    { name: "Eyes", hint: "Eyes visible & sharp", defect: false },
    { name: "Face", hint: "Front-facing head", defect: false },
    { name: "Near", hint: "Close portrait framing", defect: false },
    { name: "Action", hint: "Natural movement", defect: false },
    { name: "Accessory", hint: "Clean collar/bandana", defect: false },
    { name: "Group", hint: "Multiple animals", defect: false },
    { name: "Collage", hint: "Multi-panel grid", defect: true },
    { name: "Human", hint: "Person in frame", defect: false },
    { name: "Occlusion", hint: "Cage bars/blocking", defect: true },
    { name: "Info", hint: "Text/watermark overlay", defect: true },
    { name: "Blur", hint: "Motion/focus blur", defect: true },
  ];

  const BOT_SLIDER_SPECS = [
    { key: "events_per_min", label: "Events / min", min: 0.5, max: 140, step: 0.5 },
    { key: "inter_arrival_cv", label: "Timing CV (burstiness)", min: 0.05, max: 2.0, step: 0.01 },
    { key: "inter_arrival_entropy", label: "Timing entropy", min: 0.1, max: 3.5, step: 0.02 },
    { key: "unique_referrer_ratio", label: "Unique referrer ratio", min: 0.02, max: 1.0, step: 0.01 },
    { key: "ua_entropy", label: "Device/UA entropy", min: 0.1, max: 3.2, step: 0.02 },
    { key: "dwell_time_median_s", label: "Median dwell (sec)", min: 0.5, max: 90, step: 0.5 },
    { key: "zero_scroll_ratio", label: "Zero-scroll ratio", min: 0, max: 1, step: 0.01 },
    { key: "repeat_subnet_ratio", label: "Repeat IP subnet ratio", min: 0, max: 1, step: 0.01 },
    { key: "night_burst_fraction", label: "Off-hour burst ratio", min: 0, max: 1, step: 0.01 },
    { key: "verified_donor_overlap", label: "Verified donor overlap", min: 0, max: 0.6, step: 0.01 },
  ];

  function $(id) {
    return document.getElementById(id);
  }

  function esc(str) {
    return String(str == null ? "" : str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmtRM(v) {
    return "RM" + Number(v).toLocaleString("en-MY", { maximumFractionDigits: 2, minimumFractionDigits: v % 1 ? 2 : 0 });
  }

  function switchTab(name) {
    document.querySelectorAll(".nav-pill").forEach((b) => b.classList.toggle("active", b.dataset.tab === name));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === "tab-" + name));
    const hero = document.querySelector(".hero");
    if (hero) hero.style.display = name === "queue" ? "" : "none";
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function initTabs() {
    document.querySelectorAll(".nav-pill").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });
    document.querySelectorAll("[data-jump]").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.dataset.jump));
    });
  }

  function renderProvenance() {
    const b = state.bundle;
    const isReal = b.data_source === "KAGGLE_OFFICIAL_STARTER_CSV";
    $("provenanceBadge").textContent = isReal ? "OFFICIAL KAGGLE CSV WEIGHTS" : "SYNTHETIC_BENCHMARK_OFFLINE";
    $("provenanceBadge").className = isReal ? "badge-chip sage" : "badge-chip dark";
    $("provenanceText").textContent = isReal
      ? "Trained on mounted Kaggle starter CSVs · 100% browser inference · zero live PetFinder.my scraping"
      : "Offline schema-faithful synthetic benchmark weights (re-run notebook on Kaggle CSVs to swap) · 100% browser inference";
    const kb = (state.weightsBytes / 1024).toFixed(1) + " KB";
    $("weightsSizeLabel").textContent = "Weights: " + kb + " (<200 KB cap)";
    $("heroWeightKb").textContent = kb;
  }

  /* ---------- TAB 1: SHELTER QUEUE ---------- */
  function renderQueue() {
    const spFilter = $("filterSpecies").value;
    const rkFilter = $("filterRisk").value;
    const sortMode = $("sortQueue").value;

    const scored = state.pets.map((pet) => ({
      pet,
      score: Engine.scoreAdoption(state.bundle, pet),
    }));

    const filtered = scored.filter(({ pet, score }) => {
      if (spFilter !== "all" && String(pet.Type) !== spFilter) return false;
      if (rkFilter !== "all" && score.riskBand !== rkFilter) return false;
      return true;
    });

    filtered.sort((a, b) => {
      if (sortMode === "fee_desc") return b.pet.Fee - a.pet.Fee;
      if (sortMode === "age_desc") return b.pet.Age - a.pet.Age;
      if (sortMode === "boost_desc") return b.score.boost.amountMYR - a.score.boost.amountMYR;
      return b.score.probability - a.score.probability;
    });

    const grid = $("petGrid");
    if (!filtered.length) {
      grid.innerHTML = `<div class="card" style="grid-column:1/-1;text-align:center;color:var(--ink-muted);">No pets match the selected filters.</div>`;
      return;
    }

    grid.innerHTML = filtered
      .map(({ pet, score }) => {
        const pct = Math.round(score.probability * 100);
        const isCrit = score.riskBand === "Critical";
        const isFast = score.riskBand === "Fast-Moving";
        const displayName = pet.Name && pet.Name.trim() ? pet.Name : "(Unnamed Listing)";
        const speciesTag = Number(pet.Type) === 2 ? "CAT" : "DOG";
        const ageTxt = pet.Age < 12 ? `${pet.Age} mo` : `${(pet.Age / 12).toFixed(1)} yr`;
        const healthTxt = Number(pet.Health) === 3 ? "Serious Injury" : Number(pet.Health) === 2 ? "Minor Injury" : "Healthy";
        const vacTxt = Number(pet.Vaccinated) === 1 ? "Vac" : "No Vac";
        const steTxt = Number(pet.Sterilized) === 1 ? "Fixed" : "Unfixed";
        const chipCls = isCrit ? "burgundy" : isFast ? "sage" : "";
        const fillCls = isCrit ? "critical" : isFast ? "sage" : "";

        return `
        <article class="pet-card ${isCrit ? "critical" : ""}">
          <div>
            <div class="pet-header">
              <div class="pet-avatar" style="background:${esc(pet.coatColor || "#484b52")}">${speciesTag}</div>
              <div class="pet-title-block">
                <div class="pet-name">
                  <span>${esc(displayName)}</span>
                  <span class="badge-chip ${chipCls}">${esc(score.riskBand)}</span>
                </div>
                <div class="pet-meta">${esc(pet.PetID)} &middot; ${esc(ageTxt)} &middot; ${esc(healthTxt)} &middot; ${vacTxt} &middot; ${steTxt}</div>
              </div>
            </div>

            <div class="risk-meter" style="margin-top:12px;">
              <div class="risk-row">
                <span style="color:var(--ink-secondary);">100+ day wait risk</span>
                <span class="mono" style="font-weight:600;">${pct}%</span>
              </div>
              <div class="bar-track"><div class="bar-fill ${fillCls}" style="width:${pct}%"></div></div>
            </div>

            <p class="pet-desc" style="margin-top:10px;">${esc(pet.Description || "No listing description provided.")}</p>
          </div>

          <div>
            <div class="boost-strip" style="margin-bottom:10px;">
              <div>
                <div class="boost-name">${esc(score.boost.tier)}</div>
                <div class="boost-sub">${esc(pet.Shelter || "Partner Rescue (Synthetic)")}</div>
              </div>
              <div class="mono" style="font-size:15px;font-weight:600;">RM${score.boost.amountMYR}</div>
            </div>
            <div class="pet-actions">
              <button class="btn ${isCrit ? "btn-burgundy" : "btn-primary"}" data-sponsor="${esc(pet.PetID)}" type="button">Sponsor Boost</button>
              <button class="btn" data-inspect="${esc(pet.PetID)}" type="button">Inspect &amp; Edit</button>
            </div>
          </div>
        </article>`;
      })
      .join("");

    grid.querySelectorAll("[data-sponsor]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pet = state.pets.find((p) => p.PetID === btn.dataset.sponsor);
        if (pet) openSponsorModal(pet);
      });
    });
    grid.querySelectorAll("[data-inspect]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const pet = state.pets.find((p) => p.PetID === btn.dataset.inspect);
        if (pet) {
          populateScorerForm(pet);
          if (pet.flags) {
            state.activeFlags = pet.flags.slice();
            renderPhotoLab();
          }
          switchTab("scorer");
        }
      });
    });
  }

  /* ---------- TAB 2: LIVE PET SCORER ---------- */
  function readScorerForm() {
    return {
      PetID: "CUSTOM-" + state.customCounter,
      Name: $("fName").value.trim(),
      Shelter: "Fresh Input Profile",
      Type: Number($("fType").value),
      Age: Number($("fAge").value || 0),
      Breed1: Number($("fBreed1").value),
      Breed2: 0,
      Gender: Number($("fGender").value),
      Color1: 1,
      Color2: 0,
      Color3: 0,
      MaturitySize: Number($("fMaturity").value),
      FurLength: Number($("fFur").value),
      Vaccinated: Number($("fVaccinated").value),
      Dewormed: Number($("fDewormed").value),
      Sterilized: Number($("fSterilized").value),
      Health: Number($("fHealth").value),
      Quantity: Math.max(1, Number($("fQty").value || 1)),
      Fee: Math.max(0, Number($("fFee").value || 0)),
      State: Number($("fState").value || 41401),
      VideoAmt: Math.max(0, Number($("fVideos").value || 0)),
      PhotoAmt: Math.max(0, Number($("fPhotos").value || 0)),
      Description: $("fDesc").value,
      coatColor: "#42464e",
    };
  }

  function populateScorerForm(p) {
    $("fName").value = p.Name || "";
    $("fType").value = String(p.Type);
    $("fAge").value = String(p.Age);
    $("fBreed1").value = ["307", "266", "265", "213", "292"].includes(String(p.Breed1)) ? String(p.Breed1) : "307";
    $("fGender").value = String(p.Gender);
    $("fMaturity").value = String(p.MaturitySize);
    $("fFur").value = String(p.FurLength);
    $("fVaccinated").value = String(p.Vaccinated);
    $("fDewormed").value = String(p.Dewormed);
    $("fSterilized").value = String(p.Sterilized);
    $("fHealth").value = String(p.Health);
    $("fFee").value = String(p.Fee);
    $("fQty").value = String(p.Quantity);
    $("fPhotos").value = String(p.PhotoAmt);
    $("fVideos").value = String(p.VideoAmt);
    $("fState").value = String(p.State);
    $("fDesc").value = p.Description || "";
    updateLiveScorer();
  }

  function updateLiveScorer() {
    const pet = readScorerForm();
    const res = Engine.scoreAdoption(state.bundle, pet);
    $("scProb").textContent = (res.probability * 100).toFixed(1) + "%";
    $("scBand").textContent = res.riskBand;
    $("scBand").className = "badge-chip pill-inv";
    $("scSubMeta").textContent = `Expected speed bucket: ${res.expectedSpeed.toFixed(2)} / 4.00 · Browser latency: ${res.latencyMs.toFixed(2)} ms`;
    $("scBoostTier").textContent = res.boost.tier;
    $("scBoostPrice").textContent = "RM" + res.boost.amountMYR;
    $("scBoostReason").textContent = res.boost.reason;
    $("scBoostAnchor").textContent = "Cost anchor: " + res.boost.anchor;

    const maxAbs = Math.max(...res.topFactors.map((f) => Math.abs(f.impact)), 0.5);
    $("scFactors").innerHTML = res.topFactors.length
      ? res.topFactors
          .map((f) => {
            const w = Math.round((Math.abs(f.impact) / maxAbs) * 100);
            const color = f.impact >= 0 ? "var(--accent-burgundy)" : "var(--accent-sage)";
            const sign = f.impact >= 0 ? "+" : "";
            return `
            <div class="factor-row">
              <span class="mono">${esc(f.feature)}</span>
              <div class="factor-bar-wrap"><div class="factor-bar" style="width:${w}%;background:${color};"></div></div>
              <span class="mono num" style="color:${color};">${sign}${f.impact.toFixed(2)}</span>
            </div>`;
          })
          .join("")
      : `<div style="font-size:12px;color:var(--ink-muted);">All drivers near neutral baseline.</div>`;

    $("scTerms").textContent = res.topTerms.length
      ? "Matched TF-IDF terms: " + res.topTerms.map((t) => `${t.term} (${t.weight >= 0 ? "+" : ""}${t.weight.toFixed(2)})`).join(", ")
      : "Matched TF-IDF terms: none in 70-token vocabulary (fallback to tabular signals).";

    const c = res.components;
    $("scLogits").textContent = `z_gbdt=${c.zGb.toFixed(4)} | z_lr=${c.zLr.toFixed(4)} | z_nlp=${c.zNlp.toFixed(4)} | z_blend=${c.zBlend.toFixed(4)}`;
  }

  function initScorer() {
    $("fState").innerHTML = Demo.states.map((s) => `<option value="${s.id}">${esc(s.label)}</option>`).join("");
    $("fState").value = "41326";
    $("scorerForm").querySelectorAll("input, select, textarea").forEach((el) => {
      el.addEventListener("input", updateLiveScorer);
      el.addEventListener("change", updateLiveScorer);
    });
    $("presetSeniorDog").addEventListener("click", () => {
      populateScorerForm(Demo.pets[0]);
    });
    $("presetHealthyKitten").addEventListener("click", () => {
      populateScorerForm(Demo.pets[9]);
    });
    $("addToQueueBtn").addEventListener("click", () => {
      const pet = readScorerForm();
      state.customCounter += 1;
      pet.flags = state.activeFlags.slice();
      state.pets.unshift(pet);
      renderQueue();
      switchTab("queue");
    });
    $("sponsorScoredBtn").addEventListener("click", () => {
      openSponsorModal(readScorerForm());
    });
    updateLiveScorer();
  }

  /* ---------- TAB 3: PHOTO UPLIFT LAB ---------- */
  function renderPhotoLab() {
    const grid = $("flagGrid");
    grid.innerHTML = FLAG_META.map((meta, idx) => {
      const on = state.activeFlags[idx] === 1;
      return `
      <button class="flag-toggle ${on ? "on" : ""} ${meta.defect ? "defect" : ""}" data-flag-idx="${idx}" type="button">
        <div class="flag-toggle-head">
          <span>${esc(meta.name)}</span>
          <span class="flag-state">${on ? "1" : "0"}</span>
        </div>
        <div class="flag-hint">${esc(meta.hint)}</div>
      </button>`;
    }).join("");

    grid.querySelectorAll("[data-flag-idx]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const i = Number(btn.dataset.flagIdx);
        state.activeFlags[i] = state.activeFlags[i] === 1 ? 0 : 1;
        renderPhotoLab();
      });
    });

    const rec = Engine.recommendPhotoUplifts(state.bundle, state.activeFlags);
    $("pawScore").textContent = rec.base.score.toFixed(1);
    $("pawBreakdown").textContent =
      `Main Ridge: ${rec.base.mainRidge.toFixed(1)} · Pairwise: ${rec.base.pairwiseRidge.toFixed(1)} · GBDT: ${rec.base.gbdt.toFixed(1)}`;

    $("pawSingleRecs").innerHTML = rec.topSingles.length
      ? rec.topSingles
          .map((item) => {
            const ch = item.changes[0];
            return `
            <div style="padding:10px 0;border-bottom:1px solid var(--line-subtle);">
              <div style="display:flex;justify-content:space-between;align-items:center;">
                <strong style="font-size:13px;">${esc(ch.flag)}: ${ch.from} &rarr; ${ch.to}</strong>
                <span class="badge-chip sage">+${item.delta.toFixed(1)} pts</span>
              </div>
              <div style="font-size:12px;color:var(--ink-secondary);margin-top:4px;">${esc(item.tip)}</div>
            </div>`;
          })
          .join("")
      : `<div style="font-size:12.5px;color:var(--ink-muted);">All major metadata hygiene flags already look clean.</div>`;

    $("pawPairRec").innerHTML = rec.bestPair
      ? `
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
          <strong style="font-size:13px;">${rec.bestPair.changes.map((c) => `${esc(c.flag)} ${c.from}&rarr;${c.to}`).join(" + ")}</strong>
          <span class="badge-chip dark">+${rec.bestPair.delta.toFixed(1)} pts &rarr; ${rec.bestPair.newScore.toFixed(1)}</span>
        </div>
        <p style="margin:6px 0 0;font-size:12.5px;color:var(--ink-secondary);">${esc(rec.bestPair.tip)}</p>
        <button class="btn" id="applyPairBtn" style="margin-top:10px;" type="button">Apply retake simulation</button>`
      : `<div style="font-size:12.5px;color:var(--ink-muted);">No additional 2-flag improvement available.</div>`;

    const applyBtn = $("applyPairBtn");
    if (applyBtn && rec.bestPair) {
      applyBtn.addEventListener("click", () => {
        rec.bestPair.changes.forEach((c) => {
          const idx = FLAG_META.findIndex((m) => m.name === c.flag);
          if (idx >= 0) state.activeFlags[idx] = c.to;
        });
        renderPhotoLab();
      });
    }
  }

  function initPhotoLab() {
    $("photoPresetBad").addEventListener("click", () => {
      state.activeFlags = [0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1];
      renderPhotoLab();
    });
    $("photoPresetClean").addEventListener("click", () => {
      state.activeFlags = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];
      renderPhotoLab();
    });
    $("copyShotBriefBtn").addEventListener("click", () => {
      const rec = Engine.recommendPhotoUplifts(state.bundle, state.activeFlags);
      const lines = ["Photo Retake Checklist (PawPulse Volunteer Brief):"];
      if (rec.bestPair) {
        rec.bestPair.changes.forEach((c, i) => {
          const t = c.to === 1 ? Engine.FLAG_TIPS[c.flag].add : Engine.FLAG_TIPS[c.flag].remove;
          lines.push(`${i + 1}. ${c.flag} (${c.from}->${c.to}): ${t}`);
        });
      } else {
        lines.push("Current photo covers clean framing guidelines.");
      }
      lines.push("Note: hygiene checklist only; bright window light matters most.");
      const txt = lines.join("\n");
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(txt).catch(() => {});
      }
      $("copyStatus").textContent = "Copied brief (" + lines.length + " lines): " + lines[1];
    });
    renderPhotoLab();
  }

  /* ---------- TAB 4: ANTI-BOT GUARD ---------- */
  function renderBotSliders() {
    $("botSliders").innerHTML = BOT_SLIDER_SPECS.map((s) => {
      const val = state.botSignals[s.key];
      return `
      <div class="slider-row">
        <label for="bot_${s.key}">${esc(s.label)}</label>
        <input id="bot_${s.key}" type="range" min="${s.min}" max="${s.max}" step="${s.step}" value="${val}" />
        <span class="mono num" id="botval_${s.key}">${Number(val).toFixed(s.step < 0.1 ? 2 : 1)}</span>
      </div>`;
    }).join("");

    BOT_SLIDER_SPECS.forEach((s) => {
      $("bot_" + s.key).addEventListener("input", (e) => {
        state.botSignals[s.key] = Number(e.target.value);
        $("botval_" + s.key).textContent = state.botSignals[s.key].toFixed(s.step < 0.1 ? 2 : 1);
        updateBotScore();
      });
    });
  }

  function updateBotScore() {
    const res = Engine.scoreAntiBot(state.bundle, state.botSignals);
    $("botTrust").textContent = res.trustScore + " / 100";
    $("botVerdictChip").textContent = res.verdict;
    $("botSub").textContent = `Bot probability: ${(res.botProb * 100).toFixed(1)}% · Naive rule (>40 ev/min): ${res.naiveVelocityFlag ? "BLOCKED" : "ALLOW"}`;

    let msg = "";
    if (res.naiveVelocityFlag && res.verdict === "Auto-Eligible") {
      msg = "Saved a legitimate viral appeal! A naive events/min>40 rule would block this burst, whereas timing entropy, device diversity, dwell time, and donor overlap confirm real human sharing.";
    } else if (!res.naiveVelocityFlag && res.verdict !== "Auto-Eligible") {
      msg = "Caught a slow evasive bot! Velocity stays safely under 40/min, yet low dwell time, high zero-scroll ratio, and repeated IP subnets trigger review before sponsor funds unlock.";
    } else if (res.verdict === "Flagged-Review") {
      msg = "Coordinated automated pattern detected. Sponsor-match release paused cleanly; volunteers can still attach proof and override if real.";
    } else {
      msg = "Signal profile consistent with ordinary organic sharing; CSR match credits remain eligible.";
    }
    $("botExplain").textContent = msg;
  }

  function renderAuditTable() {
    let protectedMYR = 0;
    let protectedCount = 0;

    const rowsHtml = Demo.shareAuditLog
      .map((w) => {
        const res = Engine.scoreAntiBot(state.bundle, w);
        const overridden = state.auditOverrides.has(w.id);
        const effectiveVerdict = overridden ? "Human-Approved" : res.verdict;
        if (!overridden && res.verdict !== "Auto-Eligible") {
          protectedMYR += w.poolMYR;
          protectedCount += 1;
        }
        const chipCls =
          effectiveVerdict === "Auto-Eligible" || effectiveVerdict === "Human-Approved"
            ? "sage"
            : effectiveVerdict === "Flagged-Review"
              ? "burgundy"
              : "";
        return `
        <tr>
          <td class="mono">${esc(w.id)}</td>
          <td>${esc(w.campaign)}</td>
          <td>${esc(w.channel)}</td>
          <td class="num">RM${w.poolMYR}</td>
          <td class="num">${w.events_per_min}</td>
          <td class="num">${res.trustScore}</td>
          <td>${res.naiveVelocityFlag ? '<span class="badge-chip burgundy">Block</span>' : '<span class="badge-chip">Allow</span>'}</td>
          <td><span class="badge-chip ${chipCls}">${esc(effectiveVerdict)}</span></td>
          <td>${
            res.verdict !== "Auto-Eligible"
              ? `<button class="btn" data-override="${esc(w.id)}" type="button">${overridden ? "Revert Hold" : "Approve Override"}</button>`
              : `<span style="color:var(--ink-muted);font-size:12px;">No review needed</span>`
          }</td>
        </tr>`;
      })
      .join("");

    $("auditTableBody").innerHTML = rowsHtml;
    $("heroBotProtected").textContent = "RM" + protectedMYR.toLocaleString("en-MY");
    $("heroBotCount").textContent = `${protectedCount} held/flagged windows (${state.auditOverrides.size} volunteer override)`;

    $("auditTableBody").querySelectorAll("[data-override]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.override;
        if (state.auditOverrides.has(id)) state.auditOverrides.delete(id);
        else state.auditOverrides.add(id);
        renderAuditTable();
      });
    });
  }

  function initAntiBot() {
    document.querySelectorAll("[data-bot-preset]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.botSignals = Object.assign({}, Demo.botPresets[btn.dataset.botPreset]);
        renderBotSliders();
        updateBotScore();
      });
    });
    renderBotSliders();
    updateBotScore();
    renderAuditTable();
  }

  /* ---------- TAB 5: ECONOMICS & MODEL CARD ---------- */
  function updateEconomics() {
    const mau = Number($("econMau").value);
    const convPct = Number($("econConv").value);
    const avgGiftMYR = Number($("econGift").value);
    const matchPct = Number($("econMatchPct").value);
    const matchCapMYR = Number($("econMatchCap").value);
    const rail = $("econRail").value;
    const hostingTier = $("econHost").value;

    $("econMauVal").textContent = mau.toLocaleString("en-US");
    $("econConvVal").textContent = convPct.toFixed(1) + "%";
    $("econGiftVal").textContent = "RM" + avgGiftMYR;
    $("econMatchPctVal").textContent = matchPct + "%";
    $("econMatchCapVal").textContent = "RM" + matchCapMYR;

    const e = Engine.computeUnitEconomics({ mau, convPct, avgGiftMYR, matchPct, matchCapMYR, rail, hostingTier });
    $("econNetMYR").textContent = (e.netFundsMYR < 0 ? "-" : "") + fmtRM(Math.abs(e.netFundsMYR));
    $("econNetUSD").textContent = `USD ${e.netFundsUSD.toFixed(2)} · Net margin: ${e.marginPct.toFixed(1)}% · Break-even: ${e.breakEvenDonations} donation(s)/mo`;

    $("econBreakdown").innerHTML = `
      <div style="display:flex;justify-content:space-between;padding:3px 0;"><span>Direct gifts (${e.donations.toFixed(1)} tx)</span><span class="mono">${fmtRM(e.directGrossMYR)}</span></div>
      <div style="display:flex;justify-content:space-between;padding:3px 0;"><span>CSR matched pool (capped)</span><span class="mono">${fmtRM(e.csrMatchMYR)}</span></div>
      <div style="display:flex;justify-content:space-between;padding:3px 0;"><span>Gateway fees (${esc(e.railLabel)})</span><span class="mono">-${fmtRM(e.totalGwFeesMYR)}</span></div>
      <div style="display:flex;justify-content:space-between;padding:3px 0;"><span>Fixed hosting + inference</span><span class="mono">-$${e.totalFixedUSD.toFixed(2)} (-${fmtRM(e.totalFixedMYR)})</span></div>
      <div style="display:flex;justify-content:space-between;padding:6px 0 0;border-top:1px solid #30333a;margin-top:4px;font-weight:600;"><span>Gross raised</span><span class="mono">${fmtRM(e.totalGrossMYR)} ($${e.totalGrossUSD.toFixed(2)})</span></div>
    `;
  }

  function renderCalibrationSvg(bins) {
    const W = 440, H = 220, padL = 42, padB = 34, padT = 16, padR = 16;
    const innerW = W - padL - padR;
    const innerH = H - padT - padB;
    const x = (v) => padL + v * innerW;
    const y = (v) => padT + (1 - v) * innerH;

    const gridLines = [0, 0.25, 0.5, 0.75, 1]
      .map(
        (t) =>
          `<line x1="${padL}" y1="${y(t)}" x2="${W - padR}" y2="${y(t)}" stroke="#e7e7e3" stroke-width="1"/>` +
          `<text x="${padL - 8}" y="${y(t) + 4}" text-anchor="end" font-size="11" fill="#686c75" font-family="monospace">${t.toFixed(2)}</text>` +
          `<text x="${x(t)}" y="${H - 12}" text-anchor="middle" font-size="11" fill="#686c75" font-family="monospace">${t.toFixed(2)}</text>`
      )
      .join("");

    const pts = bins.map((b) => `${x(b.mean_pred).toFixed(1)},${y(b.empirical_rate).toFixed(1)}`).join(" ");
    const dots = bins
      .map(
        (b) =>
          `<circle cx="${x(b.mean_pred).toFixed(1)}" cy="${y(b.empirical_rate).toFixed(1)}" r="4.5" fill="#141518"><title>${esc(b.bin)}: pred=${b.mean_pred}, actual=${b.empirical_rate} (n=${b.count})</title></circle>`
      )
      .join("");

    $("calChartWrap").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block;" role="img" aria-label="Calibration reliability curve">
        ${gridLines}
        <line x1="${x(0)}" y1="${y(0)}" x2="${x(1)}" y2="${y(1)}" stroke="#b8babf" stroke-dasharray="5 4" stroke-width="1.5"/>
        <polyline points="${pts}" fill="none" stroke="#5e2c34" stroke-width="2.2"/>
        ${dots}
      </svg>`;
  }

  function renderModelCard() {
    const v = state.bundle.validation_summary;
    $("cardAMeta").textContent = `${v.adoption.n_rows.toLocaleString()} rows · ${v.adoption.cv_scheme} · Base Speed=4 rate ${(v.adoption.positive_rate_speed4 * 100).toFixed(1)}% · Speed RMSE ${v.adoption.speed_regression_rmse}`;
    $("modelATable").innerHTML = v.adoption.comparisons
      .map((r, i) => {
        const hi = i === v.adoption.comparisons.length - 1 ? "highlight-row" : "";
        return `<tr class="${hi}"><td>${esc(r.model)}</td><td class="num">${r.roc_auc.toFixed(4)}</td><td class="num">${r.pr_auc.toFixed(4)}</td><td class="num">${r.brier.toFixed(4)}</td><td class="num">${r.ece.toFixed(4)}</td><td class="num">${r.top20_lift.toFixed(2)}x</td></tr>`;
      })
      .join("");

    renderCalibrationSvg(v.adoption.calibration_bins);

    $("cardBMeta").textContent = `${v.pawpularity.n_rows.toLocaleString()} rows · ${v.pawpularity.cv_scheme} · Target mean ${v.pawpularity.target_mean} ± ${v.pawpularity.target_std}`;
    const bestB = v.pawpularity.comparisons.reduce((acc, r) => (r.rmse < acc.rmse ? r : acc), v.pawpularity.comparisons[0]);
    $("modelBTable").innerHTML = v.pawpularity.comparisons
      .map((r) => {
        const hi = r.model === bestB.model ? "highlight-row" : "";
        return `<tr class="${hi}"><td>${esc(r.model)}</td><td class="num">${r.rmse.toFixed(4)}</td><td class="num">${r.mae.toFixed(4)}</td><td class="num">${r.r2.toFixed(4)}</td></tr>`;
      })
      .join("");

    $("cardCMeta").textContent = `${v.antibot.n_rows.toLocaleString()} synthetic session-windows (overlapping gray zone + 1.5% label noise)`;
    $("modelCTable").innerHTML = v.antibot.comparisons
      .map((r, i) => {
        const hi = i === v.antibot.comparisons.length - 1 ? "highlight-row" : "";
        return `<tr class="${hi}"><td>${esc(r.model)}</td><td class="num">${r.roc_auc.toFixed(4)}</td><td class="num">${r.f1.toFixed(4)}</td><td class="num">${(r.viral_whatsapp_fpr * 100).toFixed(1)}%</td><td class="num">${(r.slow_bot_recall * 100).toFixed(1)}%</td></tr>`;
      })
      .join("");

    $("sliceTable").innerHTML = v.adoption.error_slices
      .map(
        (s) =>
          `<tr><td>${esc(s.slice)}</td><td class="num">${s.n.toLocaleString()}</td><td class="num">${s.actual_rate == null ? "--" : (s.actual_rate * 100).toFixed(1) + "%"}</td><td class="num">${s.pred_mean == null ? "--" : (s.pred_mean * 100).toFixed(1) + "%"}</td><td class="num">${s.brier == null ? "--" : s.brier.toFixed(4)}</td><td class="num">${s.auc == null ? "--" : s.auc.toFixed(4)}</td></tr>`
      )
      .join("");
  }

  function initEconomics() {
    ["econMau", "econConv", "econGift", "econMatchPct", "econMatchCap", "econRail", "econHost"].forEach((id) => {
      $(id).addEventListener("input", updateEconomics);
      $(id).addEventListener("change", updateEconomics);
    });
    $("econPessBtn").addEventListener("click", () => {
      $("econMau").value = "1000";
      $("econConv").value = "0.4";
      $("econGift").value = "30";
      $("econMatchPct").value = "0";
      $("econMatchCap").value = "0";
      $("econRail").value = "billplz_fpx";
      $("econHost").value = "cloudflare_pages";
      updateEconomics();
    });
    $("econBaseBtn").addEventListener("click", () => {
      $("econMau").value = "1000";
      $("econConv").value = "1.5";
      $("econGift").value = "50";
      $("econMatchPct").value = "50";
      $("econMatchCap").value = "500";
      $("econRail").value = "billplz_fpx";
      $("econHost").value = "cloudflare_pages";
      updateEconomics();
    });
    updateEconomics();
    renderModelCard();
  }

  /* ---------- MODALS ---------- */
  function openSponsorModal(pet) {
    const score = Engine.scoreAdoption(state.bundle, pet);
    state.activeModalPet = pet;
    state.activeModalScore = score;
    $("sponsorModalTitle").textContent = `${pet.Name || "Unnamed Listing"} — ${score.boost.tier}`;
    renderSponsorModalContent("billplz_fpx", score.boost.amountMYR);
    $("sponsorModal").classList.add("open");
  }

  function renderSponsorModalContent(rail, amount) {
    const pet = state.activeModalPet;
    const score = state.activeModalScore;
    let fee = 1.25;
    let railName = "Billplz FPX (Basic, RM1.25 flat)";
    if (rail === "hitpay_duitnow") {
      fee = amount * 0.012;
      railName = "HitPay DuitNow QR (1.2%)";
    } else if (rail === "stripe_my") {
      fee = amount * 0.03 + 1.0;
      railName = "Stripe MY (3% + RM1.00)";
    }
    const netToShelter = Math.max(0, amount - fee);
    const matchAdd = score.probability >= 0.30 ? Math.min(amount * 0.5, 60) : 0;

    $("sponsorModalBody").innerHTML = `
      <p style="margin-top:0;font-size:13px;color:var(--ink-secondary);">
        ML urgency score: <strong>${(score.probability * 100).toFixed(1)}% (${esc(score.riskBand)})</strong>.
        ${esc(score.boost.reason)}
      </p>
      <div class="grid-2" style="margin-bottom:12px;">
        <div class="field">
          <label for="modalAmount">Boost Amount (MYR)</label>
          <select id="modalAmount">
            ${[15, 30, 50, 120, 180].map((v) => `<option value="${v}" ${v === amount ? "selected" : ""}>RM${v}</option>`).join("")}
          </select>
        </div>
        <div class="field">
          <label for="modalRail">Direct Payment Rail</label>
          <select id="modalRail">
            <option value="billplz_fpx" ${rail === "billplz_fpx" ? "selected" : ""}>Billplz FPX (RM1.25)</option>
            <option value="hitpay_duitnow" ${rail === "hitpay_duitnow" ? "selected" : ""}>HitPay DuitNow QR (1.2%)</option>
            <option value="stripe_my" ${rail === "stripe_my" ? "selected" : ""}>Stripe MY (3% + RM1)</option>
          </select>
        </div>
      </div>
      <div class="receipt-box">
        <div>ROUTE     : Donor &rarr; Shelter merchant account (non-custodial)</div>
        <div>RAIL      : ${esc(railName)}</div>
        <div>GIFT      : ${fmtRM(amount)}</div>
        <div>GATEWAY   : -${fmtRM(fee)}</div>
        <div>SHELTER   : ${fmtRM(netToShelter)} net direct</div>
        <div>CSR MATCH : +${fmtRM(matchAdd)} ${matchAdd > 0 ? "(pending Anti-Bot Guard)" : "(below 30% urgent match tier)"}</div>
        <div>TAX NOTE  : Exempt receipt only if shelter is LHDN-registered NGO</div>
      </div>
      <div style="display:flex;gap:10px;margin-top:16px;">
        <button class="btn btn-burgundy" id="confirmSandboxBtn" type="button" style="flex:1;">Simulate Pledge (RM${amount})</button>
      </div>
      <div id="modalConfirmOut" style="margin-top:10px;"></div>
    `;

    $("modalAmount").addEventListener("change", () =>
      renderSponsorModalContent($("modalRail").value, Number($("modalAmount").value))
    );
    $("modalRail").addEventListener("change", () =>
      renderSponsorModalContent($("modalRail").value, Number($("modalAmount").value))
    );
    $("confirmSandboxBtn").addEventListener("click", () => {
      state.pledgedMYR += amount + matchAdd;
      state.pledgedCount += 1;
      $("heroFundsTotal").textContent = fmtRM(state.pledgedMYR);
      $("heroDonationsCount").textContent = `${state.pledgedCount} simulated Care Boost(s) pledged this session`;
      $("modalConfirmOut").innerHTML = `<div class="callout">Sandbox pledge recorded for <strong>${esc(pet.Name || pet.PetID)}</strong> (ref <span class="mono">SBX-${Date.now().toString().slice(-6)}</span>). No payment occurred.</div>`;
    });
  }

  function initModals() {
    $("closeSponsorModal").addEventListener("click", () => $("sponsorModal").classList.remove("open"));
    $("sponsorModal").addEventListener("click", (e) => {
      if (e.target === $("sponsorModal")) $("sponsorModal").classList.remove("open");
    });

    $("openEmbedBtn").addEventListener("click", () => {
      const sampleJson = JSON.stringify({
        Type: 1, Name: "Kopi", Age: 78, Breed1: 307, Breed2: 0, Gender: 1,
        Color1: 2, Color2: 1, Color3: 0, MaturitySize: 3, FurLength: 1,
        Vaccinated: 2, Dewormed: 1, Sterilized: 2, Health: 2, Quantity: 1,
        Fee: 50, VideoAmt: 0, PhotoAmt: 1,
        Description: "Quiet senior mixed dog recovering from leg injury.",
      });
      $("embedSnippetCode").textContent =
        `<!-- Drop into any shelter or PetFinder.my listing template -->\n` +
        `<div data-pawpulse-pet='${sampleJson}'></div>\n` +
        `<script src="https://pawpulse.example/js/inference.js"></script>\n` +
        `<script src="https://pawpulse.example/pawpulse-embed.js"></script>`;
      const s = Engine.scoreAdoption(state.bundle, JSON.parse(sampleJson));
      $("embedPreviewBox").innerHTML =
        `<div style="border:1px solid #d4d4ce;border-radius:14px;padding:12px 14px;background:#ffffff;display:flex;align-items:center;justify-content:space-between;gap:12px;">` +
        `<div><div style="font-size:12px;color:#484b52;">100+ day wait risk &middot; <strong>${Math.round(s.probability * 100)}% (${esc(s.riskBand)})</strong></div>` +
        `<div style="font-size:14px;font-weight:600;margin-top:2px;">${esc(s.boost.tier)} &middot; RM${s.boost.amountMYR}</div></div>` +
        `<span style="background:#141518;color:#ffffff;font-size:12px;font-weight:600;padding:8px 12px;border-radius:999px;white-space:nowrap;">Sponsor Boost</span>` +
        `</div>`;
      $("embedModal").classList.add("open");
    });
    $("closeEmbedModal").addEventListener("click", () => $("embedModal").classList.remove("open"));
    $("embedModal").addEventListener("click", (e) => {
      if (e.target === $("embedModal")) $("embedModal").classList.remove("open");
    });
  }

  /* ---------- BOOT ---------- */
  async function boot() {
    initTabs();
    const res = await fetch("./models/pawpulse_weights.json");
    const rawText = await res.text();
    state.weightsBytes = new Blob([rawText]).size;
    state.bundle = JSON.parse(rawText);

    renderProvenance();
    ["filterSpecies", "filterRisk", "sortQueue"].forEach((id) => $(id).addEventListener("change", renderQueue));
    renderQueue();
    initScorer();
    initPhotoLab();
    initAntiBot();
    initEconomics();
    initModals();
  }

  boot().catch((err) => {
    $("provenanceBadge").textContent = "MODEL LOAD ERROR";
    $("provenanceText").textContent = String(err);
  });
})();

/**
 * PawPulse Budget Engine — 100% Client-Side Pure-JS ML Inference Engine
 * Zero server calls, zero API keys, zero external dependencies.
 * Matches notebook/train_and_validate.py feature engineering & math identically.
 * License: MIT
 */

(function (global) {
  "use strict";

  const STOP_WORDS = new Set([
    "the", "and", "for", "with", "this", "that", "from", "are", "was", "were",
    "has", "have", "had", "but", "not", "you", "your", "her", "his", "she",
    "him", "our", "all", "can", "will", "just", "very", "also", "been", "being",
    "they", "them", "their", "out", "into", "more", "some", "who", "what", "when",
    "where", "please", "thank", "thanks", "pet", "pets", "animal", "animals",
  ]);

  const FLAG_TIPS = {
    "Subject Focus": {
      add: "Frame one clear pet as the sole focal subject in the foreground.",
      remove: "Avoid distracting competing subjects in focus.",
    },
    Eyes: {
      add: "Catch both eyes clearly at eye level near natural window light.",
      remove: "Avoid harsh flash closing the eyes.",
    },
    Face: {
      add: "Turn the camera so the pet's full face faces toward the lens.",
      remove: "Avoid back-of-head or steep overhead shots.",
    },
    Near: {
      add: "Step closer so the pet fills 55-75% of the frame instead of a distant cage shot.",
      remove: "Step back slightly if extreme close-up crops ears or muzzle.",
    },
    Action: {
      add: "Capture a light natural moment (head tilt, walking, playing) with sharp shutter.",
      remove: "Swap frantic motion shots for a calm seated pose.",
    },
    Accessory: {
      add: "Add one clean visual cue like a plain bandana or neat harness (no costumes).",
      remove: "Remove busy props that distract from the animal.",
    },
    Group: {
      add: "Only include littermates when explicitly adopting them as a bonded pair.",
      remove: "Photograph this animal solo so adopters immediately know who is listed.",
    },
    Collage: {
      add: "Use separate swipeable photos instead of combining panels.",
      remove: "Remove multi-photo collage borders; upload each clear photo individually.",
    },
    Human: {
      add: "Show a subtle comforting hand only if the pet looks anxious alone.",
      remove: "Crop out volunteer bodies/faces so thumbnails read clearly on mobile feeds.",
    },
    Occlusion: {
      add: "Keep kennel bars checked only if showing safety context.",
      remove: "Shoot outside cage bars, bowls, or blankets blocking the pet's face or body.",
    },
    Info: {
      add: "Put medical/fee facts in the text card, not stamped across the photo.",
      remove: "Strip text overlays, watermarks, phone numbers, and sticker banners from the lead photo.",
    },
    Blur: {
      add: "Never add artificial blur.",
      remove: "Retake outdoors or beside a bright window with elbows braced to eliminate motion blur.",
    },
  };

  function sigmoid(z) {
    const c = Math.max(-35, Math.min(35, z));
    return 1 / (1 + Math.exp(-c));
  }

  function tokenize(text) {
    if (!text) return [];
    const matches = String(text).toLowerCase().match(/[a-z]{3,}/g);
    if (!matches) return [];
    return matches.filter((t) => !STOP_WORDS.has(t));
  }

  function evalTree(node, x) {
    let cur = node;
    while (cur.v === undefined) {
      cur = x[cur.f] <= cur.t ? cur.l : cur.r;
    }
    return cur.v;
  }

  function evalGBDT(gbdt, x) {
    let sum = gbdt.base_score;
    const trees = gbdt.trees;
    for (let i = 0; i < trees.length; i++) {
      sum += evalTree(trees[i], x);
    }
    return sum;
  }

  function dot(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  }

  function standardize(x, scaler) {
    const out = new Array(x.length);
    for (let i = 0; i < x.length; i++) {
      out[i] = (x[i] - scaler.mean[i]) / scaler.scale[i];
    }
    return out;
  }

  function buildAdoptionFeatures(r) {
    const t = Number(r.Type || 1);
    const age = Math.max(0, Number(r.Age || 0));
    const b1 = Number(r.Breed1 || 0);
    const b2 = Number(r.Breed2 || 0);
    const g = Number(r.Gender || 1);
    const c1 = Number(r.Color1 || 0);
    const c2 = Number(r.Color2 || 0);
    const c3 = Number(r.Color3 || 0);
    const ms = Number(r.MaturitySize || 0);
    const fl = Number(r.FurLength || 0);
    const vac = Number(r.Vaccinated || 3);
    const dew = Number(r.Dewormed || 3);
    const ste = Number(r.Sterilized || 3);
    const hea = Number(r.Health || 1);
    const qty = Math.max(1, Number(r.Quantity || 1));
    const fee = Math.max(0, Number(r.Fee || 0));
    const vid = Number(r.VideoAmt || 0);
    const pho = Math.max(0, Number(r.PhotoAmt || 0));
    const name = String(r.Name || "").trim();
    const desc = String(r.Description || "");
    const descLen = desc.trim().length;

    const isCat = t === 2 ? 1 : 0;
    const isMixed = (b2 !== 0 && b2 !== b1) || b1 === 307 || b1 === 266 || b1 === 265 ? 1 : 0;
    const colorCnt = (c1 > 0 ? 1 : 0) + (c2 > 0 ? 1 : 0) + (c3 > 0 ? 1 : 0);
    const vacYes = vac === 1 ? 1 : 0;
    const vacNo = vac === 2 ? 1 : 0;
    const dewYes = dew === 1 ? 1 : 0;
    const steYes = ste === 1 ? 1 : 0;
    const steNo = ste === 2 ? 1 : 0;
    const hInj = hea >= 2 ? 1 : 0;
    const hSer = hea === 3 ? 1 : 0;
    const medGap = (vac !== 1 ? 1 : 0) + (dew !== 1 ? 1 : 0) + (ste !== 1 ? 1 : 0) + hInj;
    const hasName = name.length >= 2 && !["no name", "none", "unknown"].includes(name.toLowerCase()) ? 1 : 0;
    const ageLog = Math.log1p(age);
    const photoLog = Math.log1p(pho);

    return [
      isCat,
      ageLog,
      age <= 3 ? 1 : 0,
      age >= 60 ? 1 : 0,
      isMixed,
      g === 2 ? 1 : 0,
      g === 3 ? 1 : 0,
      colorCnt,
      ms,
      fl,
      vacYes,
      vacNo,
      dewYes,
      steYes,
      steNo,
      hInj,
      hSer,
      medGap,
      Math.log1p(qty),
      fee === 0 ? 1 : 0,
      Math.log1p(fee),
      vid > 0 ? 1 : 0,
      photoLog,
      hasName,
      Math.log1p(descLen),
      descLen < 40 ? 1 : 0,
      hInj * ageLog,
      photoLog * ageLog,
    ];
  }

  function scoreTfidf(nlp, text) {
    const vocab = nlp.vocab;
    const map = {};
    for (let i = 0; i < vocab.length; i++) map[vocab[i]] = i;
    const toks = tokenize(text);
    const counts = {};
    for (let i = 0; i < toks.length; i++) {
      const idx = map[toks[i]];
      if (idx !== undefined) counts[idx] = (counts[idx] || 0) + 1;
    }
    const keys = Object.keys(counts);
    if (keys.length === 0) {
      return { logit: nlp.intercept, topTerms: [] };
    }
    const vec = {};
    let normSq = 0;
    for (let i = 0; i < keys.length; i++) {
      const j = Number(keys[i]);
      const val = (1 + Math.log(counts[j])) * nlp.idf[j];
      vec[j] = val;
      normSq += val * val;
    }
    const norm = Math.sqrt(normSq) || 1;
    let logit = nlp.intercept;
    const termContribs = [];
    for (let i = 0; i < keys.length; i++) {
      const j = Number(keys[i]);
      const w = (vec[j] / norm) * nlp.coef[j];
      logit += w;
      termContribs.push({ term: vocab[j], weight: w });
    }
    termContribs.sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight));
    return { logit, topTerms: termContribs.slice(0, 5) };
  }

  function recommendedCareBoost(pet, probLongStay) {
    const isCat = Number(pet.Type) === 2;
    const hea = Number(pet.Health || 1);
    const vac = Number(pet.Vaccinated || 3);
    const ste = Number(pet.Sterilized || 3);
    const age = Number(pet.Age || 0);
    if (hea >= 2) {
      return {
        tier: hea === 3 ? "Vet Triage Boost" : "Injury Care Boost",
        amountMYR: hea === 3 ? 180 : 120,
        anchor: hea === 3 ? "SPCA/clinic stabilization benchmark" : "Follow-up vet care & medication benchmark",
        reason: hea === 3 ? "Serious injury flag raises 100+ day wait risk sharply." : "Minor injury requires treatment before rehoming.",
      };
    }
    if (ste !== 1 && age >= 6) {
      return {
        tier: isCat ? "Cat Spay/Neuter Slot" : "Dog Spay/Neuter Slot",
        amountMYR: isCat ? 120 : 180,
        anchor: isCat ? "SPCA Selangor low-cost clinic RM120 cat rate" : "SPCA Selangor low-cost clinic RM180 dog rate",
        reason: "Unsterilized adult profile stalls adopters and adds shelter intake risk.",
      };
    }
    if (vac !== 1) {
      return {
        tier: "Core Vaccination Shot",
        amountMYR: 50,
        anchor: "SPCA Selangor low-cost clinic RM50 dose benchmark",
        reason: "Missing vaccination status creates adoption friction and shelter outbreak cost.",
      };
    }
    if (probLongStay >= 0.38) {
      return {
        tier: "Meal & Deworming Boost",
        amountMYR: 30,
        anchor: "SPCA Selangor RM30 monthly basic feed/care benchmark",
        reason: "Healthy vaccinated pet predicted slow-to-adopt; cover baseline monthly upkeep.",
      };
    }
    return {
      tier: "Meal Support Micro-Boost",
      amountMYR: 15,
      anchor: "Half-month dry meal & deworming share",
      reason: "Lower urgency; light micro-boost keeps food stock steady while listed.",
    };
  }

  function scoreAdoption(bundle, pet) {
    const t0 = performance.now();
    const ma = bundle.model_a_adoption;
    const xRaw = buildAdoptionFeatures(pet);
    const xs = standardize(xRaw, ma.scaler);
    const zLr = dot(xs, ma.logistic.coef) + ma.logistic.intercept;
    const zGb = evalGBDT(ma.gbdt, xRaw);
    const nlpRes = scoreTfidf(ma.nlp_tfidf, pet.Description || "");
    const bw = ma.blend_weights;
    const zBlend = bw.gbdt * zGb + bw.logistic * zLr + bw.nlp * nlpRes.logit;
    const zCal = zBlend * ma.platt.coef[0] + ma.platt.intercept;
    const prob = sigmoid(zCal);
    const expectedSpeed = Math.max(0, Math.min(4, dot(xs, ma.speed_ridge.coef) + ma.speed_ridge.intercept));

    // Feature contributions from standardized logistic layer (transparent directional breakdown)
    const names = ma.feature_names;
    const contribs = [];
    for (let i = 0; i < names.length; i++) {
      const c = xs[i] * ma.logistic.coef[i];
      if (Math.abs(c) >= 0.04) {
        contribs.push({ feature: names[i], impact: c });
      }
    }
    contribs.sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact));

    const band =
      prob >= 0.50 ? "Critical" : prob >= 0.30 ? "Elevated" : prob >= 0.16 ? "Moderate" : "Fast-Moving";
    const latencyMs = performance.now() - t0;

    return {
      probability: prob,
      expectedSpeed,
      riskBand: band,
      components: { zGb, zLr, zNlp: nlpRes.logit, zBlend },
      topFactors: contribs.slice(0, 6),
      topTerms: nlpRes.topTerms,
      boost: recommendedCareBoost(pet, prob),
      latencyMs,
    };
  }

  function predictPawpularityRaw(mb, flags12) {
    const xPair = flags12.slice();
    const pairs = mb.pairwise_indices;
    for (let k = 0; k < pairs.length; k++) {
      xPair.push(flags12[pairs[k][0]] * flags12[pairs[k][1]]);
    }
    const pPair = dot(xPair, mb.pairwise_ridge.coef) + mb.pairwise_ridge.intercept;
    const pGb = evalGBDT(mb.gbdt, flags12);
    const pMain = dot(flags12, mb.main_ridge.coef) + mb.main_ridge.intercept;
    const bw = mb.blend_weights;
    return {
      score: Math.max(1, Math.min(100, bw.pairwise_ridge * pPair + bw.gbdt * pGb)),
      mainRidge: Math.max(1, Math.min(100, pMain)),
      pairwiseRidge: Math.max(1, Math.min(100, pPair)),
      gbdt: Math.max(1, Math.min(100, pGb)),
    };
  }

  function recommendPhotoUplifts(bundle, flags12) {
    const mb = bundle.model_b_pawpularity;
    const base = predictPawpularityRaw(mb, flags12);
    const names = mb.flags;

    // Single flips (realistic volunteer actions; never suggest adding Blur/Info/Collage/Occlusion)
    const forbidSetToOne = new Set([7, 9, 10, 11]); // Collage, Occlusion, Info, Blur
    const candidates = [];

    for (let i = 0; i < 12; i++) {
      const targetVal = flags12[i] === 1 ? 0 : 1;
      if (targetVal === 1 && forbidSetToOne.has(i)) continue;
      if (targetVal === 0 && (i === 1 || i === 2 || i === 3 || i === 0)) continue; // don't tell them to hide eyes/face
      const trial = flags12.slice();
      trial[i] = targetVal;
      const res = predictPawpularityRaw(mb, trial);
      const delta = res.score - base.score;
      if (delta > 0.15) {
        candidates.push({
          indices: [i],
          changes: [{ flag: names[i], from: flags12[i], to: targetVal }],
          delta,
          newScore: res.score,
          tip: targetVal === 1 ? FLAG_TIPS[names[i]].add : FLAG_TIPS[names[i]].remove,
        });
      }
    }

    // Best 2-flag combo from top singles
    const pairCandidates = [];
    for (let a = 0; a < Math.min(candidates.length, 6); a++) {
      for (let b = a + 1; b < Math.min(candidates.length, 6); b++) {
        const i = candidates[a].indices[0];
        const j = candidates[b].indices[0];
        const trial = flags12.slice();
        trial[i] = candidates[a].changes[0].to;
        trial[j] = candidates[b].changes[0].to;
        const res = predictPawpularityRaw(mb, trial);
        const delta = res.score - base.score;
        pairCandidates.push({
          indices: [i, j],
          changes: [candidates[a].changes[0], candidates[b].changes[0]],
          delta,
          newScore: res.score,
          tip: `${candidates[a].tip} ${candidates[b].tip}`,
        });
      }
    }

    candidates.sort((a, b) => b.delta - a.delta);
    pairCandidates.sort((a, b) => b.delta - a.delta);

    return {
      base,
      topSingles: candidates.slice(0, 3),
      bestPair: pairCandidates[0] || null,
    };
  }

  function scoreAntiBot(bundle, signals) {
    const mc = bundle.model_c_antibot;
    const fnames = mc.feature_names;
    const x = fnames.map((k) => Number(signals[k] ?? 0));
    const xs = standardize(x, mc.scaler);
    const pLr = sigmoid(dot(xs, mc.logistic.coef) + mc.logistic.intercept);
    const pGb = sigmoid(evalGBDT(mc.gbdt, x));
    const bw = mc.blend_weights;
    const botProb = bw.gbdt * pGb + bw.logistic * pLr;
    const trustScore = Math.round((1 - botProb) * 100);
    const thr = mc.thresholds;
    const verdict =
      botProb <= thr.auto_eligible_max
        ? "Auto-Eligible"
        : botProb <= thr.shadow_hold_max
          ? "Shadow-Hold"
          : "Flagged-Review";
    const naiveVelocityFlag = Number(signals.events_per_min || 0) > 40;
    return {
      botProb,
      trustScore,
      verdict,
      naiveVelocityFlag,
      components: { pGb, pLr },
    };
  }

  function computeUnitEconomics(opts) {
    const mau = Number(opts.mau ?? 1000);
    const convRate = Number(opts.convPct ?? 1.5) / 100;
    const avgGift = Number(opts.avgGiftMYR ?? 50);
    const rail = opts.rail ?? "billplz_fpx";
    const matchRatio = Number(opts.matchPct ?? 50) / 100;
    const matchCapMYR = Number(opts.matchCapMYR ?? 500);
    const hostingTier = opts.hostingTier ?? "cloudflare_pages";
    const fxMyrPerUsd = 4.173; // Verified Dec 22, 2026 closing rate (~4.17 MYR/USD)

    const donations = mau * convRate;
    const directGrossMYR = donations * avgGift;
    const csrMatchMYR = Math.min(matchCapMYR, directGrossMYR * matchRatio);
    const totalGrossMYR = directGrossMYR + csrMatchMYR;

    let gwFeePerTxMYR = 1.25;
    let railLabel = "Billplz FPX (Basic, RM1.25 flat)";
    if (rail === "hitpay_duitnow") {
      gwFeePerTxMYR = avgGift * 0.012;
      railLabel = "HitPay DuitNow QR (1.2%)";
    } else if (rail === "stripe_my") {
      gwFeePerTxMYR = avgGift * 0.03 + 1.0;
      railLabel = "Stripe Malaysia (3% + RM1.00)";
    }
    const totalGwFeesMYR = donations * gwFeePerTxMYR;

    let fixedHostingUSD = 0;
    let fixedInferenceUSD = 0;
    let hostingLabel = "Cloudflare Pages Free (unlimited static BW)";
    if (hostingTier === "github_pages") {
      fixedHostingUSD = 0;
      hostingLabel = "GitHub Pages Free (static)";
    } else if (hostingTier === "vps_compare") {
      fixedHostingUSD = 12.0;
      hostingLabel = "Small Cloud VPS Comparison ($12/mo)";
    } else if (hostingTier === "llm_chain_compare") {
      fixedHostingUSD = 12.0;
      fixedInferenceUSD = (mau / 1000) * 38.0; // illustrative multi-call LLM API chain comparison
      hostingLabel = "VPS + Naive LLM API Chain ($50/mo per 1K)";
    }

    const totalFixedUSD = fixedHostingUSD + fixedInferenceUSD;
    const totalFixedMYR = totalFixedUSD * fxMyrPerUsd;
    const netFundsMYR = totalGrossMYR - totalGwFeesMYR - totalFixedMYR;
    const netFundsUSD = netFundsMYR / fxMyrPerUsd;
    const marginPct = totalGrossMYR > 0 ? (netFundsMYR / totalGrossMYR) * 100 : 0;

    return {
      donations,
      directGrossMYR,
      csrMatchMYR,
      totalGrossMYR,
      totalGrossUSD: totalGrossMYR / fxMyrPerUsd,
      totalGwFeesMYR,
      totalGwFeesUSD: totalGwFeesMYR / fxMyrPerUsd,
      fixedHostingUSD,
      fixedInferenceUSD,
      totalFixedUSD,
      totalFixedMYR,
      netFundsMYR,
      netFundsUSD,
      marginPct,
      railLabel,
      hostingLabel,
      fxMyrPerUsd,
      breakEvenDonations: totalFixedMYR > 0 ? Math.ceil(totalFixedMYR / Math.max(avgGift - gwFeePerTxMYR, 1)) : 1,
    };
  }

  global.PawPulseEngine = {
    FLAG_TIPS,
    buildAdoptionFeatures,
    scoreAdoption,
    predictPawpularityRaw,
    recommendPhotoUplifts,
    scoreAntiBot,
    computeUnitEconomics,
  };
})(typeof window !== "undefined" ? window : globalThis);

/**
 * PawPulse Embeddable Widget (<script src="./pawpulse-embed.js"></script>)
 * Drop-in non-custodial Care Boost badge for partner shelter sites.
 * Runs 100% locally in browser using PawPulseEngine + pawpulse_weights.json.
 * Zero tracking cookies, zero external API calls.
 */
(function () {
  "use strict";
  const scriptEl = document.currentScript;
  const hosts = document.querySelectorAll("[data-pawpulse-pet]");
  if (!hosts.length || !window.PawPulseEngine) return;

  const weightsUrl =
    scriptEl?.dataset?.pawpulseWeightsUrl ||
    new URL("./models/pawpulse_weights.json", scriptEl?.src || window.location.href).href;

  fetch(weightsUrl)
    .then((r) => r.json())
    .then((bundle) => {
      hosts.forEach((el) => {
        try {
          const pet = JSON.parse(el.getAttribute("data-pawpulse-pet"));
          const res = window.PawPulseEngine.scoreAdoption(bundle, pet);
          const pct = Math.round(res.probability * 100);
          el.innerHTML =
            `<div style="font-family:system-ui,sans-serif;border:1px solid rgba(20,21,24,.12);border-radius:14px;padding:12px 14px;background:#ffffff;color:#141518;display:flex;align-items:center;justify-content:space-between;gap:12px;max-width:440px;">` +
            `<div><div style="font-size:12px;color:#474a52;">100+ day wait risk &middot; <strong>${pct}% (${res.riskBand})</strong></div>` +
            `<div style="font-size:14px;font-weight:600;margin-top:2px;">${res.boost.tier} &middot; RM${res.boost.amountMYR}</div></div>` +
            `<span style="background:#141518;color:#ffffff;font-size:12px;font-weight:600;padding:8px 12px;border-radius:999px;white-space:nowrap;">Sponsor Boost</span>` +
            `</div>`;
        } catch (err) {
          el.textContent = "PawPulse embed: invalid pet JSON";
        }
      });
    })
    .catch(() => {
      hosts.forEach((el) => { el.textContent = "PawPulse model weights unavailable."; });
    });
})();

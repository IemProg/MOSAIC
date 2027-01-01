(() => {
  "use strict";

  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

  /* ---------- Theme toggle ---------- */
  const themeBtn = $("#themeBtn");
  const syncTheme = () => {
    const dark = document.documentElement.dataset.theme === "dark";
    themeBtn?.setAttribute("aria-pressed", String(dark));
  };
  syncTheme();
  themeBtn?.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    if (next === "dark") document.documentElement.dataset.theme = "dark";
    else delete document.documentElement.dataset.theme;
    try { localStorage.setItem("theme", next); } catch (_) {}
    syncTheme();
    renderDoseAlpha();
  });

  /* ---------- KaTeX auto-render ---------- */
  const renderMath = () => {
    if (typeof window.renderMathInElement !== "function") return;
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false }
      ],
      trust: (ctx) => ctx.command === "\\htmlClass",
      throwOnError: false
    });
  };
  if (document.readyState === "complete") renderMath();
  else window.addEventListener("load", renderMath);

  /* ---------- Tooltip helper ---------- */
  const tip = $("#tip");
  const showTip = (html, x, y) => {
    if (!tip) return;
    tip.innerHTML = html;
    tip.classList.add("on");
    tip.setAttribute("aria-hidden", "false");
    const pad = 14;
    const w = tip.offsetWidth || 240;
    const h = tip.offsetHeight || 70;
    let left = x + pad;
    let top = y - h - 10;
    if (left + w > window.innerWidth - 12) left = x - w - pad;
    if (top < 12) top = y + pad;
    tip.style.left = `${Math.max(10, left)}px`;
    tip.style.top = `${Math.max(10, top)}px`;
  };
  const hideTip = () => {
    if (!tip) return;
    tip.classList.remove("on");
    tip.setAttribute("aria-hidden", "true");
  };

  /* =====================================================================
     DATA (100% verbatim from MOSAIC paper tables & locked result JSONs)
     ===================================================================== */

  // 1. 12-Model Audit (Table 1 & results/audit/*/summary.json)
  const AUDIT_MODELS = [
    {
      name: "SD3.5-M · Flow-GRPO (no KL)",
      reward: "GenEval",
      cat: "verifier",
      accB: 63.2, accT: 95.2,
      cov8B: 3.25, cov8T: 2.93, cov8Sig: false,
      cov16B: 5.44, cov16T: 3.98, cov16SE: 0.32, cov16Sig: true,
      pass8B: 86.2, pass8T: 99.6, pass8Sig: false,
      collapseK: 9,
      debt8: "1.95 (39%)", debtSig: true
    },
    {
      name: "SD3.5-M · Flow-GRPO (no KL)",
      reward: "PickScore",
      cat: "preference",
      accB: 82.1, accT: 83.8,
      cov8B: 3.59, cov8T: 2.89, cov8Sig: true,
      cov16B: 5.39, cov16T: 3.99, cov16SE: 0.25, cov16Sig: true,
      pass8B: 94.0, pass8T: 94.1, pass8Sig: false,
      collapseK: 2,
      debt8: "0.82 (20%)", debtSig: true
    },
    {
      name: "SDXL · Diffusion-DPO (full)",
      reward: "Pick-a-Pic",
      cat: "preference",
      accB: 76.1, accT: 80.4,
      cov8B: 4.21, cov8T: 3.77, cov8Sig: true,
      cov16B: 6.83, cov16T: 5.72, cov16SE: 0.20, cov16Sig: true,
      pass8B: 92.4, pass8T: 94.1, pass8Sig: false,
      collapseK: 4,
      debt8: "0.79 (15%)", debtSig: true
    },
    {
      name: "SD3.5-M · Flow-GRPO (KL)",
      reward: "PickScore",
      cat: "preference",
      accB: 82.1, accT: 85.0,
      cov8B: 3.59, cov8T: 3.15, cov8Sig: true,
      cov16B: 5.39, cov16T: 4.37, cov16SE: 0.24, cov16Sig: true,
      pass8B: 94.0, pass8T: 93.2, pass8Sig: false,
      collapseK: 5,
      debt8: "0.54 (13%)", debtSig: true
    },
    {
      name: "FLUX.1-dev · Flow-GRPO",
      reward: "PickScore",
      cat: "preference",
      accB: 79.8, accT: 85.0,
      cov8B: 3.25, cov8T: 2.85, cov8Sig: true,
      cov16B: 4.72, cov16T: 3.79, cov16SE: 0.23, cov16Sig: true,
      pass8B: 93.8, pass8T: 93.6, pass8Sig: false,
      collapseK: 6,
      debt8: "0.65 (17%)", debtSig: true
    },
    {
      name: "FLUX.1-dev · SRPO / Direct-Align",
      reward: "HPSv2.1",
      cat: "preference",
      accB: 83.6, accT: 82.8,
      cov8B: 3.58, cov8T: 3.35, cov8Sig: false, cov8Uncorr: true,
      cov16B: 5.24, cov16T: 4.88, cov16SE: 0.19, cov16Sig: false,
      pass8B: 96.2, pass8T: 93.4, pass8Sig: false, pass8Uncorr: true,
      collapseK: 2,
      debt8: "0.15 (4%)", debtSig: false
    },
    {
      name: "FLUX.1-dev · Pref-GRPO (full)",
      reward: "UnifiedReward",
      cat: "preference",
      accB: 83.6, accT: 85.2,
      cov8B: 3.58, cov8T: 3.73, cov8Sig: false,
      cov16B: 5.24, cov16T: 5.60, cov16SE: 0.21, cov16Sig: false,
      pass8B: 96.2, pass8T: 94.6, pass8Sig: false,
      collapseK: null,
      debt8: "-0.11 (-3%)", debtSig: false
    },
    {
      name: "SD3.5-M · Flow-GRPO (KL)",
      reward: "GenEval",
      cat: "verifier",
      accB: 63.2, accT: 92.2,
      cov8B: 3.25, cov8T: 3.89, cov8Sig: false,
      cov16B: 5.44, cov16T: 5.81, cov16SE: 0.30, cov16Sig: false,
      pass8B: 86.2, pass8T: 98.1, pass8Sig: false,
      collapseK: null,
      debt8: "1.00 (20%)", debtSig: true
    },
    {
      name: "FLUX.1-dev · Flow-GRPO",
      reward: "GenEval",
      cat: "verifier",
      accB: 59.9, accT: 88.9,
      cov8B: 2.85, cov8T: 3.61, cov8Sig: false,
      cov16B: 4.60, cov16T: 5.54, cov16SE: 0.29, cov16Sig: false,
      pass8B: 80.9, pass8T: 97.7, pass8Sig: false,
      collapseK: null,
      debt8: "0.62 (14%)", debtSig: true
    },
    {
      name: "SD3.5-M · Flow-GRPO (KL)",
      reward: "OCR",
      cat: "verifier",
      accB: 10.1, accT: 43.5,
      cov8B: 0.71, cov8T: 2.07, cov8Sig: false,
      cov16B: 1.28, cov16T: 3.19, cov16SE: 0.19, cov16Sig: false,
      pass8B: 44.3, pass8T: 80.5, pass8Sig: false,
      collapseK: null,
      debt8: "— (low base acc)", debtSig: false
    },
    {
      name: "SD3.5-M · Flow-DPPO",
      reward: "GenEval2",
      cat: "verifier",
      accB: 11.3, accT: 68.2,
      cov8B: 0.68, cov8T: 2.27, cov8Sig: false,
      cov16B: 1.14, cov16T: 3.04, cov16SE: 0.13, cov16Sig: false,
      pass8B: 28.7, pass8T: 86.2, pass8Sig: false,
      collapseK: null,
      debt8: "1.66 (35%)", debtSig: true
    },
    {
      name: "FLUX.1-dev · Flow-GRPO",
      reward: "OCR",
      cat: "verifier",
      accB: 29.1, accT: 78.5,
      cov8B: 1.72, cov8T: 4.06, cov8Sig: false,
      cov16B: 2.92, cov16T: 6.73, cov16SE: 0.30, cov16Sig: false,
      pass8B: 66.9, pass8T: 94.2, pass8Sig: false,
      collapseK: null,
      debt8: "-0.42 (-9%)", debtSig: false
    }
  ];

  // 2. Causal Prompt-Order Swap (Table S3, tab_swap27.tex)
  const SWAP_DATA = [
    { model: "SD3.5-M", variant: "Base", isTuned: false, orig: 65.0, swap: 41.6, flip: 19.1, ci: "[4.0, 31.8]", dx: "+0.162" },
    { model: "SD3.5-M", variant: "Flow-GRPO (KL)", isTuned: true, orig: 94.1, swap: 9.7, flip: 84.6, ci: "[77.7, 89.4]", dx: "+0.819" },
    { model: "SD3.5-M", variant: "Flow-GRPO (no KL)", isTuned: true, orig: 96.8, swap: 3.8, flip: 93.3, ci: "[86.1, 98.8]", dx: "+0.901" },
    { model: "SD3.5-M", variant: "DiffusionNFT", isTuned: true, orig: 96.6, swap: 6.1, flip: 90.9, ci: "[84.1, 96.5]", dx: "+0.743" },
    { model: "FLUX.1-dev", variant: "Base", isTuned: false, orig: 61.0, swap: 38.5, flip: 24.3, ci: "[12.4, 37.6]", dx: "+0.170" },
    { model: "FLUX.1-dev", variant: "Flow-GRPO", isTuned: true, orig: 92.9, swap: 6.7, flip: 85.6, ci: "[78.6, 92.4]", dx: "+0.637" }
  ];

  // 3. LoRA Dose-Response curves (verbatim from results/debt/se_1105/debt.json)
  const DOSE_CURVES = {
    nokl: {
      label: "SD3.5-M GenEval (no KL) · 150 prompts",
      note: "Pushing α from 0.25 → 1.00 raises accuracy from 82.5% to 95.2%, yet distinct correct modes drop from 3.67 down to 2.93—opening 1.55 modes (34.6%) of avoidable debt (1.95 / 39% on the 124 base-solvable prompts).",
      pts: [
        { a: 0.00, acc: 63.2, cov: 3.25, ideal: 3.25, debt: 0.00, se: 0.00, pct: 0.0 },
        { a: 0.25, acc: 82.5, cov: 3.67, ideal: 4.22, debt: 0.55, se: 0.10, pct: 13.1 },
        { a: 0.50, acc: 93.6, cov: 3.43, ideal: 4.53, debt: 1.09, se: 0.14, pct: 24.2 },
        { a: 0.75, acc: 96.3, cov: 3.18, ideal: 4.56, debt: 1.39, se: 0.15, pct: 30.4 },
        { a: 1.00, acc: 95.2, cov: 2.93, ideal: 4.48, debt: 1.55, se: 0.15, pct: 34.6 }
      ]
    },
    kl: {
      label: "SD3.5-M GenEval (KL) · 150 prompts",
      note: "Adding KL regularization keeps Cov₈ above the base (3.89 vs. 3.25), but still leaves 0.62 modes (13.7%) of debt across all 150 prompts—and 1.00 mode (20%) on the 124 base-solvable prompts.",
      pts: [
        { a: 0.00, acc: 63.2, cov: 3.25, ideal: 3.25, debt: 0.00, se: 0.00, pct: 0.0 },
        { a: 0.25, acc: 71.2, cov: 3.52, ideal: 3.68, debt: 0.16, se: 0.05, pct: 4.3 },
        { a: 0.50, acc: 82.9, cov: 3.99, ideal: 4.22, debt: 0.23, se: 0.08, pct: 5.5 },
        { a: 0.75, acc: 89.3, cov: 3.98, ideal: 4.43, debt: 0.45, se: 0.11, pct: 10.1 },
        { a: 1.00, acc: 92.2, cov: 3.89, ideal: 4.51, debt: 0.62, se: 0.13, pct: 13.7 }
      ]
    },
    pick: {
      label: "SD3.5-M PickScore (KL) · 100 prompts",
      note: "With a preference reward, Soft-TIFA stays around 84–88%, while increasing α steadily trims distinct correct modes from 3.78 down to 3.14 (debt 0.60, 15.9%) as the model concentrates on high-PickScore styles.",
      pts: [
        { a: 0.00, acc: 84.4, cov: 3.78, ideal: 3.78, debt: 0.00, se: 0.00, pct: 0.0 },
        { a: 0.25, acc: 87.1, cov: 3.69, ideal: 3.78, debt: 0.09, se: 0.07, pct: 2.3 },
        { a: 0.50, acc: 88.3, cov: 3.46, ideal: 3.81, debt: 0.35, se: 0.09, pct: 9.2 },
        { a: 0.75, acc: 86.9, cov: 3.33, ideal: 3.76, debt: 0.43, se: 0.13, pct: 11.4 },
        { a: 1.00, acc: 86.5, cov: 3.14, ideal: 3.74, debt: 0.60, se: 0.15, pct: 15.9 }
      ]
    }
  };

  // 4. 6-Model Variety Debt & Repayment (Table S2, tab_debt_repaid.tex & final_r8.json)
  const DEBT_REPAID = [
    { model: "SD3.5-M GenEval (no KL)", evalType: "Detector · 124 prompts", ideal: 4.96, tuned: 3.01, debt: "1.95 ± 0.15", debtPct: "39%", mosaicCov: 4.83, mosaicPct: "93%", bestSingle: "93%", plainRew: "66%", naiveMix: "0%" },
    { model: "SD3.5-M GenEval (KL)", evalType: "Detector · 124 prompts", ideal: 5.02, tuned: 4.02, debt: "1.00 ± 0.13", debtPct: "20%", mosaicCov: 4.97, mosaicPct: "95%", bestSingle: "82%", plainRew: ">100%", naiveMix: "−1%" },
    { model: "SD3.5-M PickScore (KL)", evalType: "Soft-TIFA · 95 prompts", ideal: 3.93, tuned: 3.30, debt: "0.63 ± 0.15", debtPct: "16%", mosaicCov: 4.53, mosaicPct: ">100%", bestSingle: "89%", plainRew: ">100%", naiveMix: ">100%" },
    { model: "FLUX.1-dev GenEval", evalType: "Detector · 93 prompts", ideal: 4.49, tuned: 3.87, debt: "0.62 ± 0.13", debtPct: "14%", mosaicCov: 5.01, mosaicPct: ">100%", bestSingle: ">100%", plainRew: ">100%", naiveMix: "21%" },
    { model: "FLUX.1-dev PickScore", evalType: "Soft-TIFA · 82 prompts", ideal: 3.80, tuned: 3.19, debt: "0.62 ± 0.19", debtPct: "16%", mosaicCov: 5.61, mosaicPct: ">100%", bestSingle: ">100%", plainRew: ">100%", naiveMix: ">100%" },
    { model: "SDXL Diffusion-DPO", evalType: "Soft-TIFA · 76 prompts", ideal: 5.25, tuned: 4.54, debt: "0.72 ± 0.14", debtPct: "14%", mosaicCov: 5.27, mosaicPct: ">100%", bestSingle: "65%", plainRew: ">100%", naiveMix: "89%" }
  ];

  // 5. 6-Model Calibration (Table 4 & Table S1c) + Preference Retention (Table S6)
  const CALIB_ACC = [
    { model: "SD3.5-M GenEval (no KL)", pick: "rewr.@0.75 ×8", tuned: 2.93, bestRef: 4.42, mosaic: 4.49, acc: "93.7%", gain: "+53%", dRef: "+0.07 ± 0.16", compact: "4.49 · 2.9× cheaper (9.2 GPU-h)" },
    { model: "SD3.5-M GenEval (KL)", pick: "plain rewr. ×8", tuned: 3.87, bestRef: 4.64, mosaic: 4.79, acc: "90.3%", gain: "+24%", dRef: "+0.15 ± 0.17", compact: "4.78 · 3.0× cheaper (9.0 GPU-h)" },
    { model: "FLUX.1-dev GenEval", pick: "PG ×8", tuned: 3.61, bestRef: 3.90, mosaic: 4.11, acc: "86.8%", gain: "+14%", dRef: "+0.21 ± 0.19", compact: "4.10 · 2.4× cheaper (19.3 GPU-h)" },
    { model: "FLUX.1-dev PickScore", pick: "rewr.@0.75 ×8", tuned: 2.97, bestRef: 4.90, mosaic: 5.21, acc: "85.4%", gain: "+76%", dRef: "+0.31 ± 0.45", compact: "5.23 · 2.5× cheaper (11.7 GPU-h)" },
    { model: "SD3.5-M PickScore (KL)", pick: "5 Base + 3 Tuned", tuned: 3.11, bestRef: 4.08, mosaic: 4.50, acc: "84.5%", gain: "+45%", dRef: "+0.42 ± 0.40", compact: "4.48 · 2.0× cheaper (5.4 GPU-h)" },
    { model: "SDXL Diffusion-DPO", pick: "6 Tuned + 2 Base", tuned: 3.92, bestRef: 4.24, mosaic: 4.26, acc: "79.7%", gain: "+9%", dRef: "+0.02 ± 0.15", compact: "4.29 · 1.9× cheaper (9.6 GPU-h)" }
  ];

  const CALIB_PREF = {
    "75": [
      {
        model: "FLUX.1-dev PickScore",
        constraint: "≥75% PickScore gap",
        pick: "4T + 4 RW@0.75",
        tuned: 2.97, single: 3.16, failRew: 5.11, mosaic: 4.42,
        prefNote: "Pick 23.69 (tuned 23.95) · Soft-TIFA 86.3%",
        failNote: "Plain rewrites fail Pick (23.41)",
        deltaSingle: "+1.25 ± 0.21 vs. best feasible single"
      },
      {
        model: "SDXL Diffusion-DPO",
        constraint: "≥75% PickScore gap",
        pick: "6T + 2 Base",
        tuned: 3.92, single: 3.97, failRew: 5.16, mosaic: 4.23,
        prefNote: "Pick 22.39 (tuned 22.43) · Soft-TIFA 80.2%",
        failNote: "Plain rewrites fail Pick (22.06) & acc (74.7%)",
        deltaSingle: "+0.26 ± 0.12 vs. best feasible single"
      },
      {
        model: "SD3.5-M PickScore (KL)",
        constraint: "≥75% PickScore gap",
        pick: "6T + 2 RW@0.5",
        tuned: 3.11, single: 3.70, failRew: 5.30, mosaic: 4.17,
        prefNote: "Pick 23.18 (tuned 23.38) · Soft-TIFA 84.5%",
        failNote: "Plain rewrites fail Pick (22.95) & acc (80.3%)",
        deltaSingle: "+0.47 ± 0.29 vs. best feasible single"
      }
    ],
    "90": [
      {
        model: "FLUX.1-dev PickScore",
        constraint: "≥90% PickScore gap",
        pick: "3T + 5 sw τ=0.2",
        tuned: 2.97, single: 3.11, failRew: 5.11, mosaic: 3.56,
        prefNote: "Pick 23.85 (tuned 23.95) · Soft-TIFA 86.2%",
        failNote: "Plain rewrites fail Pick (23.41)",
        deltaSingle: "+0.45 ± 0.12 vs. best feasible single"
      },
      {
        model: "SDXL Diffusion-DPO",
        constraint: "≥90% PickScore gap",
        pick: "6T + 2 LoRA 0.25",
        tuned: 3.92, single: 3.97, failRew: 5.16, mosaic: 4.13,
        prefNote: "Pick 22.42 (tuned 22.43) · Soft-TIFA 80.3%",
        failNote: "Plain rewrites fail Pick (22.06)",
        deltaSingle: "+0.16 ± 0.10 vs. best feasible single"
      },
      {
        model: "SD3.5-M PickScore (KL)",
        constraint: "≥90% PickScore gap",
        pick: "6T + 2 rewr.",
        tuned: 3.11, single: 3.27, failRew: 5.30, mosaic: 3.74,
        prefNote: "Pick 23.28 (tuned 23.38) · Soft-TIFA 85.5%",
        failNote: "Plain rewrites fail Pick (22.95)",
        deltaSingle: "+0.47 ± 0.24 vs. best feasible single"
      }
    ],
    "alt": [
      {
        model: "SDXL Diffusion-DPO (HPSv2.1)",
        constraint: "≥75% HPSv2.1 gap",
        pick: "6T + 2 Base",
        tuned: 3.92, single: 3.95, failRew: 5.16, mosaic: 4.24,
        prefNote: "HPSv2.1 28.19 (tuned 28.52) · Soft-TIFA 80.1%",
        failNote: "Plain rewrites violate HPSv2.1 & Soft-TIFA",
        deltaSingle: "+0.29 ± 0.13 vs. best feasible single"
      },
      {
        model: "SD3.5-M PickScore (KL)",
        constraint: "≥50% PickScore gap",
        pick: "3T + 5 sw τ=0.4",
        tuned: 3.11, single: 3.69, failRew: 5.30, mosaic: 4.44,
        prefNote: "Pick 23.01 (tuned 23.38) · Soft-TIFA 84.4%",
        failNote: "Plain rewrites fail Pick (22.95) & acc (80.3%)",
        deltaSingle: "+0.75 ± 0.36 vs. best feasible single"
      },
      {
        model: "FLUX.1-dev PickScore",
        constraint: "≥75% PickScore gap",
        pick: "4T + 4 RW@0.75",
        tuned: 2.97, single: 3.16, failRew: 5.11, mosaic: 4.42,
        prefNote: "Pick 23.69 (tuned 23.95) · Soft-TIFA 86.3%",
        failNote: "Plain rewrites fail Pick (23.41)",
        deltaSingle: "+1.25 ± 0.21 vs. best feasible single"
      }
    ]
  };

  // 6. Compute Efficiency (Figure 8, Table 2, Table S1a, & rejection_ideal.json)
  const COMPUTE_SETS = {
    nokl150: {
      maxVal: 5.0,
      kpis: [
        { cls: "mosaic", l: "MOSAIC (1×)", v: "4.49", s: "30.7s · acc 93.7%" },
        { cls: "tuned", l: "Best-of-64 (8×)", v: "3.66", s: "236.7s · acc 95.9%" },
        { cls: "teal", l: "Gain over 8× BoN", v: "+0.83", s: "7.7× faster wall-clock" }
      ],
      rows: [
        { label: "Tuned model", cost: "1×", cov: 2.93, sub: "29.6s · acc 95.2%", color: "var(--tuned)" },
        { label: "Best-of-16 novelty", cost: "2×", cov: 3.22, sub: "59.2s · acc 95.7%", color: "var(--base)" },
        { label: "Best-of-32 novelty", cost: "4×", cov: 3.45, sub: "118.4s · acc 95.8%", color: "var(--base)" },
        { label: "Best-of-64 novelty", cost: "8×", cov: 3.66, sub: "236.7s · acc 95.9%", color: "var(--base)" },
        { label: "Plain rewrites", cost: "1×", cov: 4.15, sub: "30.7s · acc 93.1% (66% debt)", color: "var(--rew)" },
        { label: "MOSAIC (ours)", cost: "1×", cov: 4.49, sub: "30.7s · acc 93.7%", color: "var(--mosaic)", highlight: true }
      ]
    },
    nokl124: {
      maxVal: 5.2,
      kpis: [
        { cls: "mosaic", l: "MOSAIC (1.00×)", v: "4.83", s: "97% of ideal · 93% debt repaid" },
        { cls: "teal", l: "Rejection ideal (1.70×)", v: "4.96", s: "50.3s · requires verifier" },
        { cls: "tuned", l: "Tuned model (1.00×)", v: "3.01", s: "1.95 modes of variety debt" }
      ],
      rows: [
        { label: "Tuned model", cost: "1.00×", cov: 3.01, sub: "29.6s · 0% debt repaid", color: "var(--tuned)" },
        { label: "MOSAIC (ours)", cost: "1.00×", cov: 4.83, sub: "30.7s · 97% of ideal at 59% calls", color: "var(--mosaic)", highlight: true },
        { label: "Rejection-sampling ideal", cost: "1.70×", cov: 4.96, sub: "50.3s · oracle base + verifier", color: "var(--teal)" }
      ]
    },
    kl150: {
      maxVal: 5.2,
      kpis: [
        { cls: "mosaic", l: "MOSAIC (1×)", v: "4.79", s: "30.7s · acc 90.3%" },
        { cls: "tuned", l: "Best-of-64 (8×)", v: "4.84", s: "236.7s · needs 8× to match" },
        { cls: "teal", l: "Tuned baseline (1×)", v: "3.87", s: "29.6s · +24% gain with MOSAIC" }
      ],
      rows: [
        { label: "Tuned model (KL)", cost: "1×", cov: 3.87, sub: "29.6s · acc 92.2%", color: "var(--tuned)" },
        { label: "Best-of-16 novelty", cost: "2×", cov: 4.31, sub: "59.2s · acc 93.2%", color: "var(--base)" },
        { label: "Best-of-32 novelty", cost: "4×", cov: 4.60, sub: "118.4s · acc 93.6%", color: "var(--base)" },
        { label: "MOSAIC (ours)", cost: "1×", cov: 4.79, sub: "30.7s · acc 90.3%", color: "var(--mosaic)", highlight: true },
        { label: "Best-of-64 novelty", cost: "8×", cov: 4.84, sub: "236.7s · acc 93.9% (7.7× slower)", color: "var(--base)" }
      ]
    }
  };

  /* =====================================================================
     CHART 1: 12-Model Audit Explorer
     ===================================================================== */
  let auditFilter = "all";
  let auditMetric = "cov8";

  const renderAudit = () => {
    const rowsEl = $("#auditRows");
    const kpiEl = $("#auditKpis");
    const axisMid = $("#auditAxisMid");
    if (!rowsEl || !kpiEl) return;

    const list = AUDIT_MODELS.filter((m) => auditFilter === "all" || m.cat === auditFilter);

    const getVals = (m) => {
      if (auditMetric === "cov8") {
        const d = +(m.cov8T - m.cov8B).toFixed(2);
        return { base: m.cov8B, tuned: m.cov8T, delta: d, unit: "", fmtB: m.cov8B.toFixed(2), fmtT: m.cov8T.toFixed(2), sig: m.cov8Sig, uncorr: m.cov8Uncorr };
      }
      if (auditMetric === "cov16") {
        const d = +(m.cov16T - m.cov16B).toFixed(2);
        return { base: m.cov16B, tuned: m.cov16T, delta: d, unit: "", fmtB: m.cov16B.toFixed(2), fmtT: m.cov16T.toFixed(2), sig: m.cov16Sig, uncorr: false };
      }
      const d = +(m.pass8T - m.pass8B).toFixed(1);
      return { base: m.pass8B, tuned: m.pass8T, delta: d, unit: " pp", fmtB: `${m.pass8B.toFixed(1)}%`, fmtT: `${m.pass8T.toFixed(1)}%`, sig: m.pass8Sig, uncorr: m.pass8Uncorr };
    };

    const sorted = [...list].sort((a, b) => getVals(a).delta - getVals(b).delta);

    // Axis scale
    const maxNeg = auditMetric === "pass8" ? 12 : (auditMetric === "cov16" ? 1.8 : 1.0);
    const maxPos = auditMetric === "pass8" ? 60 : (auditMetric === "cov16" ? 4.0 : 2.6);
    const totalSpan = maxNeg + maxPos;
    const zeroPct = (maxNeg / totalSpan) * 100;

    if (axisMid) {
      axisMid.textContent = auditMetric === "pass8"
        ? "Δ pass@8 vs. base (pp)  ·  ← loss | gain →"
        : `Δ ${auditMetric === "cov8" ? "Cov₈" : "Cov₁₆"} vs. base (distinct correct modes)  ·  ← loss | gain →`;
    }

    // KPI ribbon
    const losses = sorted.filter((m) => getVals(m).delta < 0).length;
    const holmLosses = sorted.filter((m) => getVals(m).sig && getVals(m).delta < 0).length;
    const avgDelta = sorted.reduce((acc, m) => acc + getVals(m).delta, 0) / sorted.length;
    const minItem = sorted[0];
    const minV = getVals(minItem);

    const sigLabel = auditMetric === "pass8"
      ? "0/12 after Holm"
      : (auditMetric === "cov8" ? "Holm-significant (p < 0.05)" : "95% bootstrap CI < 0");
    kpiEl.innerHTML = `
      <div class="kpi ${losses > 0 ? "tuned" : "teal"}">
        <div class="kl">Models losing vs. base</div>
        <div class="kv">${losses} / ${sorted.length}</div>
        <div class="ks">${holmLosses} ${sigLabel}</div>
      </div>
      <div class="kpi ${minV.delta < 0 ? "tuned" : "mosaic"}">
        <div class="kl">Worst shift</div>
        <div class="kv">${minV.delta >= 0 ? "+" : ""}${minV.delta.toFixed(auditMetric === "pass8" ? 1 : 2)}${minV.unit}</div>
        <div class="ks">${minItem.name.split(" · ")[0]} (${minItem.reward})</div>
      </div>
      <div class="kpi">
        <div class="kl">Mean Δ (${auditFilter === "all" ? "all 12" : auditFilter})</div>
        <div class="kv">${avgDelta >= 0 ? "+" : ""}${avgDelta.toFixed(auditMetric === "pass8" ? 1 : 2)}${auditMetric === "pass8" ? " pp" : ""}</div>
        <div class="ks">${auditMetric === "pass8" ? "Pass@8 hides mode collapse" : "Distinct correct modes"}</div>
      </div>
      <div class="kpi mosaic">
        <div class="kl">Audit headline</div>
        <div class="kv">0/12 vs. 6/12</div>
        <div class="ks">0 lose pass@8 (Holm) · 6 lose Cov_k (k≤16)</div>
      </div>
    `;

    rowsEl.innerHTML = sorted.map((m) => {
      const v = getVals(m);
      const isLoss = v.delta < 0;
      const barPct = Math.min(isLoss ? zeroPct : 100 - zeroPct, (Math.abs(v.delta) / totalSpan) * 100);
      const leftPct = isLoss ? zeroPct - barPct : zeroPct;
      const cls = isLoss ? "loss" : (v.delta > 0.01 ? "gain" : "flat");
      const sign = v.delta > 0 ? "+" : "";
      const fmtDelta = `${sign}${v.delta.toFixed(auditMetric === "pass8" ? 1 : 2)}${v.unit}`;
      const star = v.sig && isLoss ? "*" : "";

      return `
        <div class="audit-row" tabindex="0"
          data-tip="${encodeURIComponent(
            `<strong>${m.name} (${m.reward})</strong>` +
            `<span class='t-sub'>Accuracy: ${m.accB.toFixed(1)}% → ${m.accT.toFixed(1)}%</span>` +
            `<span class='t-sub'>Cov₈: ${m.cov8B.toFixed(2)} → ${m.cov8T.toFixed(2)} (${(m.cov8T - m.cov8B) >= 0 ? "+" : ""}${(m.cov8T - m.cov8B).toFixed(2)})</span>` +
            `<span class='t-sub'>Cov₁₆: ${m.cov16B.toFixed(2)} → ${m.cov16T.toFixed(2)} (${(m.cov16T - m.cov16B) >= 0 ? "+" : ""}${(m.cov16T - m.cov16B).toFixed(2)} ± ${m.cov16SE.toFixed(2)})</span>` +
            `<span class='t-sub'>pass@8: ${m.pass8B.toFixed(1)}% → ${m.pass8T.toFixed(1)}% · Debt@8: ${m.debt8}</span>` +
            (m.collapseK ? `<span class='t-sub'>Significant collapse onset: k ≥ ${m.collapseK}</span>` : "")
          )}">
          <div class="audit-meta">
            <div class="audit-name"><span class="cat-dot ${m.cat}"></span>${m.name}</div>
            <div class="audit-sub">${m.reward} · Acc ${m.accB.toFixed(1)}% → ${m.accT.toFixed(1)}%</div>
          </div>
          <div class="audit-bar-track">
            <div class="audit-zero" style="left:${zeroPct.toFixed(2)}%"></div>
            <div class="audit-bar ${cls}" style="left:${leftPct.toFixed(2)}%;width:${Math.max(0.8, barPct).toFixed(2)}%"></div>
          </div>
          <div class="audit-val">
            <span class="delta ${cls}">${fmtDelta}${star}</span>
            <span class="pair">${v.fmtB} → ${v.fmtT}</span>
          </div>
        </div>
      `;
    }).join("");

    $$(".audit-row", rowsEl).forEach((row) => {
      const html = decodeURIComponent(row.dataset.tip || "");
      row.addEventListener("mousemove", (e) => showTip(html, e.clientX, e.clientY));
      row.addEventListener("mouseleave", hideTip);
      row.addEventListener("focus", () => {
        const r = row.getBoundingClientRect();
        showTip(html, r.left + r.width * 0.5, r.top);
      });
      row.addEventListener("blur", hideTip);
    });
  };

  $$("#auditFilter .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      auditFilter = btn.dataset.filter;
      $$("#auditFilter .pill").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderAudit();
    });
  });
  $$("#auditMetric .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      auditMetric = btn.dataset.metric;
      $$("#auditMetric .pill").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderAudit();
    });
  });
  renderAudit();

  /* =====================================================================
     BEAT 1.2: Causal Prompt-Order Swap (tab_swap27.tex)
     ===================================================================== */
  let swapMode = "both";

  const renderSwap = () => {
    const grid = $("#swapGrid");
    if (!grid) return;
    grid.innerHTML = SWAP_DATA.map((d) => {
      const showOrig = swapMode === "both" || swapMode === "orig";
      const showSwap = swapMode === "both" || swapMode === "swap";
      const cOrig = d.isTuned ? "var(--tuned)" : "var(--base)";
      const cSwap = d.isTuned ? "var(--mosaic)" : "var(--base)";
      return `
        <div class="swap-card">
          <div class="swap-card-top">
            <span class="swap-card-title">${d.model} · ${d.variant}</span>
            <span class="swap-card-tag ${d.isTuned ? "tuned" : "base"}">${d.isTuned ? "Reward-tuned" : "Base"}</span>
          </div>
          ${showOrig ? `
            <div class="swap-bar-row">
              <span>“A and B”</span>
              <div class="swap-track"><div class="swap-fill" style="width:${d.orig}%;background:${cOrig}"></div></div>
              <span style="text-align:right;font-variant-numeric:tabular-nums;font-weight:600;color:var(--ink)">${d.orig.toFixed(1)}%</span>
            </div>
          ` : ""}
          ${showSwap ? `
            <div class="swap-bar-row">
              <span>“B and A”</span>
              <div class="swap-track"><div class="swap-fill" style="width:${d.swap}%;background:${cSwap};opacity:${d.isTuned ? 0.85 : 0.6}"></div></div>
              <span style="text-align:right;font-variant-numeric:tabular-nums;font-weight:600;color:var(--ink)">${d.swap.toFixed(1)}%</span>
            </div>
          ` : ""}
          <div class="swap-foot">
            <span style="color:var(--muted)">Δx centroid shift: <strong>${d.dx}</strong></span>
            <span class="swap-flip ${d.isTuned ? "tuned" : "base"}">Flip ${d.flip.toFixed(1)}% <span style="font-weight:400;opacity:0.75">${d.ci}</span></span>
          </div>
        </div>
      `;
    }).join("");
  };

  $$("#swapView .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      swapMode = btn.dataset.mode;
      $$("#swapView .pill").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderSwap();
    });
  });
  renderSwap();

  /* =====================================================================
     CHART 2: LoRA Dose-Response & 6-Model Debt Repayment
     ===================================================================== */
  let doseModel = "nokl";
  let alphaIdx = 4;

  const renderDoseAlpha = () => {
    const svgBox = $("#doseSvgBox");
    const metricsEl = $("#doseMetrics");
    const calloutEl = $("#doseCallout");
    const readout = $("#alphaReadout");
    if (!svgBox || !metricsEl) return;

    const cfg = DOSE_CURVES[doseModel];
    const pts = cfg.pts;
    const cur = pts[alphaIdx];

    if (readout) readout.textContent = `α = ${cur.a.toFixed(2)}`;

    const W = 520, H = 310;
    const pad = { l: 52, r: 22, t: 24, b: 44 };
    const xMin = doseModel === "pick" ? 82 : 60;
    const xMax = doseModel === "pick" ? 90 : 100;
    const yMin = 2.6;
    const yMax = 4.85;

    const sx = (v) => pad.l + ((v - xMin) / (xMax - xMin)) * (W - pad.l - pad.r);
    const sy = (v) => pad.t + ((yMax - v) / (yMax - yMin)) * (H - pad.t - pad.b);

    const idealPath = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.acc).toFixed(1)},${sy(p.ideal).toFixed(1)}`).join(" ");
    const actualPath = pts.map((p, i) => `${i ? "L" : "M"}${sx(p.acc).toFixed(1)},${sy(p.cov).toFixed(1)}`).join(" ");

    // Shaded debt polygon between ideal and actual
    const polyPts = [
      ...pts.map((p) => `${sx(p.acc).toFixed(1)},${sy(p.ideal).toFixed(1)}`),
      ...[...pts].reverse().map((p) => `${sx(p.acc).toFixed(1)},${sy(p.cov).toFixed(1)}`)
    ].join(" ");

    const xTicks = doseModel === "pick" ? [82, 84, 86, 88, 90] : [60, 70, 80, 90, 100];
    const yTicks = [3.0, 3.5, 4.0, 4.5];

    const curX = sx(cur.acc);
    const curY = sy(cur.cov);
    const idealY = sy(cur.ideal);

    svgBox.innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="LoRA dose-response curve for ${cfg.label}">
        ${yTicks.map((y) => `
          <line x1="${pad.l}" y1="${sy(y).toFixed(1)}" x2="${W - pad.r}" y2="${sy(y).toFixed(1)}" stroke="var(--rule)" stroke-width="1" />
          <text x="${pad.l - 8}" y="${(sy(y) + 4).toFixed(1)}" text-anchor="end" font-family="Inter,sans-serif" font-size="11" fill="var(--muted)">${y.toFixed(1)}</text>
        `).join("")}
        ${xTicks.map((x) => `
          <line x1="${sx(x).toFixed(1)}" y1="${pad.t}" x2="${sx(x).toFixed(1)}" y2="${H - pad.b}" stroke="var(--rule)" stroke-width="1" stroke-dasharray="2 3" opacity="0.65" />
          <text x="${sx(x).toFixed(1)}" y="${H - pad.b + 17}" text-anchor="middle" font-family="Inter,sans-serif" font-size="11" fill="var(--muted)">${x}%</text>
        `).join("")}

        <!-- Axis titles -->
        <text x="${(pad.l + W - pad.r) / 2}" y="${H - 6}" text-anchor="middle" font-family="Inter,sans-serif" font-size="11.5" font-weight="600" fill="var(--ink-2)">Accuracy (%)</text>
        <text x="15" y="${(pad.t + H - pad.b) / 2}" text-anchor="middle" font-family="Inter,sans-serif" font-size="11.5" font-weight="600" fill="var(--ink-2)" transform="rotate(-90 15 ${(pad.t + H - pad.b) / 2})">Distinct correct modes (Cov₈)</text>

        <!-- Shaded variety debt area -->
        <polygon points="${polyPts}" fill="var(--tuned)" opacity="0.11" />

        <!-- Ideal curve -->
        <path d="${idealPath}" fill="none" stroke="var(--teal)" stroke-width="2.2" stroke-dasharray="6 4" />
        <!-- Actual tuned curve -->
        <path d="${actualPath}" fill="none" stroke="var(--tuned)" stroke-width="2.6" />

        <!-- Active vertical debt bracket -->
        ${cur.debt > 0.01 ? `
          <line x1="${curX.toFixed(1)}" y1="${idealY.toFixed(1)}" x2="${curX.toFixed(1)}" y2="${curY.toFixed(1)}" stroke="var(--tuned)" stroke-width="2.2" stroke-dasharray="3 2" />
          <rect x="${Math.min(W - pad.r - 92, curX + 8).toFixed(1)}" y="${((idealY + curY) / 2 - 11).toFixed(1)}" width="86" height="22" rx="5" fill="var(--card)" stroke="var(--tuned)" stroke-width="1" />
          <text x="${Math.min(W - pad.r - 49, curX + 51).toFixed(1)}" y="${((idealY + curY) / 2 + 4).toFixed(1)}" text-anchor="middle" font-family="Inter,sans-serif" font-size="10.5" font-weight="700" fill="var(--tuned)">debt ${cur.debt.toFixed(2)} (${cur.pct.toFixed(0)}%)</text>
        ` : ""}

        <!-- Points along actual & ideal curves -->
        ${pts.map((p, idx) => `
          <circle cx="${sx(p.acc).toFixed(1)}" cy="${sy(p.ideal).toFixed(1)}" r="${idx === alphaIdx ? 5.5 : 3.5}" fill="var(--card)" stroke="var(--teal)" stroke-width="2" />
          <circle cx="${sx(p.acc).toFixed(1)}" cy="${sy(p.cov).toFixed(1)}" r="${idx === alphaIdx ? 6.5 : 4}" fill="${idx === alphaIdx ? "var(--tuned)" : "var(--card)"}" stroke="var(--tuned)" stroke-width="2.2" style="cursor:pointer" data-aidx="${idx}" />
          <text x="${sx(p.acc).toFixed(1)}" y="${(sy(p.cov) + (idx === 0 ? 17 : 18)).toFixed(1)}" text-anchor="middle" font-family="Inter,sans-serif" font-size="10" font-weight="${idx === alphaIdx ? "700" : "500"}" fill="${idx === alphaIdx ? "var(--tuned)" : "var(--muted)"}">α=${p.a}</text>
        `).join("")}

        <!-- Legend top-left inside plot -->
        <line x1="${pad.l + 10}" y1="${pad.t + 10}" x2="${pad.l + 30}" y2="${pad.t + 10}" stroke="var(--teal)" stroke-width="2.2" stroke-dasharray="5 3" />
        <text x="${pad.l + 36}" y="${pad.t + 14}" font-family="Inter,sans-serif" font-size="10.5" fill="var(--ink-2)">Zero-debt ideal</text>
        <line x1="${pad.l + 10}" y1="${pad.t + 27}" x2="${pad.l + 30}" y2="${pad.t + 27}" stroke="var(--tuned)" stroke-width="2.5" />
        <text x="${pad.l + 36}" y="${pad.t + 31}" font-family="Inter,sans-serif" font-size="10.5" fill="var(--ink-2)">Tuned LoRA sweep</text>
      </svg>
    `;

    $$("[data-aidx]", svgBox).forEach((dot) => {
      dot.addEventListener("click", () => {
        alphaIdx = Number(dot.dataset.aidx);
        const slider = $("#alphaSlider");
        if (slider) slider.value = String(alphaIdx);
        renderDoseAlpha();
      });
    });

    metricsEl.innerHTML = `
      <div class="dm-box">
        <div class="l">Accuracy</div>
        <div class="v">${cur.acc.toFixed(1)}%</div>
        <div class="s">at α = ${cur.a.toFixed(2)}</div>
      </div>
      <div class="dm-box">
        <div class="l">Actual Cov₈</div>
        <div class="v">${cur.cov.toFixed(2)}</div>
        <div class="s">distinct correct</div>
      </div>
      <div class="dm-box ideal">
        <div class="l">Zero-Debt Ideal</div>
        <div class="v">${cur.ideal.toFixed(2)}</div>
        <div class="s">matched accuracy</div>
      </div>
      <div class="dm-box debt">
        <div class="l">Variety Debt</div>
        <div class="v">${cur.debt.toFixed(2)}${cur.se > 0 ? ` ± ${cur.se.toFixed(2)}` : ""}</div>
        <div class="s">${cur.pct.toFixed(1)}% of ideal lost</div>
      </div>
    `;
    if (calloutEl) calloutEl.textContent = cfg.note;
  };

  const renderDebtRepaid = () => {
    const el = $("#debtList");
    if (!el) return;
    const scaleMax = 5.8;
    el.innerHTML = DEBT_REPAID.map((d) => {
      const tunedW = (d.tuned / scaleMax) * 100;
      const mosaicEnd = Math.min(scaleMax, d.mosaicCov);
      const gainW = Math.max(0, ((mosaicEnd - d.tuned) / scaleMax) * 100);
      const idealPos = (d.ideal / scaleMax) * 100;
      return `
        <div class="debt-item">
          <div class="debt-top">
            <span class="debt-name">${d.model} <span style="font-weight:400;color:var(--muted);font-size:0.76rem">· ${d.evalType}</span></span>
            <span class="debt-badge">Debt ${d.debt} (${d.debtPct})</span>
          </div>
          <div class="debt-bar-wrap" aria-label="Tuned ${d.tuned}, Ideal ${d.ideal}, MOSAIC repays ${d.mosaicPct}">
            <div class="debt-tuned-seg" style="width:${tunedW.toFixed(1)}%"></div>
            <div class="debt-repaid-seg" style="left:${tunedW.toFixed(1)}%;width:${gainW.toFixed(1)}%"></div>
            <div class="debt-ideal-mark" style="left:${idealPos.toFixed(1)}%" title="Zero-debt ideal: ${d.ideal.toFixed(2)}"></div>
          </div>
          <div class="debt-subrow">
            <span>Tuned: ${d.tuned.toFixed(2)} · Ideal: ${d.ideal.toFixed(2)} · MOSAIC: ${d.mosaicCov.toFixed(2)}</span>
            <span>Repaid — <strong>MOSAIC: ${d.mosaicPct}</strong> · Best single: ${d.bestSingle} · Plain rewr.: ${d.plainRew} · Naive mix: ${d.naiveMix}</span>
          </div>
        </div>
      `;
    }).join("");
  };

  $("#alphaSlider")?.addEventListener("input", (e) => {
    alphaIdx = Number(e.target.value);
    renderDoseAlpha();
  });
  $$("#doseModelPills .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      doseModel = btn.dataset.model;
      $$("#doseModelPills .pill").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderDoseAlpha();
    });
  });
  $$("#doseMode .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      const mode = btn.dataset.mode;
      $$("#doseMode .pill").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      $("#doseAlphaView").hidden = mode !== "alpha";
      $("#doseRepaidView").hidden = mode !== "repaid";
      if (mode === "repaid") renderDebtRepaid();
      else renderDoseAlpha();
    });
  });
  renderDoseAlpha();
  renderDebtRepaid();

  /* =====================================================================
     CHART 3: 6-Model Calibration & Preference-Retention Explorer
     ===================================================================== */
  let calibRegime = "acc";
  let prefThresh = "75";

  const renderCalib = () => {
    const grid = $("#calibGrid");
    const legend = $("#calibLegend");
    const threshBox = $("#prefThresh");
    const cap = $("#calibCaption");
    if (!grid || !legend) return;

    if (calibRegime === "acc") {
      if (threshBox) threshBox.hidden = true;
      grid.classList.remove("three-col");
      legend.innerHTML = `
        <span class="legend-item"><span class="swatch sq" style="background:var(--tuned)"></span>Tuned model</span>
        <span class="legend-item"><span class="swatch sq" style="background:var(--base)"></span>Best single reference</span>
        <span class="legend-item"><span class="swatch sq" style="background:var(--mosaic)"></span>MOSAIC (1× compute)</span>
      `;
      const scaleMax = 5.8;
      grid.innerHTML = CALIB_ACC.map((d) => `
        <div class="calib-card">
          <div class="calib-head">
            <span class="calib-title">${d.model}</span>
            <span class="calib-pick">${d.pick}</span>
          </div>
          <div class="calib-bars">
            <div class="cb-row">
              <span class="cb-lbl">Tuned</span>
              <div class="cb-track"><div class="cb-fill tuned" style="width:${((d.tuned / scaleMax) * 100).toFixed(1)}%"></div></div>
              <span class="cb-num">${d.tuned.toFixed(2)}</span>
            </div>
            <div class="cb-row">
              <span class="cb-lbl">Best ref.</span>
              <div class="cb-track"><div class="cb-fill single" style="width:${((d.bestRef / scaleMax) * 100).toFixed(1)}%"></div></div>
              <span class="cb-num">${d.bestRef.toFixed(2)}</span>
            </div>
            <div class="cb-row">
              <span class="cb-lbl mosaic">MOSAIC</span>
              <div class="cb-track"><div class="cb-fill mosaic" style="width:${((d.mosaic / scaleMax) * 100).toFixed(1)}%"></div></div>
              <span class="cb-num" style="color:var(--mosaic)">${d.mosaic.toFixed(2)}</span>
            </div>
          </div>
          <div class="calib-foot">
            <span class="calib-gain">${d.gain} vs. tuned · Δref ${d.dRef}</span>
            <span>Acc ${d.acc} · compact8: ${d.compact}</span>
          </div>
        </div>
      `).join("");
      if (cap) {
        cap.innerHTML = "<strong>Table 4 &amp; Table S1c data (verbatim).</strong> Held-out Cov₈ over 50 prompt halvings at 1× compute across all 6 models. <code>compact8</code> (7–8 candidate settings) matches every exact modal choice within ±0.02 Cov₈ at 1.9–3.0× lower one-time calibration cost.";
      }
    } else {
      if (threshBox) threshBox.hidden = false;
      grid.classList.add("three-col");
      legend.innerHTML = `
        <span class="legend-item"><span class="swatch sq" style="background:var(--tuned)"></span>Tuned model</span>
        <span class="legend-item"><span class="swatch sq" style="background:var(--base)"></span>Best feasible single</span>
        <span class="legend-item"><span class="swatch sq" style="background:var(--rew)"></span>Plain rewrites (infeasible — fails preference)</span>
        <span class="legend-item"><span class="swatch sq" style="background:var(--mosaic)"></span>MOSAIC multi-setting mix (feasible)</span>
      `;
      const items = CALIB_PREF[prefThresh];
      const scaleMax = 5.8;
      grid.innerHTML = items.map((d) => `
        <div class="calib-card">
          <div class="calib-head">
            <div>
              <span class="calib-title">${d.model}</span>
              <div style="font-size:0.71rem;color:var(--muted);margin-top:2px">${d.constraint}</div>
            </div>
            <span class="calib-pick">${d.pick}</span>
          </div>
          <div class="calib-bars">
            <div class="cb-row">
              <span class="cb-lbl">Tuned</span>
              <div class="cb-track"><div class="cb-fill tuned" style="width:${((d.tuned / scaleMax) * 100).toFixed(1)}%"></div></div>
              <span class="cb-num">${d.tuned.toFixed(2)}</span>
            </div>
            <div class="cb-row">
              <span class="cb-lbl">Best feasible</span>
              <div class="cb-track"><div class="cb-fill single" style="width:${((d.single / scaleMax) * 100).toFixed(1)}%"></div></div>
              <span class="cb-num">${d.single.toFixed(2)}</span>
            </div>
            <div class="cb-row">
              <span class="cb-lbl fail">Rewrites (✗)</span>
              <div class="cb-track"><div class="cb-fill fail" style="width:${((d.failRew / scaleMax) * 100).toFixed(1)}%"></div></div>
              <span class="cb-num" style="color:var(--rew)">${d.failRew.toFixed(2)}</span>
            </div>
            <div class="cb-row">
              <span class="cb-lbl mosaic">MOSAIC mix</span>
              <div class="cb-track"><div class="cb-fill mosaic" style="width:${((d.mosaic / scaleMax) * 100).toFixed(1)}%"></div></div>
              <span class="cb-num" style="color:var(--mosaic)">${d.mosaic.toFixed(2)}</span>
            </div>
          </div>
          <div class="calib-foot">
            <span class="calib-gain">${d.deltaSingle}</span>
            <span>${d.prefNote}</span>
            <span class="calib-fail-note">✗ ${d.failNote}</span>
          </div>
        </div>
      `).join("");
      if (cap) {
        cap.innerHTML = "<strong>Table S6 data (verbatim).</strong> Under joint Soft-TIFA + preference retention, plain prompt rewrites violate the preference floor on all 3 preference-tuned models (hatched bars). MOSAIC’s calibrated multi-setting mixes satisfy both constraints and beat every feasible single setting by up to <strong>+1.25 Cov₈</strong> (FLUX.1-dev PickScore).";
      }
    }
  };

  $$("#calibRegime .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      calibRegime = btn.dataset.regime;
      $$("#calibRegime .pill").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderCalib();
    });
  });
  $$("#prefThresh .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      prefThresh = btn.dataset.thresh;
      $$("#prefThresh .pill").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderCalib();
    });
  });
  renderCalib();

  /* =====================================================================
     BEAT 3.2: 1x Compute vs. 8x Best-of-N
     ===================================================================== */
  let computeKey = "nokl150";

  const renderCompute = () => {
    const kpiEl = $("#computeKpis");
    const barsEl = $("#computeBars");
    if (!kpiEl || !barsEl) return;
    const cfg = COMPUTE_SETS[computeKey];

    kpiEl.innerHTML = cfg.kpis.map((k) => `
      <div class="kpi ${k.cls}">
        <div class="kl">${k.l}</div>
        <div class="kv">${k.v}</div>
        <div class="ks">${k.s}</div>
      </div>
    `).join("");

    barsEl.innerHTML = cfg.rows.map((r) => `
      <div class="comp-row ${r.highlight ? "highlight" : ""}">
        <div class="comp-lbl">${r.label}<span class="comp-cost">${r.cost}</span></div>
        <div class="comp-track"><div class="comp-fill" style="width:${((r.cov / cfg.maxVal) * 100).toFixed(1)}%;background:${r.color}"></div></div>
        <div class="comp-val">${r.cov.toFixed(2)}<small>${r.sub}</small></div>
      </div>
    `).join("");
  };

  $$("#computeSet .pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      computeKey = btn.dataset.set;
      $$("#computeSet .pill").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      renderCompute();
    });
  });
  renderCompute();

  /* =====================================================================
     CHAPTER 4: Accessible Qualitative Gallery Tabs + Native <dialog> Lightbox
     ===================================================================== */
  const galleryTabs = $$("#galleryTabs [role='tab']");
  const activateTab = (tab) => {
    galleryTabs.forEach((t) => {
      const sel = t === tab;
      t.setAttribute("aria-selected", String(sel));
      t.tabIndex = sel ? 0 : -1;
      const panel = $(`#${t.getAttribute("aria-controls")}`);
      panel?.classList.toggle("active", sel);
    });
  };
  galleryTabs.forEach((tab, idx) => {
    tab.tabIndex = idx === 0 ? 0 : -1;
    tab.addEventListener("click", () => activateTab(tab));
    tab.addEventListener("keydown", (e) => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        e.preventDefault();
        const next = galleryTabs[(idx + (e.key === "ArrowRight" ? 1 : -1) + galleryTabs.length) % galleryTabs.length];
        activateTab(next);
        next.focus();
      }
    });
  });

  // Native <dialog> Lightbox
  const lightbox = $("#lightbox");
  const lbImg = $("#lbImg");
  const lbTitle = $("#lbTitle");
  const lbClose = $("#lbClose");

  const openLightbox = (src, title) => {
    if (!lightbox || !lbImg) return;
    lbImg.src = src;
    lbImg.alt = title || "Zoomed figure";
    if (lbTitle) lbTitle.textContent = title || "Figure";
    lightbox.showModal();
  };

  $$("[data-zoom-src]").forEach((el) => {
    el.addEventListener("click", () => openLightbox(el.dataset.zoomSrc, el.dataset.zoomTitle));
  });
  lbClose?.addEventListener("click", () => lightbox?.close());
  lightbox?.addEventListener("click", (e) => {
    if (e.target === lightbox) lightbox.close();
  });

  /* =====================================================================
     Scroll-spy TOC, scroll reveal, and BibTeX Copy
     ===================================================================== */
  const tocLinks = $$("#toc a");
  const sections = tocLinks.map((a) => $(a.getAttribute("href"))).filter(Boolean);
  if ("IntersectionObserver" in window && sections.length) {
    const spy = new IntersectionObserver((entries) => {
      entries.forEach((en) => {
        if (en.isIntersecting) {
          tocLinks.forEach((a) => a.classList.toggle("on", a.getAttribute("href") === `#${en.target.id}`));
        }
      });
    }, { rootMargin: "-25% 0px -60% 0px" });
    sections.forEach((s) => spy.observe(s));
  }

  const reveals = $$(".reveal");
  if ("IntersectionObserver" in window && reveals.length) {
    const revObs = new IntersectionObserver((entries, obs) => {
      entries.forEach((en) => {
        if (en.isIntersecting) {
          en.target.classList.add("in");
          obs.unobserve(en.target);
        }
      });
    }, { threshold: 0.06 });
    reveals.forEach((el) => revObs.observe(el));
  } else {
    reveals.forEach((el) => el.classList.add("in"));
  }

  const copyBtn = $("#copyBtn");
  copyBtn?.addEventListener("click", async () => {
    const text = $("#bibCode")?.textContent || "";
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.textContent = "Copied!";
      setTimeout(() => { copyBtn.textContent = "Copy"; }, 1800);
    } catch (_) {
      copyBtn.textContent = "Select & Copy";
      setTimeout(() => { copyBtn.textContent = "Copy"; }, 1800);
    }
  });
})();

"""
================================================================================
ACADEMIC SMALL LANGUAGE MODEL — INTERACTIVE WEB UI & SERVER (slm_ui.py)
================================================================================
Overview:
    Provides an interactive browser-based User Interface to observe the
    step-by-step autoregressive generation of next tokens in the 128-token
    Academic Small Language Model (`MicroGPT-128V-16D`, 6,888 known parameters).

Features:
    1. Exports a self-contained HTML dashboard (`slm_ui.html`) that embeds the
       exact 6,888 parameters from `parameters.json` and runs the 8-stage
       Transformer forward pass directly in the browser (works offline via
       `file://` or via the local HTTP server).
    2. Starts a lightweight local HTTP server (`http://127.0.0.1:8765`) backed
       by `AcademicSmallLanguageModel` in `slm_inference.py`, exposing `/api/step`
       for live NumPy-backed forward-pass verification.

Usage:
    # Generate slm_ui.html and launch the local web server on port 8765:
    python3 slm_ui.py

    # Only generate/refresh the standalone slm_ui.html file without starting server:
    python3 slm_ui.py --export-only
================================================================================
"""

from __future__ import annotations
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse
import webbrowser

from parameter_source import (
    EMBEDDING_DIMENSION_MEANINGS,
    FFN_RULE_SPECS,
    VOCABULARY,
    VOCABULARY_CATEGORIES,
)
from slm_inference import AcademicSmallLanguageModel


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>MicroGPT-128V-16D — Step-by-Step Next-Token Generation Observer</title>
  <style>
    :root {
      --bg: #0f172a;
      --panel: #1e293b;
      --panel-alt: #172033;
      --border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --primary: #38bdf8;
      --primary-dark: #0284c7;
      --accent: #a78bfa;
      --success: #34d399;
      --warning: #fbbf24;
      --danger: #f87171;
      --font-mono: "JetBrains Mono", "Fira Code", "SFMono-Regular", Consolas, monospace;
      --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: var(--font-sans);
      font-size: 13px;
      line-height: 1.45;
    }
    header {
      background: linear-gradient(90deg, #0f172a 0%, #1e293b 100%);
      border-bottom: 1px solid var(--border);
      padding: 14px 22px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .title-group h1 {
      margin: 0;
      font-size: 18px;
      font-weight: 700;
      color: var(--text);
      letter-spacing: -0.01em;
    }
    .title-group p {
      margin: 2px 0 0;
      color: var(--muted);
      font-size: 12px;
    }
    .badge-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .badge {
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 4px 8px;
      border-radius: 6px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      color: var(--primary);
    }
    main {
      max-width: 1480px;
      margin: 0 auto;
      padding: 16px 22px 32px;
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }
    .card-header {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      margin-bottom: 10px;
      padding-bottom: 8px;
      border-bottom: 1px solid var(--border);
    }
    .card-title {
      font-size: 13.5px;
      font-weight: 700;
      color: var(--text);
      display: flex;
      align-items: center;
      gap: 8px;
    }
    .card-subtitle {
      font-family: var(--font-mono);
      font-size: 11.5px;
      color: var(--muted);
    }
    .controls-grid {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }
    .control-group {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
    }
    select, input[type="text"], button {
      font-family: var(--font-sans);
      font-size: 12.5px;
      border-radius: 6px;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--text);
      padding: 6px 10px;
    }
    select, input[type="text"] {
      font-family: var(--font-mono);
    }
    button {
      cursor: pointer;
      font-weight: 600;
      transition: all 0.15s ease;
    }
    button:hover:not(:disabled) {
      border-color: var(--primary);
      background: #243249;
    }
    button:disabled {
      opacity: 0.4;
      cursor: not-allowed;
    }
    .btn-primary {
      background: var(--primary-dark);
      border-color: var(--primary);
      color: #fff;
    }
    .btn-primary:hover:not(:disabled) {
      background: #0369a1;
    }
    .token-tape {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      padding: 12px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 8px;
      min-height: 54px;
    }
    .tok-chip {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      padding: 5px 10px;
      border-radius: 6px;
      font-family: var(--font-mono);
      font-size: 12.5px;
      background: #1e293b;
      border: 1px solid var(--border);
      cursor: pointer;
    }
    .tok-chip.generated {
      border-color: var(--primary);
      background: rgba(56, 189, 248, 0.12);
    }
    .tok-chip.active-pos {
      outline: 2px solid var(--accent);
    }
    .tok-chip.next-pred {
      background: rgba(52, 211, 153, 0.16);
      border: 1px dashed var(--success);
      color: var(--success);
      font-weight: 700;
    }
    .tok-pos { color: var(--muted); font-size: 10.5px; }
    .tok-id { color: var(--muted); font-size: 10.5px; }
    .grid-2 {
      display: grid;
      grid-template-columns: 1.1fr 0.9fr;
      gap: 16px;
    }
    @media (max-width: 1100px) {
      .grid-2 { grid-template-columns: 1fr; }
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-family: var(--font-mono);
      font-size: 11.5px;
    }
    th, td {
      padding: 5px 7px;
      border-bottom: 1px solid rgba(51, 65, 85, 0.7);
      text-align: left;
    }
    th {
      color: var(--muted);
      font-weight: 600;
      background: rgba(15, 23, 42, 0.4);
    }
    .num { text-align: right; font-variant-numeric: tabular-nums; }
    .bar-track {
      width: 100%;
      height: 14px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 4px;
      overflow: hidden;
    }
    .bar-fill {
      height: 100%;
      background: var(--primary);
      transition: width 0.2s ease;
    }
    .bar-fill.winner { background: var(--success); }
    .stage-flow {
      display: grid;
      grid-template-columns: repeat(8, 1fr);
      gap: 6px;
    }
    @media (max-width: 1100px) {
      .stage-flow { grid-template-columns: repeat(4, 1fr); }
    }
    .stage-box {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 7px 8px;
      font-size: 11px;
    }
    .stage-box .st-num {
      font-family: var(--font-mono);
      color: var(--primary);
      font-weight: 700;
      font-size: 10.5px;
    }
    .stage-box .st-name {
      font-weight: 600;
      margin: 2px 0;
    }
    .stage-box .st-shape {
      font-family: var(--font-mono);
      color: var(--muted);
      font-size: 10.5px;
    }
    .head-tabs {
      display: flex;
      gap: 6px;
      flex-wrap: wrap;
    }
    .head-tab {
      padding: 4px 9px;
      font-size: 11.5px;
      border-radius: 5px;
    }
    .head-tab.active {
      background: var(--primary-dark);
      border-color: var(--primary);
      color: #fff;
    }
    .vocab-drawer {
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
      max-height: 120px;
      overflow-y: auto;
      padding: 6px;
      background: var(--panel-alt);
      border-radius: 6px;
      border: 1px solid var(--border);
    }
    .vocab-pill {
      font-family: var(--font-mono);
      font-size: 11px;
      padding: 2px 6px;
      border-radius: 4px;
      background: var(--panel);
      border: 1px solid var(--border);
      cursor: pointer;
    }
    .vocab-pill:hover {
      border-color: var(--primary);
      color: var(--primary);
    }
  </style>
</head>
<body>
  <header>
    <div class="title-group">
      <h1>MicroGPT-128V-16D — Step-by-Step Next-Token Generation Observer</h1>
      <p>Inference-Only Decoder Transformer | Known Analytical Parameter Set (6,888 Parameters, |V| = 128 Tokens, d_model = 16, H = 4, d_ff = 40)</p>
    </div>
    <div class="badge-row">
      <span class="badge">|V| = 128 Tokens</span>
      <span class="badge">d_model = 16 (||LN(x)||₂ = 4.0000)</span>
      <span class="badge">H = 4 Heads (d_k = 4)</span>
      <span class="badge">d_ff = 40 Memory Rules</span>
      <span class="badge">Θ = 6,888 Parameters</span>
    </div>
  </header>

  <main>
    <!-- 1. Control Deck -->
    <section class="card">
      <div class="controls-grid">
        <div class="control-group">
          <label for="presetSelect"><strong>Preset Prompt:</strong></label>
          <select id="presetSelect">
            <option value="<BOS>">Physical #1: &lt;BOS&gt; → the cat sat on the mat &lt;EOS&gt;</option>
            <option value="<BOS> a quick">Physical #2: &lt;BOS&gt; a quick → dog ran in the garden &lt;EOS&gt;</option>
            <option value="<BOS> a">AI #1: &lt;BOS&gt; a → small model predicts tokens &lt;EOS&gt;</option>
            <option value="<BOS> the neural">AI #2: &lt;BOS&gt; the neural → transformer encodes vectors &lt;EOS&gt;</option>
            <option value="<BOS> this">AI #3: &lt;BOS&gt; this → algorithm predicts tokens &lt;EOS&gt;</option>
            <option value="<BOS> a smart">Academic #1: &lt;BOS&gt; a smart → student reads books &lt;EOS&gt;</option>
            <option value="<BOS> every">Academic #2: &lt;BOS&gt; every → professor writes papers &lt;EOS&gt;</option>
            <option value="<BOS> the clinical">Medical: &lt;BOS&gt; the clinical → doctor treats patients &lt;EOS&gt;</option>
            <option value="<BOS> a cosmic">Astronomy: &lt;BOS&gt; a cosmic → telescope observes stars &lt;EOS&gt;</option>
          </select>
          <button id="btnReset">⏮ Reset Prompt</button>
          <button id="btnPrev">◀ Prev Step</button>
          <button id="btnNext" class="btn-primary">Step +1: Predict &amp; Append Next Token ▶</button>
          <button id="btnPlay">▶ Auto-Play</button>
        </div>

        <div class="control-group">
          <label>Decode:
            <select id="strategySelect">
              <option value="greedy">Greedy (argmax)</option>
              <option value="sampling">Temperature Sampling</option>
              <option value="top_k">Top-k Sampling (k=4)</option>
            </select>
          </label>
          <label>Temp τ:
            <input id="tempSlider" type="range" min="0.2" max="2.5" step="0.1" value="1.0" style="width:90px;vertical-align:middle;" />
            <span id="tempLabel" style="font-family:var(--font-mono);font-weight:700;">1.0</span>
          </label>
          <label style="cursor:pointer;color:var(--warning);font-weight:600;">
            <input id="ablateHead1" type="checkbox" style="vertical-align:middle;" />
            Ablate Head 1 (Prep Router)
          </label>
        </div>
      </div>

      <!-- Live Autoregressive Token Tape -->
      <div style="margin-top:12px;">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
          <span style="color:var(--muted);font-weight:600;">Live Autoregressive Token String (Click any token in the 128-token drawer below to append manually):</span>
          <span id="stepCounterLabel" style="font-family:var(--font-mono);color:var(--primary);"></span>
        </div>
        <div id="tokenTape" class="token-tape"></div>
      </div>

      <!-- 8-Stage Pipeline Shape Summary -->
      <div id="stageFlow" class="stage-flow" style="margin-top:12px;"></div>
    </section>

    <!-- 2. Middle Grid: Stage 7-8 Next-Token Logits & Stage 4 Causal Self-Attention -->
    <div class="grid-2">
      <!-- Stage 7 & 8: Next-Token Prediction -->
      <section class="card">
        <div class="card-header">
          <div class="card-title">Stage 7 &amp; 8 — Unembedding Logits (W_LM [16, 128]) &amp; Softmax Probabilities</div>
          <div class="card-subtitle">logits = LN_f(h²)[T-1] @ W_LM + b_LM → P(w | w_{&lt;T})</div>
        </div>
        <div id="logitsTableContainer"></div>
      </section>

      <!-- Stage 4: Multi-Head Causal Self-Attention -->
      <section class="card">
        <div class="card-header">
          <div class="card-title">Stage 4 — 4-Head Causal Self-Attention Weights A_h [T, T]</div>
          <div class="head-tabs" id="headTabs"></div>
        </div>
        <div id="headRoleSubtitle" style="color:var(--muted);font-size:12px;margin-bottom:8px;"></div>
        <div id="attentionMatrixContainer" style="overflow-x:auto;"></div>
      </section>
    </div>

    <!-- 3. Bottom Grid: Stage 6 FFN Key-Value Memory & 16D Residual Stream Evolution -->
    <div class="grid-2">
      <!-- Stage 6: Position-Wise FFN Key-Value Memory -->
      <section class="card">
        <div class="card-header">
          <div class="card-title">Stage 6 — FFN Key-Value Memory Rules (W_1 [16, 40], GELU, W_2 [40, 16])</div>
          <div class="card-subtitle">ffn_pre[j] = 24.0 × (cos θ_j − 0.90) &gt; 0 ⇔ cos θ_j &gt; 0.900</div>
        </div>
        <div id="ffnTableContainer"></div>
      </section>

      <!-- Stages 2-7: 16D Residual Stream Evolution -->
      <section class="card">
        <div class="card-header">
          <div class="card-title">Stages 2–7 — 16D Residual Stream Vector Evolution at Last Position (T-1)</div>
          <div class="card-subtitle">d_model = 16 Orthogonal Semantic-Lexical Channels</div>
        </div>
        <div id="residualTableContainer" style="overflow-x:auto;"></div>
      </section>
    </div>

    <!-- 4. Autoregressive Step History & 128-Token Vocabulary Drawer -->
    <div class="grid-2">
      <section class="card">
        <div class="card-header">
          <div class="card-title">Autoregressive Generation History Log (Step-by-Step Appending Trace)</div>
          <div class="card-subtitle">Tracks T → T+1 sequence growth across steps</div>
        </div>
        <div id="historyLogContainer" style="overflow-x:auto;"></div>
      </section>

      <section class="card">
        <div class="card-header">
          <div class="card-title">Complete 128-Token Vocabulary Explorer (Click Token to Append to Context)</div>
          <div class="card-subtitle">8 Syntactic Categories × 5 Semantic Domains</div>
        </div>
        <div id="vocabDrawer" class="vocab-drawer"></div>
      </section>
    </div>
  </main>

  <script>
    const MODEL_DATA = __MODEL_JSON_PAYLOAD__;
    const VOCABULARY = MODEL_DATA.vocabulary;
    const FFN_RULES = MODEL_DATA.ffn_rules;
    const DIM_MEANINGS = MODEL_DATA.dim_meanings;
    const W = MODEL_DATA.weights;

    function layerNormRow(row, gamma, beta, eps = 1e-5) {
      const d = row.length;
      let mean = 0;
      for (let i = 0; i < d; i++) mean += row[i];
      mean /= d;
      let variance = 0;
      for (let i = 0; i < d; i++) variance += (row[i] - mean) ** 2;
      variance /= d;
      const std = Math.sqrt(variance + eps);
      const norm = row.map((v, i) => gamma[i] * ((v - mean) / std) + beta[i]);
      return { norm, mean, variance };
    }

    function matMul(A, B) {
      const r = A.length, k = A[0].length, c = B[0].length;
      const out = Array.from({ length: r }, () => new Array(c).fill(0));
      for (let i = 0; i < r; i++) {
        for (let p = 0; p < k; p++) {
          const a = A[i][p];
          if (a === 0) continue;
          for (let j = 0; j < c; j++) out[i][j] += a * B[p][j];
        }
      }
      return out;
    }

    function softmaxArr(arr) {
      const m = Math.max(...arr);
      const exps = arr.map((v) => Math.exp(v - m));
      const s = exps.reduce((a, b) => a + b, 0);
      return exps.map((v) => v / s);
    }

    function geluScalar(x) {
      return 0.5 * x * (1.0 + Math.tanh(Math.sqrt(2.0 / Math.PI) * (x + 0.044715 * x * x * x)));
    }

    function runForwardPass(tokens, strategy = "greedy", temperature = 1.0, ablateHead1 = false) {
      const ids = tokens.map((t) => VOCABULARY.indexOf(t));
      const T = ids.length;
      const tokEmb = ids.map((id) => [...W.W_E[id]]);
      const posEmb = ids.map((_, pos) => [...W.W_P[pos]]);
      const h0 = tokEmb.map((r, i) => r.map((v, d) => v + posEmb[i][d]));
      const ln1 = h0.map((r) => layerNormRow(r, W.ln1_gamma, W.ln1_beta).norm);

      const Q = matMul(ln1, W.W_Q);
      const K = matMul(ln1, W.W_K);
      const Vm = matMul(ln1, W.W_V);

      const headWeights = [];
      const concat = Array.from({ length: T }, () => new Array(16).fill(0));
      for (let h = 0; h < 4; h++) {
        const cs = h * 4;
        const attnMat = Array.from({ length: T }, () => new Array(T).fill(0));
        for (let i = 0; i < T; i++) {
          const scores = new Array(T).fill(-1e9);
          for (let j = 0; j <= i; j++) {
            let dot = 0;
            for (let d = 0; d < 4; d++) dot += Q[i][cs + d] * K[j][cs + d];
            scores[j] = dot / 2.0;
          }
          const probs = softmaxArr(scores);
          attnMat[i] = probs;
          if (!(ablateHead1 && h === 1)) {
            for (let d = 0; d < 4; d++) {
              let val = 0;
              for (let j = 0; j <= i; j++) val += probs[j] * Vm[j][cs + d];
              concat[i][cs + d] = val;
            }
          }
        }
        headWeights.push(attnMat);
      }

      const attnOut = matMul(concat, W.W_O);
      const h1 = h0.map((r, i) => r.map((v, d) => v + attnOut[i][d]));
      const ln2 = h1.map((r) => layerNormRow(r, W.ln2_gamma, W.ln2_beta).norm);

      const z2Last = ln2[T - 1];
      const ffnPre = new Array(40).fill(0);
      const ffnAct = new Array(40).fill(0);
      for (let j = 0; j < 40; j++) {
        let dot = W.b_1[j];
        for (let d = 0; d < 16; d++) dot += z2Last[d] * W.W_1[d][j];
        ffnPre[j] = dot;
        ffnAct[j] = geluScalar(dot);
      }

      const ffnOutLast = new Array(16).fill(0);
      for (let j = 0; j < 40; j++) {
        if (Math.abs(ffnAct[j]) < 1e-9) continue;
        for (let d = 0; d < 16; d++) ffnOutLast[d] += ffnAct[j] * W.W_2[j][d];
      }
      const h2Last = h1[T - 1].map((v, d) => v + ffnOutLast[d]);
      const lnFLast = layerNormRow(h2Last, W.ln_f_gamma, W.ln_f_beta).norm;

      const rawLogits = new Array(128).fill(0);
      for (let v = 0; v < 128; v++) {
        let dot = W.b_LM[v];
        for (let d = 0; d < 16; d++) dot += lnFLast[d] * W.W_LM[d][v];
        rawLogits[v] = dot;
      }

      let scaledLogits = rawLogits.map((l) => l / temperature);
      if (strategy === "top_k") {
        const sorted = scaledLogits.map((v, i) => [v, i]).sort((a, b) => b[0] - a[0]);
        const keep = new Set(sorted.slice(0, 4).map((x) => x[1]));
        scaledLogits = scaledLogits.map((v, i) => (keep.has(i) ? v : -1e9));
      }
      const probs = softmaxArr(scaledLogits);

      let predictedId = 0;
      if (strategy === "greedy") {
        let best = -1;
        for (let v = 0; v < 128; v++) {
          if (probs[v] > best) { best = probs[v]; predictedId = v; }
        }
      } else {
        const r = Math.random();
        let cum = 0;
        for (let v = 0; v < 128; v++) {
          cum += probs[v];
          if (r <= cum) { predictedId = v; break; }
        }
      }

      let bestNeuron = 0, bestAct = -1e9;
      ffnAct.forEach((v, j) => { if (v > bestAct) { bestAct = v; bestNeuron = j; } });

      return {
        tokens, ids, T,
        tokEmbLast: tokEmb[T - 1],
        posEmbLast: posEmb[T - 1],
        h0Last: h0[T - 1],
        ln1Last: ln1[T - 1],
        headWeights,
        attnOutLast: attnOut[T - 1],
        h1Last: h1[T - 1],
        ln2Last: z2Last,
        ffnPre, ffnAct, ffnOutLast,
        h2Last, lnFLast,
        rawLogits, probs,
        predictedId,
        predictedToken: VOCABULARY[predictedId],
        predictedProb: probs[predictedId],
        bestNeuron, bestAct
      };
    }

    let initialTokens = ["<BOS>"];
    let currentTokens = ["<BOS>"];
    let historyLog = [];
    let selectedHead = 1;
    let autoTimer = null;

    function stopAuto() {
      if (autoTimer) {
        clearInterval(autoTimer);
        autoTimer = null;
        document.getElementById("btnPlay").textContent = "▶ Auto-Play";
      }
    }

    function resetToPrompt(promptStr) {
      stopAuto();
      initialTokens = promptStr.trim().split(/\\s+/);
      currentTokens = [...initialTokens];
      historyLog = [];
      renderDashboard();
    }

    function stepForward() {
      const lastTok = currentTokens[currentTokens.length - 1];
      if (lastTok === "<EOS>" || currentTokens.length >= 12) {
        stopAuto();
        return;
      }
      const strategy = document.getElementById("strategySelect").value;
      const temp = parseFloat(document.getElementById("tempSlider").value);
      const ablate = document.getElementById("ablateHead1").checked;
      const trace = runForwardPass(currentTokens, strategy, temp, ablate);

      historyLog.push({
        step: historyLog.length + 1,
        context: [...currentTokens],
        neuron: trace.bestAct > 0.1 ? `N${String(trace.bestNeuron).padStart(2, "0")}` : "None",
        dim15: trace.attnOutLast[15],
        predictedToken: trace.predictedToken,
        predictedId: trace.predictedId,
        prob: trace.predictedProb
      });
      currentTokens.push(trace.predictedToken);
      if (trace.predictedToken === "<EOS>" || currentTokens.length >= 12) {
        stopAuto();
      }
      renderDashboard();
    }

    function stepBack() {
      stopAuto();
      if (currentTokens.length > initialTokens.length) {
        currentTokens.pop();
        historyLog.pop();
        renderDashboard();
      }
    }

    function esc(s) {
      return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }

    function renderDashboard() {
      const strategy = document.getElementById("strategySelect").value;
      const temp = parseFloat(document.getElementById("tempSlider").value);
      const ablate = document.getElementById("ablateHead1").checked;
      document.getElementById("tempLabel").textContent = temp.toFixed(1);

      const isTerminal = currentTokens[currentTokens.length - 1] === "<EOS>" || currentTokens.length >= 12;
      const trace = runForwardPass(currentTokens, strategy, temp, ablate);

      document.getElementById("btnPrev").disabled = currentTokens.length <= initialTokens.length;
      document.getElementById("btnNext").disabled = isTerminal;
      document.getElementById("stepCounterLabel").textContent =
        `Forward Pass #${historyLog.length + 1} | Current Length T = ${trace.T} / 12`;

      // 1. Token Tape
      const tape = document.getElementById("tokenTape");
      tape.innerHTML = "";
      currentTokens.forEach((tok, idx) => {
        const id = VOCABULARY.indexOf(tok);
        const chip = document.createElement("div");
        chip.className = `tok-chip ${idx >= initialTokens.length ? "generated" : ""} ${idx === trace.T - 1 ? "active-pos" : ""}`;
        chip.innerHTML = `<span class="tok-pos">pos ${idx}</span><strong>${esc(tok)}</strong><span class="tok-id">ID=${id}</span>`;
        tape.appendChild(chip);
      });
      if (!isTerminal) {
        const pred = document.createElement("div");
        pred.className = "tok-chip next-pred";
        pred.innerHTML = `<span>+ Next Prediction →</span><strong>${esc(trace.predictedToken)}</strong><span>(ID=${trace.predictedId} | ${(trace.predictedProb * 100).toFixed(2)}%)</span>`;
        tape.appendChild(pred);
      }

      // 2. 8-Stage Pipeline Boxes
      const stages = [
        ["STAGE 1", "Tokenize", `IDs [${trace.T}]`],
        ["STAGE 2", "W_E + W_P", `h⁽⁰⁾ [${trace.T}, 16]`],
        ["STAGE 3", "LayerNorm 1", `||z⁽¹⁾||₂ = 4.000`],
        ["STAGE 4", "4-Head Attn", `Dim15 = ${trace.attnOutLast[15] >= 0 ? "+" : ""}${trace.attnOutLast[15].toFixed(2)}`],
        ["STAGE 5", "LayerNorm 2", `||z⁽²⁾||₂ = 4.000`],
        ["STAGE 6", "FFN (d_ff=40)", trace.bestAct > 0.1 ? `N${String(trace.bestNeuron).padStart(2, "0")} (+${trace.bestAct.toFixed(2)})` : "No rule > 0.90"],
        ["STAGE 7", "LN_f & W_LM", `Logits [128]`],
        ["STAGE 8", "Softmax/Append", `'${esc(trace.predictedToken)}' (${(trace.predictedProb * 100).toFixed(1)}%)`]
      ];
      document.getElementById("stageFlow").innerHTML = stages.map(([n, title, sh]) => `
        <div class="stage-box">
          <div class="st-num">${n}</div>
          <div class="st-name">${title}</div>
          <div class="st-shape">${sh}</div>
        </div>
      `).join("");

      // 3. Stage 7 & 8 Top-8 Logits Table
      const topCandidates = trace.probs
        .map((p, id) => ({ id, tok: VOCABULARY[id], logit: trace.rawLogits[id], prob: p }))
        .sort((a, b) => b.prob - a.prob)
        .slice(0, 8);

      document.getElementById("logitsTableContainer").innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Rank</th>
              <th>Token (ID)</th>
              <th class="num">Raw Logit</th>
              <th class="num">Logit / τ</th>
              <th style="width:38%;">Probability Bar</th>
              <th class="num">Softmax %</th>
            </tr>
          </thead>
          <tbody>
            ${topCandidates.map((c, idx) => {
              const isWin = c.id === trace.predictedId;
              const pct = (c.prob * 100).toFixed(2);
              return `
                <tr style="${isWin ? "font-weight:700;color:var(--success);" : ""}">
                  <td>#${idx + 1}</td>
                  <td>'${esc(c.tok)}' (${c.id})</td>
                  <td class="num">${c.logit >= 0 ? "+" : ""}${c.logit.toFixed(3)}</td>
                  <td class="num">${(c.logit / temp) >= 0 ? "+" : ""}${(c.logit / temp).toFixed(3)}</td>
                  <td>
                    <div class="bar-track">
                      <div class="bar-fill ${isWin ? "winner" : ""}" style="width:${Math.max(2, c.prob * 100)}%"></div>
                    </div>
                  </td>
                  <td class="num">${pct}%</td>
                </tr>
              `;
            }).join("")}
          </tbody>
        </table>
      `;

      // 4. Stage 4 Causal Self-Attention Matrix
      const headDescriptions = [
        "Head 0 (Cols 0..3): Local Syntactic Constituency — matches POS roles (Ctrl, Det, Adj, SubjNoun).",
        "Head 1 (Cols 4..7): Long-Range Prepositional Router — Determiner 'the' queries past Preposition 'on'/'in' and writes +15.44 to Dim 15.",
        "Head 2 (Cols 8..11): Semantic Domain Persistence — tracks Physical, Academic, AI, and Medical domain signals.",
        "Head 3 (Cols 12..15): 3-Bit Hypercube & Astronomy Head — tracks lexical sub-identity corners (±2.4)."
      ];
      document.getElementById("headTabs").innerHTML = [0, 1, 2, 3].map((h) => `
        <button class="head-tab ${selectedHead === h ? "active" : ""}" onclick="window.setHead(${h})">Head ${h}</button>
      `).join("");
      document.getElementById("headRoleSubtitle").textContent = headDescriptions[selectedHead];

      const mat = trace.headWeights[selectedHead];
      document.getElementById("attentionMatrixContainer").innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Query \\ Key</th>
              ${trace.tokens.map((t, j) => `<th class="num">[${j}] ${esc(t)}</th>`).join("")}
            </tr>
          </thead>
          <tbody>
            ${trace.tokens.map((t, i) => `
              <tr style="${i === trace.T - 1 ? "background:rgba(56,189,248,0.08);font-weight:700;" : ""}">
                <td>[${i}] ${esc(t)}</td>
                ${trace.tokens.map((_, j) => {
                  if (j > i) return `<td class="num" style="color:var(--muted);opacity:0.4;">MASK (-∞)</td>`;
                  const pct = mat[i][j] * 100;
                  const bg = `rgba(56, 189, 248, ${(mat[i][j] * 0.45).toFixed(2)})`;
                  return `<td class="num" style="background:${bg};">${pct.toFixed(1)}%</td>`;
                }).join("")}
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;

      // 5. Stage 6 FFN Key-Value Memory Table
      const topFfn = trace.ffnPre.map((pre, j) => ({
        j,
        cos: pre / 24.0 + 0.90,
        pre,
        act: trace.ffnAct[j],
        rule: FFN_RULES[j]
      })).sort((a, b) => b.pre - a.pre).slice(0, 7);

      document.getElementById("ffnTableContainer").innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Neuron</th>
              <th>Trigger Context (Key u_j)</th>
              <th>Target</th>
              <th class="num">cos(θ_j)</th>
              <th class="num">ffn_pre</th>
              <th class="num">GELU(m_j)</th>
            </tr>
          </thead>
          <tbody>
            ${topFfn.map((item) => {
              const fired = item.cos > 0.90;
              return `
                <tr style="${fired ? "color:var(--success);font-weight:700;" : "color:var(--muted);"}">
                  <td>N${String(item.j).padStart(2, "0")}</td>
                  <td>${esc(item.rule.context.join(" "))}</td>
                  <td>'${esc(item.rule.target)}'</td>
                  <td class="num">${item.cos.toFixed(4)}</td>
                  <td class="num">${item.pre >= 0 ? "+" : ""}${item.pre.toFixed(2)}</td>
                  <td class="num">${item.act >= 0 ? "+" : ""}${item.act.toFixed(2)}</td>
                </tr>
              `;
            }).join("")}
          </tbody>
        </table>
      `;

      // 6. 16D Residual Stream Evolution
      const shortDimNames = [
        "D0:Ctrl", "D1:Det", "D2:Adj", "D3:Subj", "D4:Verb", "D5:Prep", "D6:Obj",
        "D7:Phys", "D8:Acad", "D9:AI", "D10:Med", "D11:Astro",
        "D12:Bit0", "D13:Bit1", "D14:Bit2", "D15:Ctx"
      ];
      const vecRows = [
        ["W_E[t]", trace.tokEmbLast],
        ["h⁽⁰⁾ = W_E+W_P", trace.h0Last],
        ["z⁽¹⁾ = LN₁(h⁽⁰⁾)", trace.ln1Last],
        ["AttnOut", trace.attnOutLast],
        ["h⁽¹⁾ = h⁽⁰⁾+Attn", trace.h1Last],
        ["z⁽²⁾ = LN₂(h⁽¹⁾)", trace.ln2Last],
        ["FFNOut", trace.ffnOutLast],
        ["LN_f(h⁽²⁾)", trace.lnFLast]
      ];
      document.getElementById("residualTableContainer").innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Stage Vector</th>
              ${shortDimNames.map((n, d) => `<th class="num" title="${esc(DIM_MEANINGS[d])}">${n}</th>`).join("")}
            </tr>
          </thead>
          <tbody>
            ${vecRows.map(([label, vec]) => `
              <tr>
                <td style="font-weight:600;white-space:nowrap;">${label}</td>
                ${vec.map((v) => {
                  const color = Math.abs(v) > 1.5 ? (v > 0 ? "color:var(--primary);font-weight:700;" : "color:var(--danger);font-weight:700;") : "color:var(--muted);";
                  return `<td class="num" style="${color}">${v >= 0 ? "+" : ""}${v.toFixed(2)}</td>`;
                }).join("")}
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;

      // 7. Step History Log
      if (historyLog.length === 0) {
        document.getElementById("historyLogContainer").innerHTML =
          `<div style="color:var(--muted);padding:8px;">Click <strong>"Step +1: Predict &amp; Append Next Token ▶"</strong> to observe each token prediction and sequence append step.</div>`;
      } else {
        document.getElementById("historyLogContainer").innerHTML = `
          <table>
            <thead>
              <tr>
                <th>Step</th>
                <th>Input Context (Length T)</th>
                <th>Dim 15</th>
                <th>Active FFN</th>
                <th>Predicted Token</th>
                <th class="num">Prob</th>
              </tr>
            </thead>
            <tbody>
              ${historyLog.map((h) => `
                <tr>
                  <td>#${h.step}</td>
                  <td>${esc(h.context.join(" "))}</td>
                  <td class="num">${h.dim15 >= 0 ? "+" : ""}${h.dim15.toFixed(2)}</td>
                  <td>${h.neuron}</td>
                  <td style="color:var(--success);font-weight:700;">+ '${esc(h.predictedToken)}' (ID=${h.predictedId})</td>
                  <td class="num">${(h.prob * 100).toFixed(2)}%</td>
                </tr>
              `).join("")}
            </tbody>
          </table>
        `;
      }
    }

    window.setHead = (h) => {
      selectedHead = h;
      renderDashboard();
    };

    // Populate 128-token drawer
    const drawer = document.getElementById("vocabDrawer");
    VOCABULARY.forEach((tok, id) => {
      const pill = document.createElement("span");
      pill.className = "vocab-pill";
      pill.textContent = `${id}:${tok}`;
      pill.title = `Click to append '${tok}' (ID=${id}) to current context`;
      pill.addEventListener("click", () => {
        if (currentTokens.length < 12) {
          currentTokens.push(tok);
          renderDashboard();
        }
      });
      drawer.appendChild(pill);
    });

    document.getElementById("presetSelect").addEventListener("change", (e) => resetToPrompt(e.target.value));
    document.getElementById("btnReset").addEventListener("click", () => resetToPrompt(document.getElementById("presetSelect").value));
    document.getElementById("btnPrev").addEventListener("click", stepBack);
    document.getElementById("btnNext").addEventListener("click", stepForward);
    document.getElementById("btnPlay").addEventListener("click", () => {
      if (autoTimer) {
        stopAuto();
      } else {
        document.getElementById("btnPlay").textContent = "⏸ Pause";
        autoTimer = setInterval(stepForward, 900);
      }
    });
    document.getElementById("strategySelect").addEventListener("change", renderDashboard);
    document.getElementById("tempSlider").addEventListener("input", renderDashboard);
    document.getElementById("ablateHead1").addEventListener("change", renderDashboard);

    resetToPrompt("<BOS>");
  </script>
</body>
</html>
"""


def build_ui_payload(model: AcademicSmallLanguageModel) -> Dict[str, Any]:
    """Constructs the JSON payload of model weights and metadata embedded into slm_ui.html."""
    return {
        "vocabulary": VOCABULARY,
        "categories": [
            {"name": name, "start": s, "end": e, "desc": desc}
            for name, s, e, desc in VOCABULARY_CATEGORIES
        ],
        "dim_meanings": {str(k): v for k, v in EMBEDDING_DIMENSION_MEANINGS.items()},
        "ffn_rules": [
            {"index": i, "context": ctx, "target": tgt, "description": desc}
            for i, (ctx, tgt, desc) in enumerate(FFN_RULE_SPECS)
        ],
        "weights": model.bundle["weights"],
    }


def export_standalone_html(
    model: AcademicSmallLanguageModel,
    output_path: str | Path = "slm_ui.html",
) -> Path:
    """Writes the self-contained interactive HTML UI file to disk."""
    out = Path(output_path)
    payload_json = json.dumps(build_ui_payload(model))
    html_content = HTML_TEMPLATE.replace("__MODEL_JSON_PAYLOAD__", payload_json)
    out.write_text(html_content, encoding="utf-8")
    return out


class SLMRequestHandler(BaseHTTPRequestHandler):
    """Lightweight HTTP request handler serving slm_ui.html and /api/step."""

    model: AcademicSmallLanguageModel
    html_content: str

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # Keep terminal output clean

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html", "/slm_ui.html"):
            body = self.html_content.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/step":
            qs = parse_qs(parsed.query)
            prompt = qs.get("prompt", ["<BOS>"])[0]
            strategy = qs.get("strategy", ["greedy"])[0]
            temp = float(qs.get("temperature", ["1.0"])[0])
            ablate = [1] if qs.get("ablate_h1", ["0"])[0] == "1" else None
            tokens, _ = self.model.tokenize(prompt)
            trace = self.model.forward_step(
                tokens=tokens,
                strategy=strategy,
                temperature=temp,
                ablate_heads=ablate,
            )
            resp = {
                "input_tokens": trace.input_tokens,
                "input_ids": trace.input_ids,
                "predicted_id": trace.predicted_id,
                "predicted_token": trace.predicted_token,
                "predicted_prob": trace.predicted_prob,
                "updated_tokens": trace.updated_tokens,
                "dim15_context_reg": float(trace.attn_out[-1, 15]),
            }
            body = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_error(404, "Not Found")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive Web UI for Step-by-Step Next-Token Generation in MicroGPT-128V-16D."
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for the local web UI server (default: 8765).",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Only export slm_ui.html without starting the HTTP server.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the system web browser.",
    )
    args = parser.parse_args()

    model = AcademicSmallLanguageModel("parameters.json")
    html_path = export_standalone_html(model, "slm_ui.html")
    print(f"[OK] Exported standalone interactive UI: {html_path.resolve()}")

    if args.export_only:
        return

    SLMRequestHandler.model = model
    SLMRequestHandler.html_content = html_path.read_text(encoding="utf-8")

    server = HTTPServer(("127.0.0.1", args.port), SLMRequestHandler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"[OK] Serving Step-by-Step SLM Inspector UI at {url}")
    print("     Press Ctrl+C to stop the server.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[OK] Stopped server.")
        server.server_close()


if __name__ == "__main__":
    main()

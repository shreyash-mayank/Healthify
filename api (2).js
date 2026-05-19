/**
 * HealthAI Frontend — api.js
 * ===========================
 * Drop this in your static/ or js/ folder.
 * This replaces whatever fetch calls you currently have.
 *
 * It:
 *  1. Checks /health on page load — shows "online" / "offline"
 *  2. Sends symptoms to /predict correctly
 *  3. Supports conversational flow via /chat/start and /chat/reply
 *  4. Supports image upload via /predict/fused
 */

const API_BASE = "http://localhost:5000";  // change port if needed

// ── 1. Health check on page load ─────────────────────────────────────────
async function checkEngineStatus() {
  const statusEl = document.getElementById("engine-status");
  if (!statusEl) return;

  try {
    const res  = await fetch(`${API_BASE}/health`, { method: "GET" });
    const data = await res.json();

    if (data.status === "online") {
      statusEl.textContent = `AI Engine online — ${data.diseases} diseases loaded`;
      statusEl.style.color = "#1D9E75";
      statusEl.style.background = "#E1F5EE";
    } else {
      statusEl.textContent = `AI Engine offline: ${data.error}`;
      statusEl.style.color = "#993C1D";
      statusEl.style.background = "#FAECE7";
    }
  } catch (err) {
    // fetch itself failed — Flask not running at all
    statusEl.textContent = "AI Engine offline. Run: python app.py";
    statusEl.style.color = "#993C1D";
    statusEl.style.background = "#FAECE7";
    console.error("Health check failed:", err);
  }
}

// Run on page load
window.addEventListener("DOMContentLoaded", checkEngineStatus);


// ── 2. Text prediction ────────────────────────────────────────────────────
async function runPrediction(symptoms, markers = "") {
  const resultEl = document.getElementById("result");
  if (resultEl) resultEl.textContent = "Analysing...";

  try {
    const res = await fetch(`${API_BASE}/predict`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ symptoms, markers }),
    });

    const data = await res.json();

    if (data.error) {
      showError(data.error);
      return null;
    }

    showResult(data);
    return data;

  } catch (err) {
    showError("Cannot reach backend. Is app.py running?");
    console.error(err);
    return null;
  }
}


// ── 3. Conversational flow ────────────────────────────────────────────────
let _sessionId = null;

async function startChat(symptoms) {
  try {
    const res  = await fetch(`${API_BASE}/chat/start`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ symptoms }),
    });
    const data = await res.json();

    if (data.error) { showError(data.error); return; }

    _sessionId = data.session_id;

    if (data.status === "asking" && data.question) {
      showQuestion(data.question, data.prediction);
    } else {
      showResult(data.prediction);
    }

  } catch (err) {
    showError("Cannot reach backend. Is app.py running?");
  }
}

async function replyChat(answer) {
  if (!_sessionId) { showError("No active session. Restart."); return; }

  try {
    const res  = await fetch(`${API_BASE}/chat/reply`, {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify({ session_id: _sessionId, answer }),
    });
    const data = await res.json();

    if (data.error) { showError(data.error); return; }

    if (data.status === "asking" && data.question) {
      showQuestion(data.question, data.prediction);
    } else {
      _sessionId = null;
      showResult(data.prediction);
    }

  } catch (err) {
    showError("Cannot reach backend. Is app.py running?");
  }
}


// ── 4. Image + text fusion ────────────────────────────────────────────────
async function runFusedPrediction(symptoms, markers, imageFile) {
  const formData = new FormData();
  formData.append("symptoms", symptoms);
  formData.append("markers",  markers);
  if (imageFile) formData.append("image", imageFile);

  try {
    const res  = await fetch(`${API_BASE}/predict/fused`, {
      method: "POST",
      body:   formData,    // no Content-Type header — browser sets it with boundary
    });
    const data = await res.json();

    if (data.error) { showError(data.error); return; }
    showResult(data);

  } catch (err) {
    showError("Cannot reach backend. Is app.py running?");
  }
}


// ── UI helper functions ───────────────────────────────────────────────────
// Adapt these to match your actual HTML element IDs

function showResult(data) {
  const resultEl = document.getElementById("result");
  if (!resultEl || !data) return;

  const top3Html = data.top3
    .map(([d, c]) => `<div>${d}: <strong>${c}%</strong></div>`)
    .join("");

  resultEl.innerHTML = `
    <div style="font-size:18px;font-weight:600;margin-bottom:8px">
      ${data.disease} — ${data.confidence}%
    </div>
    <div style="font-size:13px;color:#5F5E5A">
      <strong>Differential diagnosis:</strong><br>${top3Html}
    </div>
    ${data.source ? `<div style="font-size:11px;margin-top:6px;color:#888">Source: ${data.source}</div>` : ""}
  `;
}

function showQuestion(question, currentPrediction) {
  const resultEl = document.getElementById("result");
  if (!resultEl) return;

  const curr = currentPrediction
    ? `<div style="font-size:12px;color:#5F5E5A;margin-bottom:8px">
         Current best guess: ${currentPrediction.disease} (${currentPrediction.confidence}%)
       </div>`
    : "";

  resultEl.innerHTML = `
    ${curr}
    <div style="font-weight:500;margin-bottom:10px">${question}</div>
    <textarea id="chat-answer"
      rows="2"
      style="width:100%;border:1px solid #ccc;border-radius:8px;padding:8px;font-size:14px"
      placeholder="Type your answer here..."></textarea>
    <button onclick="submitChatAnswer()"
      style="margin-top:8px;padding:8px 20px;background:#185FA5;color:white;
             border:none;border-radius:8px;cursor:pointer">
      Submit Answer
    </button>
  `;
}

function submitChatAnswer() {
  const answerEl = document.getElementById("chat-answer");
  if (!answerEl) return;
  const answer = answerEl.value.trim();
  if (!answer) return;
  replyChat(answer);
}

function showError(message) {
  const resultEl = document.getElementById("result");
  if (!resultEl) return;
  resultEl.innerHTML = `
    <div style="color:#993C1D;background:#FAECE7;padding:10px;border-radius:8px">
      ${message}
    </div>`;
}


// ── Wire up your "Run Clinical Analysis" button ───────────────────────────
// Call this from your button's onclick, or adapt to match your existing code

function handleRunAnalysis() {
  const symptomsEl = document.querySelector("textarea");           // adjust selector
  const markersEl  = document.querySelectorAll("input[type=text]")[0]; // adjust if needed
  const imageEl    = document.querySelector("input[type=file]");

  const symptoms = symptomsEl ? symptomsEl.value.trim() : "";
  const markers  = markersEl  ? markersEl.value.trim()  : "";
  const image    = imageEl    ? imageEl.files[0]        : null;

  if (!symptoms) {
    showError("Please describe your symptoms first.");
    return;
  }

  // Use conversational flow if no image, fused if image present
  if (image) {
    runFusedPrediction(symptoms, markers, image);
  } else {
    startChat(symptoms);   // starts conversational flow
    // or use: runPrediction(symptoms, markers);  for direct prediction
  }
}

const HOLD_DURATION_MS = 1200;
const DETECTION_GRACE_MS = 250;
const FINGERTIP_INDICES = new Set([4, 8, 12, 16, 20]);

const state = {
  ws: null,
  serverCamWs: null,
  cameraMode: null, // "browser" | "server" | null
  stream: null,
  cameraRunning: false,
  inFlight: false,
  frameTimer: null,
  handConnections: [],
  voiceGuide: {},
  heldSignName: null,
  holdStartMs: null,
  lastValidSignMs: 0,
  spokenForCurrentHold: false,
  lastSpokenSentence: "",
  recognition: null,
  isListening: false,
};

const els = {
  wsStatusPill: document.getElementById("wsStatusPill"),
  camStatusPill: document.getElementById("camStatusPill"),
  toggleCameraBtn: document.getElementById("toggleCameraBtn"),
  webcamVideo: document.getElementById("webcamVideo"),
  landmarkCanvas: document.getElementById("landmarkCanvas"),
  serverCamFeed: document.getElementById("serverCamFeed"),
  videoPlaceholder: document.getElementById("videoPlaceholder"),
  modelBadge: document.getElementById("modelBadge"),
  holdPrompt: document.getElementById("holdPrompt"),
  holdProgressBar: document.getElementById("holdProgressBar"),
  outputEmoji: document.getElementById("outputEmoji"),
  outputSentence: document.getElementById("outputSentence"),
  speakAgainBtn: document.getElementById("speakAgainBtn"),
  historyList: document.getElementById("historyList"),
  micButton: document.getElementById("micButton"),
  manualTextInput: document.getElementById("manualTextInput"),
  manualTranslateBtn: document.getElementById("manualTranslateBtn"),
  sttStatus: document.getElementById("sttStatus"),
  spokenText: document.getElementById("spokenText"),
  guideEmoji: document.getElementById("guideEmoji"),
  guideSignName: document.getElementById("guideSignName"),
  guideHowTo: document.getElementById("guideHowTo"),
  cheatSheetList: document.getElementById("cheatSheetList"),
};

const captureCanvas = document.createElement("canvas");
captureCanvas.width = 600;
captureCanvas.height = 420;
const captureCtx = captureCanvas.getContext("2d");

async function loadSignsConfig() {
  const res = await fetch("/api/signs");
  const data = await res.json();
  state.handConnections = data.hand_connections || [];
  state.voiceGuide = data.voice_guide || {};
  renderCheatSheet(data.google_signs || [], data.extra_signs || []);
}

function renderCheatSheet(googleSigns, extraSigns) {
  els.cheatSheetList.innerHTML = "";

  const appendGroup = (title, items) => {
    const header = document.createElement("div");
    header.className = "cheat-group-title";
    header.textContent = title;
    els.cheatSheetList.appendChild(header);

    for (const item of items) {
      const row = document.createElement("div");
      row.className = "cheat-item";
      row.innerHTML = `
        <div class="cheat-item-emoji">${item.emoji}</div>
        <div>
          <div class="cheat-item-title">${item.name} [${item.category}] — "${item.sentence}"</div>
          <div class="cheat-item-howto">How to sign: ${item.how_to}</div>
        </div>
      `;
      els.cheatSheetList.appendChild(row);
    }
  };

  appendGroup("Google Pre-Trained Signs (7)", googleSigns);
  appendGroup("Extra Cafe & Medical Signs (4)", extraSigns);
}

function connectWebSocket() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/gesture`;
  const ws = new WebSocket(wsUrl);

  ws.onopen = () => {
    els.wsStatusPill.textContent = "AI Connected";
    els.wsStatusPill.className = "pill pill-ok";
  };

  ws.onclose = () => {
    state.inFlight = false;
    els.wsStatusPill.textContent = "Reconnecting AI...";
    els.wsStatusPill.className = "pill pill-warn";
    setTimeout(connectWebSocket, 1500);
  };

  ws.onerror = () => {
    state.inFlight = false;
  };

  ws.onmessage = (event) => {
    state.inFlight = false;
    const data = JSON.parse(event.data);
    drawLandmarks(data.landmarks || []);
    updateGestureState(data.category_name, data.confidence || 0, data.sign_info);
  };

  state.ws = ws;
}

async function startCamera() {
  if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
    const constraintOptions = [
      { video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false },
      { video: true, audio: false },
    ];

    for (const constraints of constraintOptions) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia(constraints);
        state.stream = stream;
        state.cameraMode = "browser";
        els.serverCamFeed.classList.add("hidden");
        els.webcamVideo.classList.remove("hidden");
        els.landmarkCanvas.classList.remove("hidden");
        els.webcamVideo.srcObject = stream;
        await els.webcamVideo.play();

        els.landmarkCanvas.width = 600;
        els.landmarkCanvas.height = 420;
        els.videoPlaceholder.classList.add("hidden");
        els.camStatusPill.textContent = "Camera Live";
        els.camStatusPill.className = "pill pill-ok";
        els.toggleCameraBtn.textContent = "Stop Camera";
        state.cameraRunning = true;

        state.frameTimer = setInterval(sendFrameIfReady, 65);
        return;
      } catch (_err) {
        // Try next constraint or fall back to server OpenCV camera stream.
      }
    }
  }

  startServerCamera();
}

function startServerCamera() {
  const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const wsUrl = `${protocol}//${window.location.host}/ws/server_camera`;
  const camWs = new WebSocket(wsUrl);

  els.videoPlaceholder.textContent = "Connecting to server webcam...";
  els.videoPlaceholder.classList.remove("hidden");

  camWs.onopen = () => {
    state.cameraMode = "server";
    state.cameraRunning = true;
    els.webcamVideo.classList.add("hidden");
    els.landmarkCanvas.classList.add("hidden");
    els.serverCamFeed.classList.remove("hidden");
    els.videoPlaceholder.classList.add("hidden");
    els.wsStatusPill.textContent = "AI Connected";
    els.wsStatusPill.className = "pill pill-ok";
    els.camStatusPill.textContent = "Camera Live (Server)";
    els.camStatusPill.className = "pill pill-ok";
    els.toggleCameraBtn.textContent = "Stop Camera";
  };

  camWs.onmessage = (event) => {
    const data = JSON.parse(event.data);
    if (data.error) {
      els.videoPlaceholder.textContent = data.error;
      els.videoPlaceholder.classList.remove("hidden");
      return;
    }
    if (data.image) {
      els.serverCamFeed.src = data.image;
    }
    updateGestureState(data.category_name, data.confidence || 0, data.sign_info);
  };

  camWs.onerror = () => {
    els.videoPlaceholder.textContent =
      "Camera unavailable in both browser and server.";
    els.videoPlaceholder.classList.remove("hidden");
  };

  camWs.onclose = () => {
    if (state.cameraMode === "server" && state.cameraRunning) {
      stopCamera();
    }
  };

  state.serverCamWs = camWs;
}

function stopCamera() {
  state.cameraRunning = false;
  state.cameraMode = null;
  if (state.frameTimer) {
    clearInterval(state.frameTimer);
    state.frameTimer = null;
  }
  if (state.stream) {
    state.stream.getTracks().forEach((t) => t.stop());
    state.stream = null;
  }
  if (state.serverCamWs) {
    state.serverCamWs.close();
    state.serverCamWs = null;
  }
  els.webcamVideo.srcObject = null;
  els.serverCamFeed.removeAttribute("src");
  els.serverCamFeed.classList.add("hidden");
  clearLandmarks();
  els.videoPlaceholder.textContent = "Camera paused. Click Start Camera to resume.";
  els.videoPlaceholder.classList.remove("hidden");
  els.camStatusPill.textContent = "Camera Off";
  els.camStatusPill.className = "pill pill-muted";
  els.toggleCameraBtn.textContent = "Start Camera";
}

function sendFrameIfReady() {
  if (
    !state.cameraRunning ||
    state.inFlight ||
    !state.ws ||
    state.ws.readyState !== WebSocket.OPEN ||
    els.webcamVideo.readyState < 2
  ) {
    return;
  }

  // Mirror horizontally before sending so handedness matches selfie view.
  captureCtx.save();
  captureCtx.scale(-1, 1);
  captureCtx.drawImage(els.webcamVideo, -captureCanvas.width, 0, captureCanvas.width, captureCanvas.height);
  captureCtx.restore();

  state.inFlight = true;
  captureCanvas.toBlob(
    (blob) => {
      if (!blob || !state.ws || state.ws.readyState !== WebSocket.OPEN) {
        state.inFlight = false;
        return;
      }
      state.ws.send(blob);
    },
    "image/jpeg",
    0.72
  );
}

function clearLandmarks() {
  const ctx = els.landmarkCanvas.getContext("2d");
  ctx.clearRect(0, 0, els.landmarkCanvas.width, els.landmarkCanvas.height);
}

function drawLandmarks(landmarks) {
  const canvas = els.landmarkCanvas;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!landmarks.length) return;

  // Un-mirror x because #landmarkCanvas itself has CSS transform: scaleX(-1)
  const pts = landmarks.map(([nx, ny]) => [
    (1 - nx) * canvas.width,
    ny * canvas.height,
  ]);

  ctx.strokeStyle = "#00e6a0";
  ctx.lineWidth = 2.5;
  for (const [startIdx, endIdx] of state.handConnections) {
    const p1 = pts[startIdx];
    const p2 = pts[endIdx];
    if (!p1 || !p2) continue;
    ctx.beginPath();
    ctx.moveTo(p1[0], p1[1]);
    ctx.lineTo(p2[0], p2[1]);
    ctx.stroke();
  }

  pts.forEach(([x, y], idx) => {
    const isTip = FINGERTIP_INDICES.has(idx);
    ctx.beginPath();
    ctx.arc(x, y, isTip ? 6 : 4, 0, Math.PI * 2);
    ctx.fillStyle = isTip ? "#ffbe00" : "#ffffff";
    ctx.fill();
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1.5;
    ctx.stroke();
  });
}

function updateGestureState(categoryName, confidence, signInfo) {
  const now = performance.now();
  const pct = signInfo ? Math.round(confidence * 100) : 0;
  els.modelBadge.textContent = `Google Gesture Recognizer | Confidence: ${pct}%`;

  if (!signInfo || categoryName === "None") {
    if (
      state.heldSignName !== null &&
      now - state.lastValidSignMs > DETECTION_GRACE_MS
    ) {
      state.heldSignName = null;
      state.holdStartMs = null;
      state.spokenForCurrentHold = false;
      els.holdProgressBar.style.width = "0%";
      els.holdPrompt.textContent = "Hold Sign Steady (1.2s) to Speak";
    }
    return;
  }

  state.lastValidSignMs = now;
  if (categoryName !== state.heldSignName) {
    state.heldSignName = categoryName;
    state.holdStartMs = now;
    state.spokenForCurrentHold = false;
  }

  const elapsed = now - state.holdStartMs;
  const pctHold = Math.min(100, (elapsed / HOLD_DURATION_MS) * 100);
  els.holdProgressBar.style.width = `${pctHold}%`;
  els.holdPrompt.textContent = `Holding ${categoryName} (${Math.min(
    elapsed / 1000,
    1.2
  ).toFixed(1)}s / 1.2s)`;

  if (elapsed >= HOLD_DURATION_MS && !state.spokenForCurrentHold) {
    state.spokenForCurrentHold = true;
    state.lastSpokenSentence = signInfo.sentence;
    els.outputEmoji.textContent = signInfo.emoji;
    els.outputSentence.textContent = signInfo.sentence;
    els.speakAgainBtn.disabled = false;
    els.holdPrompt.textContent = "Spoken!";

    speakSentence(signInfo.sentence);
    appendHistory(`${signInfo.emoji} [Sign] ${signInfo.sentence}`);
  }
}

function speakSentence(text) {
  if (!text || !("speechSynthesis" in window)) return;
  window.speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.rate = 0.95;
  window.speechSynthesis.speak(utterance);
}

function appendHistory(message) {
  const time = new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
  const li = document.createElement("li");
  li.textContent = `[${time}] ${message}`;
  els.historyList.appendChild(li);
  els.historyList.scrollTop = els.historyList.scrollHeight;
}

function findMatchingSignGuide(text) {
  const lower = text.toLowerCase();
  for (const [keyword, guide] of Object.entries(state.voiceGuide)) {
    const escaped = keyword.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    const regex =
      keyword === "bye"
        ? /\b(?:good)?bye\b/
        : keyword.length <= 3
        ? new RegExp(`\\b${escaped}\\b`)
        : new RegExp(`\\b${escaped}`);
    if (regex.test(lower)) {
      return guide;
    }
  }
  return null;
}

function handleSpokenPhrase(transcript) {
  const cleaned = transcript.trim();
  if (!cleaned) return;

  els.spokenText.textContent = `"${cleaned}"`;
  appendHistory(`🎤 [Voice] ${cleaned}`);

  const guide = findMatchingSignGuide(cleaned);
  if (guide) {
    els.guideEmoji.textContent = guide.emoji;
    els.guideSignName.textContent = guide.sign_name;
    els.guideHowTo.textContent = guide.how_to;
  } else {
    els.guideEmoji.textContent = "💬";
    els.guideSignName.textContent = "No Matching Sign Found";
    els.guideHowTo.textContent =
      "Try keywords like: hello, hi, yes, no, thank, wait, help, pain, bye, water, coffee, doctor, or bill.";
  }
}

function toggleMicrophone() {
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (!SpeechRec) {
    els.sttStatus.textContent =
      "Browser SpeechRecognition unavailable — use Chrome/Edge or the text box below.";
    return;
  }

  if (state.isListening && state.recognition) {
    state.recognition.stop();
    return;
  }

  const recognition = new SpeechRec();
  recognition.lang = "en-US";
  recognition.interimResults = false;
  recognition.maxAlternatives = 1;

  recognition.onstart = () => {
    state.isListening = true;
    els.micButton.classList.add("listening");
    els.micButton.textContent = "🛑 Listening... (Tap to Stop)";
    els.sttStatus.textContent = "Listening... Speak now!";
  };

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    els.sttStatus.textContent = "Speech recognized.";
    handleSpokenPhrase(transcript);
  };

  recognition.onerror = (event) => {
    els.sttStatus.textContent = `Microphone status: ${event.error}`;
  };

  recognition.onend = () => {
    state.isListening = false;
    els.micButton.classList.remove("listening");
    els.micButton.textContent = "🎤 Tap to Speak (Hearing Person)";
  };

  state.recognition = recognition;
  recognition.start();
}

els.toggleCameraBtn.addEventListener("click", () => {
  if (state.cameraRunning) {
    stopCamera();
  } else {
    startCamera();
  }
});

els.speakAgainBtn.addEventListener("click", () => {
  speakSentence(state.lastSpokenSentence);
});

els.micButton.addEventListener("click", toggleMicrophone);

els.manualTranslateBtn.addEventListener("click", () => {
  handleSpokenPhrase(els.manualTextInput.value);
  els.manualTextInput.value = "";
});

els.manualTextInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter") {
    handleSpokenPhrase(els.manualTextInput.value);
    els.manualTextInput.value = "";
  }
});

(async function init() {
  await loadSignsConfig();
  connectWebSocket();
  await startCamera();
})();

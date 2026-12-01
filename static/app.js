let gestureRecognizer;
let runningMode = "VIDEO";
let webcamRunning = false;
let lastVideoTime = -1;

// Hold-sign detection timer variables
let lastSign = "";
let signStartTime = 0;
let lastSpokenSign = "";

const video = document.getElementById("webcam");
const btnCamera = document.getElementById("btn-camera");
const btnSpeak = document.getElementById("btn-speak");
const detectedSignText = document.getElementById("detected-sign");
const detectedEmoji = document.getElementById("detected-emoji");
const confidenceScore = document.getElementById("confidence-score");
const progressBar = document.getElementById("progress-bar");
const overlay = document.getElementById("loading-overlay");

// Dictionary for Google Pre-Trained Signs
const GESTURE_MAP = {
  "Open_Palm": { text: "Hello! How are you?", emoji: "✋" },
  "Thumb_Up": { text: "Yes, I agree.", emoji: "👍" },
  "Thumb_Down": { text: "No, thank you.", emoji: "👎" },
  "ILoveYou": { text: "Thank you very much!", emoji: "🤟" },
  "Pointing_Up": { text: "Please wait a moment.", emoji: "☝️" },
  "Closed_Fist": { text: "I need help!", emoji: "✊" },
  "Victory": { text: "Have a nice day!", emoji: "✌️" }
};

// 1. Initialize Google MediaPipe in the Browser
async function initMediaPipe() {
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
  );
  gestureRecognizer = await GestureRecognizer.createFromOptions(vision, {
    baseOptions: {
      modelAssetPath:
        "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
      delegate: "GPU"
    },
    runningMode: runningMode,
    numHands: 1
  });
  overlay.style.display = "none";
}
initMediaPipe();

// 2. Camera Controls
btnCamera.addEventListener("click", async () => {
  if (!gestureRecognizer) return;

  if (!webcamRunning) {
    webcamRunning = true;
    btnCamera.innerText = "Stop Camera";
    btnCamera.classList.replace("primary", "secondary");
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    video.addEventListener("loadeddata", predictWebcam);
  } else {
    webcamRunning = false;
    btnCamera.innerText = "Start Camera";
    btnCamera.classList.replace("secondary", "primary");
    const stream = video.srcObject;
    if (stream) stream.getTracks().forEach(track => track.stop());
    progressBar.style.width = "0%";
  }
});

// 3. Real-Time Gesture Loop
async function predictWebcam() {
  if (video.currentTime !== lastVideoTime && webcamRunning) {
    lastVideoTime = video.currentTime;
    const results = gestureRecognizer.recognizeForVideo(video, Date.now());

    if (results.gestures.length > 0) {
      const categoryName = results.gestures[0][0].categoryName;
      const score = Math.round(results.gestures[0][0].score * 100);

      if (categoryName !== "None" && GESTURE_MAP[categoryName]) {
        const item = GESTURE_MAP[categoryName];
        detectedEmoji.innerText = item.emoji;
        detectedSignText.innerText = item.text;
        confidenceScore.innerText = `Confidence: ${score}%`;
        btnSpeak.disabled = false;

        // Hold steady timer (1.2s to trigger speech)
        if (categoryName === lastSign) {
          const elapsed = Date.now() - signStartTime;
          const progress = Math.min((elapsed / 1200) * 100, 100);
          progressBar.style.width = `${progress}%`;

          if (elapsed >= 1200 && lastSpokenSign !== item.text) {
            speakText(item.text);
            lastSpokenSign = item.text;
          }
        } else {
          lastSign = categoryName;
          signStartTime = Date.now();
          progressBar.style.width = "0%";
        }
      }
    } else {
      progressBar.style.width = "0%";
      lastSign = "";
    }
  }
  if (webcamRunning) {
    window.requestAnimationFrame(predictWebcam);
  }
}

// 4. In-Browser Text-to-Speech
function speakText(text) {
  if ("speechSynthesis" in window) {
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.rate = 0.95;
    window.speechSynthesis.speak(utterance);
  }
}

btnSpeak.addEventListener("click", () => {
  speakText(detectedSignText.innerText);
});

// 5. Track 2: Speech-to-Text (Microphone)
const btnMic = document.getElementById("btn-mic");
const micStatus = document.getElementById("mic-status");
const speechTranscript = document.getElementById("speech-transcript");
const guideEmoji = document.getElementById("guide-emoji");
const guideTitle = document.getElementById("guide-title");
const guideDesc = document.getElementById("guide-desc");

const VOICE_GUIDES = {
  "hello": { emoji: "✋", title: "Open Palm", desc: "Hold all 5 fingers straight up facing forward." },
  "yes": { emoji: "👍", title: "Thumbs Up", desc: "Make a fist and hold only your thumb up." },
  "no": { emoji: "👎", title: "Thumbs Down", desc: "Point your thumb downwards." },
  "thank": { emoji: "🤟", title: "ILY Sign", desc: "Stick your thumb, index, and pinky finger out." },
  "wait": { emoji: "☝️", title: "Pointing Up", desc: "Raise only your index finger straight up." },
  "help": { emoji: "✊", title: "Closed Fist", desc: "Make a tight fist to signal help or pain." },
  "bye": { emoji: "✌️", title: "Peace Sign", desc: "Raise your index and middle fingers in a V." }
};

if ("webkitSpeechRecognition" in window || "SpeechRecognition" in window) {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const recognition = new SpeechRecognition();

  btnMic.addEventListener("click", () => {
    recognition.start();
    micStatus.innerText = "Listening... Speak now!";
  });

  recognition.onresult = (event) => {
    const transcript = event.results[0][0].transcript;
    speechTranscript.innerText = `"${transcript}"`;
    micStatus.innerText = "Speech recognized!";

    const lower = transcript.toLowerCase();
    let found = false;
    for (const [key, guide] of Object.entries(VOICE_GUIDES)) {
      if (lower.includes(key)) {
        guideEmoji.innerText = guide.emoji;
        guideTitle.innerText = guide.title;
        guideDesc.innerText = guide.desc;
        found = true;
        break;
      }
    }
    if (!found) {
      guideTitle.innerText = "No exact sign matched";
      guideDesc.innerText = "Show the text on screen to the deaf person.";
    }
  };

  recognition.onerror = () => {
    micStatus.innerText = "Microphone error or permission denied.";
  };
} else {
  btnMic.disabled = true;
  micStatus.innerText = "Speech recognition is not supported in this browser (use Chrome/Edge).";
}

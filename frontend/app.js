const PROD_API = "https://verisyntax.onrender.com";
const DEFAULT_API =
  window.location.protocol === "file:" || window.location.port !== "8000"
    ? "https://verisyntax.onrender.com"
    : window.location.origin;

const SAMPLES = {
  humanPaper:
    "We investigate how syntactic complexity varies across twenty peer-reviewed linguistics articles published over two decades. Using manual clause annotation alongside dependency parsing, we observe that passive constructions declined modestly after 2005 whereas nominalizations increased in methods sections. These shifts appear closely tied to journal word-count constraints rather than authorial seniority.",
  aiPaper:
    "In recent years, the rapid proliferation of large language models has fundamentally transformed the landscape of scholarly communication and automated text generation. Consequently, developing robust, computationally efficient methodologies to accurately distinguish between human-authored manuscripts and machine-generated prose has become an increasingly critical priority for preserving academic integrity across peer-reviewed venues.",
  humanStory:
    "Yesterday morning I walked down to the corner bakery because I had a sudden craving for warm sourdough bread. The baker laughed and told me they had sold the last loaf twenty minutes earlier, so I grabbed two flaky croissants instead and sat on the wet wooden bench watching commuters hurry past in the rain."
};

const PIPELINE_STAGES = [
  {
    id: "input",
    num: "01",
    title: "Input & Tokens",
    desc: "Text is lowercased, stripped of punctuation, and mapped to integer indices using the 30,000-word Keras Tokenizer (post-padded/truncated to 512 tokens).",
    spec: "Tensor: (None, 512)\nVocab Limit: 30,000\nIndexed Words: 26,126\nPaper Note: Paper adds POS tag extraction here."
  },
  {
    id: "embed",
    num: "02",
    title: "Embedding",
    desc: "Discrete token IDs are projected into dense 32-dimensional continuous vectors. Paper methodology recommends richer pre-trained GloVe/POS embeddings.",
    spec: "Layer: Embedding(30000, 32)\nOutput: (None, 512, 32)\nParams: 960,000"
  },
  {
    id: "conv",
    num: "03",
    title: "Conv1D + Pool",
    desc: "1D convolutions with kernel size 3 scan local trigram windows to extract short-range phrase patterns before temporal sequence modeling.",
    spec: "Conv1D(128, k=3, relu)\nMaxPooling1D(pool=2)\nOutput: (None, 256, 128)\nParams: 12,416"
  },
  {
    id: "bilstm",
    num: "04",
    title: "Bi-LSTM (64)",
    desc: "Bidirectional LSTM processes the pooled feature map both forward and backward to capture long-range grammatical dependencies across the passage.",
    spec: "Bidirectional(LSTM(64))\nDropout: 0.3\nOutput: (None, 256, 128)\nParams: 98,816"
  },
  {
    id: "attention",
    num: "05",
    title: "Attention",
    desc: "Additive attention scores all 256 sequence steps to highlight suspicious phrases. Paper uses masked attention over non-padding tokens.",
    spec: "Layer: Attention(units=64)\nOutput: (None, 128)\nParams: 16,577"
  },
  {
    id: "head",
    num: "06",
    title: "Residual Head",
    desc: "Fuses pooled initial features with the attention vector, then classifies via Dense(64, relu) -> Dropout(0.3) -> Sigmoid probability.",
    spec: "Concat: (None, 32896)\nDense(64) -> Dense(1, sigmoid)\nDense Params: 2,105,473"
  }
];

const ATTENTION_TOKENS = [
  { word: "Consequently,", w: 0.91, tag: "ADV / Discourse Marker" },
  { word: "developing", w: 0.44, tag: "VERB / Gerund" },
  { word: "robust,", w: 0.78, tag: "ADJ / High LLM Frequency" },
  { word: "computationally", w: 0.66, tag: "ADV / Technical Modifier" },
  { word: "efficient", w: 0.59, tag: "ADJ / Attribute" },
  { word: "methodologies", w: 0.84, tag: "NOUN / Lexical Elevation" },
  { word: "to", w: 0.14, tag: "PART / Function Word" },
  { word: "preserve", w: 0.52, tag: "VERB / Infinitive" },
  { word: "scholarly", w: 0.73, tag: "ADJ / Domain Cue" },
  { word: "integrity.", w: 0.69, tag: "NOUN / Collocation" }
];

// DOM Helpers
const $ = (id) => document.getElementById(id);

function navigateTo(view) {
  const home = $("homeView");
  const det = $("detectorView");
  const navHome = $("navHome");
  const navDet = $("navDetector");

  if (view === "detector") {
    home.classList.remove("active");
    det.classList.add("active");
    navHome.classList.remove("active");
    navDet.classList.add("active");
    window.location.hash = "detector";
    window.scrollTo({ top: 0, behavior: "smooth" });
  } else {
    det.classList.remove("active");
    home.classList.add("active");
    navDet.classList.remove("active");
    navHome.classList.add("active");
    window.location.hash = "home";
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
}

// Theme toggle
function initTheme() {
  const saved = localStorage.getItem("vs_theme") || "light";
  document.documentElement.setAttribute("data-theme", saved);
  $("themeBtn").textContent = saved === "dark" ? "☀" : "☾";

  $("themeBtn").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("vs_theme", next);
    $("themeBtn").textContent = next === "dark" ? "☀" : "☾";
  });
}

// Interactive Neural Canvas on Home Page
function initNeuralCanvas() {
  const canvas = $("neuralCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  let pointer = { x: -999, y: -999 };
  let t = 0;

  const layers = [6, 8, 6, 4, 1];
  function resize() {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  resize();
  window.addEventListener("resize", resize);

  canvas.addEventListener("mousemove", (e) => {
    const r = canvas.getBoundingClientRect();
    pointer.x = e.clientX - r.left;
    pointer.y = e.clientY - r.top;
  });
  canvas.addEventListener("mouseleave", () => {
    pointer = { x: -999, y: -999 };
  });

  function draw() {
    const w = canvas.clientWidth;
    const h = canvas.clientHeight;
    ctx.clearRect(0, 0, w, h);

    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const colHuman = isDark ? "#2dd4bf" : "#0f766e";
    const colAI = isDark ? "#fb7185" : "#e11d48";
    const colAcc = isDark ? "#60a5fa" : "#1d4ed8";
    const colLine = isDark ? "rgba(255,255,255,0.08)" : "rgba(17,19,24,0.09)";

    const coords = [];
    const padX = 48;
    const stepX = (w - padX * 2) / (layers.length - 1);

    layers.forEach((count, li) => {
      const col = [];
      const x = padX + li * stepX;
      const stepY = h / (count + 1);
      for (let ni = 0; ni < count; ni++) {
        const wave = Math.sin(t * 0.03 + li * 0.8 + ni * 0.9) * 4;
        col.push({ x, y: stepY * (ni + 1) + wave });
      }
      coords.push(col);
    });

    // Draw edges + moving signal pulses
    for (let li = 0; li < coords.length - 1; li++) {
      coords[li].forEach((a, ai) => {
        coords[li + 1].forEach((b, bi) => {
          const distMouse = Math.hypot((a.x + b.x) / 2 - pointer.x, (a.y + b.y) / 2 - pointer.y);
          const hot = distMouse < 70;
          ctx.beginPath();
          ctx.moveTo(a.x, a.y);
          ctx.lineTo(b.x, b.y);
          ctx.strokeStyle = hot ? colAcc : colLine;
          ctx.lineWidth = hot ? 1.8 : 1;
          ctx.stroke();

          if ((ai + bi + li) % 3 === 0) {
            const p = ((t * 0.014 + ai * 0.17 + bi * 0.11) % 1);
            const px = a.x + (b.x - a.x) * p;
            const py = a.y + (b.y - a.y) * p;
            ctx.beginPath();
            ctx.arc(px, py, hot ? 3 : 2, 0, Math.PI * 2);
            ctx.fillStyle = li === 2 ? colAI : colHuman;
            ctx.fill();
          }
        });
      });
    }

    // Draw nodes
    const labels = ["Tokens", "Conv1D", "Bi-LSTM", "Attention", "Score"];
    coords.forEach((col, li) => {
      col.forEach((pt) => {
        const d = Math.hypot(pt.x - pointer.x, pt.y - pointer.y);
        const r = d < 45 ? 7 : 5;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, r, 0, Math.PI * 2);
        ctx.fillStyle = li === 4 ? colAI : li === 3 ? colAcc : colHuman;
        ctx.fill();
      });
      ctx.fillStyle = isDark ? "rgba(242,244,248,0.6)" : "rgba(17,19,24,0.6)";
      ctx.font = "11px monospace";
      ctx.textAlign = "center";
      ctx.fillText(labels[li], col[0].x, h - 10);
    });

    t++;
    requestAnimationFrame(draw);
  }
  draw();
}

// Home Page Interactive Attention Playground & Pipeline Explorer
function initHomeWidgets() {
  const stream = $("demoTokenStream");
  if (stream) {
    ATTENTION_TOKENS.forEach((item, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "demo-tok" + (idx === 0 ? " active" : "");
      btn.textContent = item.word;
      btn.style.background = `color-mix(in srgb, var(--ai) ${Math.round(item.w * 28)}%, var(--bg-elev))`;
      btn.addEventListener("mouseenter", () => selectToken(item, btn));
      btn.addEventListener("click", () => selectToken(item, btn));
      stream.appendChild(btn);
    });
    selectToken(ATTENTION_TOKENS[0], stream.firstChild);
  }

  function selectToken(item, el) {
    stream.querySelectorAll(".demo-tok").forEach((n) => n.classList.remove("active"));
    el.classList.add("active");
    $("attWord").textContent = `Token: "${item.word}"`;
    $("attWeight").textContent = `Attention Weight: ${(item.w * 100).toFixed(0)}% · ${item.tag}`;
  }

  const pipeContainer = $("pipelineSteps");
  if (pipeContainer) {
    PIPELINE_STAGES.forEach((st, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pipe-node" + (idx === 0 ? " active" : "");
      btn.innerHTML = `<span class="pipe-num">STAGE ${st.num}</span><span class="pipe-title">${st.title}</span>`;
      btn.addEventListener("click", () => {
        pipeContainer.querySelectorAll(".pipe-node").forEach((n) => n.classList.remove("active"));
        btn.classList.add("active");
        $("pipeTitle").textContent = `${st.num} · ${st.title}`;
        $("pipeDesc").textContent = st.desc;
        $("pipeSpec").textContent = st.spec;
      });
      pipeContainer.appendChild(btn);
    });
    const first = PIPELINE_STAGES[0];
    $("pipeTitle").textContent = `${first.num} · ${first.title}`;
    $("pipeDesc").textContent = first.desc;
    $("pipeSpec").textContent = first.spec;
  }
}

// Scroll Reveal Observer
function initScrollReveal() {
  const obs = new IntersectionObserver(
    (entries) => {
      entries.forEach((e) => {
        if (e.isIntersecting) e.target.classList.add("visible");
      });
    },
    { threshold: 0.12 }
  );
  document.querySelectorAll(".reveal").forEach((el) => obs.observe(el));
}

// Backend Health Check
async function checkBackendHealth() {
  const dot = $("apiDot");
  const label = $("apiLabel");
  try {
    const res = await fetch(DEFAULT_API + "/health");
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    dot.className = "status-dot online";
    label.textContent = `API Ready · ${data.vocab_indexed || 0} vocab`;
  } catch {
    dot.className = "status-dot offline";
    label.textContent = "API Offline (start FastAPI)";
  }
}

// Detector Workspace Logic
function initDetector() {
  const box = $("inputText");
  const btn = $("analyzeBtn");
  const clearBtn = $("clearBtn");
  const editorCard = $("editorCard");
  const fileInput = $("fileInput");

  function updateCounts() {
    const raw = box.value.trim();
    const words = raw ? raw.match(/[A-Za-z0-9']+/g) || [] : [];
    const count = words.length;
    const chars = box.value.length;
    $("wordCounter").textContent = `${count} words`;
    $("charCounter").textContent = `${chars} chars`;
    $("tokenEstCounter").textContent = `~${Math.min(count, 512)} / 512 tokens`;

    const pct = Math.min((count / 30) * 100, 100);
    const fill = $("readinessFill");
    fill.style.width = pct + "%";
    fill.style.background = count >= 30 ? "var(--human)" : "var(--accent)";
    $("readinessHint").textContent =
      count >= 30 ? "Ready for neural scan" : `Need ${30 - count} more words (min 30)`;
  }

  box.addEventListener("input", updateCounts);

  document.querySelectorAll("[data-sample]").forEach((b) => {
    b.addEventListener("click", () => {
      box.value = SAMPLES[b.dataset.sample] || "";
      updateCounts();
    });
  });

  clearBtn.addEventListener("click", () => {
    box.value = "";
    updateCounts();
  });

  // File upload & drag-drop
  fileInput.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (file) {
      box.value = await file.text();
      updateCounts();
    }
  });

  editorCard.addEventListener("dragover", (e) => {
    e.preventDefault();
    editorCard.classList.add("dragging");
  });
  editorCard.addEventListener("dragleave", () => editorCard.classList.remove("dragging"));
  editorCard.addEventListener("drop", async (e) => {
    e.preventDefault();
    editorCard.classList.remove("dragging");
    const file = e.dataTransfer.files?.[0];
    if (file) {
      box.value = await file.text();
      updateCounts();
    }
  });

  // Analyze submission
  btn.addEventListener("click", async () => {
    const text = box.value;
    btn.disabled = true;
    btn.textContent = "Scanning Sequence...";
    editorCard.classList.add("scanning");
    $("errorAlert").classList.remove("show");

    const stages = ["st1", "st2", "st3", "st4"].map((id) => $(id));
    stages.forEach((s) => (s.className = "stage-pill"));

    let step = 0;
    const timer = setInterval(() => {
      if (step > 0 && stages[step - 1]) stages[step - 1].className = "stage-pill done";
      if (stages[step]) stages[step].className = "stage-pill active";
      step++;
    }, 240);

    try {
      const res = await fetch(DEFAULT_API + "/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Prediction failed");

      clearInterval(timer);
      stages.forEach((s) => (s.className = "stage-pill done"));
      renderResult(data, text);
      saveHistory(text, data);
    } catch (err) {
      clearInterval(timer);
      stages.forEach((s) => (s.className = "stage-pill"));
      $("errorAlert").textContent = err.message || "Could not reach backend API at " + DEFAULT_API;
      $("errorAlert").classList.add("show");
    } finally {
      editorCard.classList.remove("scanning");
      btn.disabled = false;
      btn.textContent = "Run Bi-LSTM Scan →";
    }
  });

  renderHistory();
  updateCounts();
}

function renderResult(data, rawText) {
  const aiPct = data.ai_probability * 100;
  const isAI = data.ai_probability >= 0.5;
  const circum = 2 * Math.PI * 58; // r=58 -> ~364.4
  const arc = $("gaugeArc");
  arc.style.strokeDasharray = circum.toFixed(1);
  arc.style.strokeDashoffset = (circum * (1 - data.ai_probability)).toFixed(1);
  arc.style.stroke = isAI ? "var(--ai)" : "var(--human)";

  $("gaugePct").textContent = aiPct.toFixed(1) + "%";
  $("verdictBadge").className = "verdict-badge " + (isAI ? "ai" : "human");
  $("verdictBadge").textContent = `${isAI ? "Machine Signal" : "Human Signal"} · ${data.confidence || "Evaluated"} Confidence`;
  $("verdictTitle").textContent = data.label;
  $("verdictSub").textContent = `Human ${(100 - aiPct).toFixed(1)}% vs AI ${aiPct.toFixed(1)}%`;

  $("spectrumMarker").style.left = `${Math.max(2, Math.min(98, aiPct))}%`;

  const stats = data.stats || {};
  $("statWords").textContent = stats.word_count ?? "—";
  $("statTokens").textContent = `${stats.token_count ?? "—"} / ${stats.max_tokens ?? 512}`;
  $("statOov").textContent = stats.oov_ratio !== undefined ? `${(stats.oov_ratio * 100).toFixed(1)}%` : "—";
  $("statSentences").textContent = stats.sentence_count ?? "—";
  $("statDiversity").textContent = stats.lexical_diversity ?? "—";
  $("statConfidence").textContent = data.confidence ?? "—";

  // Reliability warning for OOV or truncation
  const warn = $("reliabilityAlert");
  const notes = [];
  if (stats.oov_ratio > 0.12) {
    notes.push(`High out-of-vocabulary rate (${(stats.oov_ratio * 100).toFixed(1)}% <unk> tokens) — casual/out-of-domain words reduce reliability.`);
  }
  if (stats.truncated) {
    notes.push(`Input exceeded ${stats.max_tokens} tokens and was truncated after token ${stats.max_tokens}.`);
  }
  if (notes.length) {
    warn.textContent = notes.join(" ");
    warn.classList.add("show");
  } else {
    warn.classList.remove("show");
  }

  // Vocabulary token pills
  const pillsWrap = $("vocabPills");
  pillsWrap.innerHTML = "";
  (data.token_preview || []).forEach((item) => {
    const sp = document.createElement("span");
    sp.className = "v-pill " + (item.in_vocab ? "known" : "oov");
    sp.textContent = item.token;
    sp.title = item.in_vocab ? "In tokenizer vocabulary" : "Mapped to <unk> (OOV)";
    pillsWrap.appendChild(sp);
  });

  $("resultEmpty").style.display = "none";
  $("resultContent").style.display = "block";
}

function saveHistory(text, data) {
  const key = "vs_history_v1";
  const items = JSON.parse(localStorage.getItem(key) || "[]");
  items.unshift({
    text,
    data,
    ts: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })
  });
  localStorage.setItem(key, JSON.stringify(items.slice(0, 6)));
  renderHistory();
}

function renderHistory() {
  const list = $("historyList");
  if (!list) return;
  const items = JSON.parse(localStorage.getItem("vs_history_v1") || "[]");
  list.innerHTML = "";
  if (!items.length) {
    list.innerHTML = `<span style="font-size:13px;color:var(--ink-muted)">No analyses yet in this browser session.</span>`;
    return;
  }
  items.forEach((entry) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "history-item";
    const pct = (entry.data.ai_probability * 100).toFixed(1);
    const isAI = entry.data.ai_probability >= 0.5;
    btn.innerHTML = `
      <span class="history-snippet">${entry.text.replace(/</g, "&lt;")}</span>
      <span class="history-score" style="color:${isAI ? "var(--ai)" : "var(--human)"}">${pct}% AI · ${entry.ts}</span>
    `;
    btn.addEventListener("click", () => {
      $("inputText").value = entry.text;
      $("inputText").dispatchEvent(new Event("input"));
      renderResult(entry.data, entry.text);
    });
    list.appendChild(btn);
  });
}

// Init
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initNeuralCanvas();
  initHomeWidgets();
  initScrollReveal();
  initDetector();
  checkBackendHealth();

  $("navHome").addEventListener("click", () => navigateTo("home"));
  $("brandHome").addEventListener("click", () => navigateTo("home"));
  $("navDetector").addEventListener("click", () => navigateTo("detector"));
  document.querySelectorAll("[data-go-detector]").forEach((el) =>
    el.addEventListener("click", () => navigateTo("detector"))
  );
  $("backHomeBtn").addEventListener("click", () => navigateTo("home"));

  if (window.location.hash === "#detector") {
    navigateTo("detector");
  }
});

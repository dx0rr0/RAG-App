const DEMO = document.body.dataset.demo === "true";
const state = { channels: [], selectedChannel: null, selectedVideos: new Set(), conversationId: localStorage.getItem("ragConversationId"), messages: [], pending: false };
const $ = (selector) => document.querySelector(selector);
const on = (selector, event, handler) => { const node = $(selector); if (node) node.addEventListener(event, handler); };

function toast(message, error = false) {
  const node = $("#toast"); node.textContent = message; node.classList.toggle("error", error); node.classList.add("visible");
  window.clearTimeout(toast.timer); toast.timer = window.setTimeout(() => node.classList.remove("visible"), 4200);
}

async function request(url, options = {}) {
  const response = await fetch(url, { headers: { "Content-Type": "application/json" }, ...options });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || `HTTP error ${response.status}`);
  return payload;
}

function currentVideos() {
  const channel = state.channels.find(item => item.id === state.selectedChannel);
  return channel ? channel.videos || [] : state.channels.flatMap(item => item.videos || []);
}

function renderChannels() {
  const select = $("#chat-scope"); const old = select.value; select.replaceChildren(new Option("All channels", "all"));
  state.channels.forEach(channel => select.add(new Option(channel.title, channel.id)));
  if ([...select.options].some(item => item.value === old)) select.value = old;
  if (DEMO) return;
  const root = $("#channels"); root.replaceChildren();
  if (!state.channels.length) { root.innerHTML = '<p class="muted">No channels yet. Add a URL above.</p>'; }
  state.channels.forEach(channel => {
    const button = document.createElement("button"); button.className = `channel-item${state.selectedChannel === channel.id ? " active" : ""}`;
    button.innerHTML = `<span class="channel-avatar">${escapeHtml(channel.title.slice(0, 1).toUpperCase())}</span><span class="channel-meta"><strong>${escapeHtml(channel.title)}</strong><small>${channel.video_count ?? channel.videos.length} videos</small></span><span class="channel-actions"><span class="arrow">›</span></span>`;
    button.addEventListener("click", () => { state.selectedChannel = channel.id; renderChannels(); renderVideos(); });
    button.addEventListener("contextmenu", event => { event.preventDefault(); refreshChannel(channel.id); }); root.append(button);
  });
}

function renderVideos() {
  const videos = currentVideos(); const root = $("#videos"); root.replaceChildren();
  if (DEMO) {
    videos.filter(video => video.status === "transcribed").forEach(video => {
      const web = isWebUrl(video.url);
      const item = document.createElement(web ? "a" : "div"); item.className = "video-item";
      if (web) { item.href = video.url; item.target = "_blank"; item.rel = "noopener noreferrer"; }
      item.innerHTML = `<span class="video-meta"><strong>${escapeHtml(video.title)}</strong><small>${formatDuration(video.duration_seconds)}${web ? " · open ↗" : ""}</small></span>`;
      root.append(item);
    });
    return;
  }
  if (!videos.length) root.innerHTML = '<p class="muted">No videos in this channel.</p>';
  videos.forEach(video => {
    const label = document.createElement("label"); label.className = "video-item";
    const box = document.createElement("input"); box.type = "checkbox"; box.checked = state.selectedVideos.has(video.id); box.disabled = video.status === "transcribed" || video.status === "queued" || video.status === "processing";
    box.addEventListener("change", () => { box.checked ? state.selectedVideos.add(video.id) : state.selectedVideos.delete(video.id); updateSelection(); });
    const status = video.status === "transcribed" ? "Ready" : video.status === "queued" || video.status === "processing" ? "Queued" : video.status === "failed" ? "Error" : "Pending";
    label.append(box); const body = document.createElement("span"); body.className = "video-meta";
    body.innerHTML = `<strong>${escapeHtml(video.title)}</strong><small>${formatDuration(video.duration_seconds)} · ${status}</small>`; label.append(body); root.append(label);
  });
  updateSelection();
}

function renderJobs(jobs = []) {
  const root = $("#jobs"); if (!root) return; root.replaceChildren(); $("#job-count").textContent = jobs.filter(job => ["pending", "running"].includes(job.status)).length;
  if (!jobs.length) root.innerHTML = '<p class="muted">No jobs yet.</p>';
  jobs.slice(0, 8).forEach(job => {
    const row = document.createElement("div"); row.className = "job-item";
    const status = { pending: "Queued", running: "Processing", completed: "Done", failed: "Failed" }[job.status] || job.status;
    row.innerHTML = `<span class="status-dot ${escapeHtml(job.status)}"></span><span><strong>${escapeHtml(job.video_title)}</strong><small>${status} · estimated $${Number(job.estimated_cost_usd).toFixed(4)}</small></span>`; root.append(row);
  });
}

function emptyState() {
  return DEMO
    ? `<div class="empty-state wide"><div class="play-mark">▶</div><h2>Ask the talks anything</h2><p>Start with one of these or write your own.</p><div class="example-grid">${$("#example-questions").innerHTML}</div></div>`
    : '<div class="empty-state"><div class="play-mark">▶</div><h2>Your video library, searchable</h2><p>Add a channel, pick the videos to transcribe and approve the batch.</p></div>';
}

// Demo: once a conversation starts, clicking the empty composer offers the example questions not asked yet.
function unaskedExamples() {
  const asked = new Set(state.messages.filter(m => m.role === "user").map(m => m.content.trim()));
  return [...$("#example-questions").content.querySelectorAll(".example")].map(b => b.textContent.trim()).filter(q => !asked.has(q));
}
function fillExamplesMenu() {
  const left = unaskedExamples();
  $("#examples-menu").innerHTML = '<div class="menu-head"><p class="eyebrow">EXAMPLE QUESTIONS</p><button class="menu-close" type="button" aria-label="Close suggestions">×</button></div>'
    + left.map(q => `<button class="example menu-item" type="button">${escapeHtml(q)}</button>`).join("");
  return left.length > 0;
}
if (DEMO) {
  const input = $("#question"); const menu = $("#examples-menu");
  // Opens only on a click: the input also gets focus after every answer, and the list must not cover it.
  input.addEventListener("click", () => { menu.hidden = !(state.messages.length && !input.value.trim() && fillExamplesMenu()); });
  input.addEventListener("input", () => { if (input.value.trim()) menu.hidden = true; });
  input.addEventListener("blur", () => setTimeout(() => { menu.hidden = true; }, 150));
  menu.addEventListener("mousedown", event => event.preventDefault());
  // Close on × and also once a question is picked, so the list never covers the answer.
  menu.addEventListener("click", event => { if (event.target.closest(".menu-close, .example")) menu.hidden = true; });
}

function renderMessages() {
  const root = $("#messages"); root.replaceChildren();
  if (!state.messages.length && !state.pending) { root.innerHTML = emptyState(); return; }
  state.messages.forEach(message => {
    const bubble = document.createElement("article"); bubble.className = `message ${message.role}`;
    const label = document.createElement("span"); label.className = "message-label"; label.textContent = message.role === "user" ? "YOU" : "VIDEO RAG"; bubble.append(label);
    const text = document.createElement("div"); text.className = "message-text"; text.textContent = message.content; bubble.append(text);
    if (message.sources?.length) {
      const list = document.createElement("div"); list.className = "sources";
      message.sources.forEach(source => {
        // Web sources open at the cited moment; local recordings (audio:…) show the timestamp only.
        const href = sourceHref(source); const link = document.createElement(href ? "a" : "span");
        if (href) { link.href = href; link.target = "_blank"; link.rel = "noopener noreferrer"; }
        link.textContent = `[${source.id}] ${source.title}${source.timestamp_seconds != null ? ` · ${formatDuration(source.timestamp_seconds)}` : ""}`; list.append(link);
      });
      bubble.append(list);
    }
    const verified = message.verified ? " · grounding verified" : "";
    if (message.cost_usd != null) { const cost = document.createElement("small"); cost.className = "cost-label"; cost.textContent = `${message.cost_is_estimate ? "Estimated cost" : "Reported cost"}: $${Number(message.cost_usd).toFixed(6)}${verified}`; bubble.append(cost); }
    else if (message.cost_unavailable) { const cost = document.createElement("small"); cost.className = "cost-label"; cost.textContent = `OpenRouter did not report the cost${verified}`; bubble.append(cost); }
    root.append(bubble);
  });
  if (state.pending) { const wait = document.createElement("p"); wait.className = "thinking"; wait.textContent = "Searching the transcripts and checking the answer…"; root.append(wait); }
  root.scrollTop = root.scrollHeight;
}

function updateSelection() {
  if (DEMO) return;
  const videos = currentVideos(); const selected = videos.filter(video => state.selectedVideos.has(video.id));
  const estimate = selected.reduce((sum, video) => sum + Number(video.duration_seconds || 0) * 0.000003, 0);
  $("#selection-count").textContent = `${selected.length} video${selected.length === 1 ? "" : "s"}`;
  $("#selection-estimate").textContent = `ASR estimate: $${estimate.toFixed(4)}`;
  $("#approve-videos").disabled = !selected.length;
}

async function loadState() {
  const payload = await request("/api/state"); state.channels = payload.channels;
  if (state.selectedChannel && !state.channels.some(channel => channel.id === state.selectedChannel)) state.selectedChannel = null;
  renderChannels(); renderVideos(); renderJobs(payload.jobs);
}

async function refreshChannel(id) {
  try { await request(`/api/channels/${encodeURIComponent(id)}/refresh`, { method: "POST" }); await loadState(); toast("Channel refreshed. New videos wait for your approval."); }
  catch (error) { toast(error.message, true); }
}

on("#channel-form", "submit", async event => {
  event.preventDefault(); const button = event.submitter; button.disabled = true; button.textContent = "Reading…";
  try { const result = await request("/api/channels", { method: "POST", body: JSON.stringify({ url: $("#channel-url").value }) }); state.selectedChannel = result.channel.id; $("#channel-url").value = ""; await loadState(); toast("Channel added. Pick the videos and approve the transcription."); }
  catch (error) { toast(error.message, true); }
  finally { button.disabled = false; button.textContent = "Add"; }
});

on("#refresh-all", "click", async () => { for (const channel of state.channels) await refreshChannel(channel.id); });
on("#select-visible", "click", () => { currentVideos().filter(video => !["transcribed", "queued", "processing"].includes(video.status)).forEach(video => state.selectedVideos.add(video.id)); renderVideos(); });
on("#approve-videos", "click", async event => {
  const selected = currentVideos().filter(video => state.selectedVideos.has(video.id)); const cost = selected.reduce((sum, video) => sum + Number(video.duration_seconds || 0) * 0.000003, 0);
  if (!window.confirm(`Approve ${selected.length} videos? Transcription estimate: $${cost.toFixed(4)}. The batch stops if it exceeds the configured cap.`)) return;
  event.currentTarget.disabled = true;
  try { const result = await request("/api/ingestion/approve", { method: "POST", body: JSON.stringify({ video_ids: selected.map(video => video.id) }) }); state.selectedVideos.clear(); await loadState(); toast(`${result.queued} jobs queued. Estimate: $${Number(result.estimated_cost_usd).toFixed(4)}.`); }
  catch (error) { toast(error.message, true); }
  finally { updateSelection(); }
});

$("#chat-form").addEventListener("submit", async event => {
  event.preventDefault(); const input = $("#question"); const question = input.value.trim(); if (!question || state.pending) return;
  const send = $("#chat-form .send-button"); send.disabled = true; state.messages.push({ role: "user", content: question }); state.pending = true; renderMessages(); input.value = "";
  const scope = $("#chat-scope").value;
  const verify = $("#verify-faithfulness"); const jev = $("#use-jev");
  try {
    const result = await request("/api/chat", { method: "POST", body: JSON.stringify({ question, conversation_id: state.conversationId, channel_ids: scope === "all" ? [] : [scope], use_jev: jev ? jev.checked : false, verify_faithfulness: verify ? verify.checked : true }) });
    state.conversationId = result.conversation_id; localStorage.setItem("ragConversationId", result.conversation_id);
    state.messages.push({ role: "assistant", content: result.answer, sources: result.sources, cost_usd: result.cost_usd, cost_is_estimate: result.cost_is_estimate, cost_unavailable: result.cost_unavailable, verified: result.verified });
  } catch (error) { state.messages.push({ role: "assistant", content: `Could not answer: ${error.message}` }); }
  finally { state.pending = false; renderMessages(); send.disabled = false; input.focus(); }
});

// Delegated: the example buttons are drawn inside the chat's empty state and the composer's menu.
document.addEventListener("click", event => { const button = event.target.closest(".example"); if (!button) return; $("#question").value = button.textContent; $("#chat-form").requestSubmit(); });
$("#new-chat").addEventListener("click", () => { state.conversationId = null; state.messages = []; localStorage.removeItem("ragConversationId"); renderMessages(); });
$("#question").addEventListener("keydown", event => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); $("#chat-form").requestSubmit(); } });

function formatDuration(seconds) { const n = Number(seconds || 0); return `${Math.floor(n / 60)}:${String(n % 60).padStart(2, "0")}`; }
function escapeHtml(value) { return String(value).replace(/[&<>"']/g, ch => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[ch]); }

renderMessages();
loadState().then(async () => {
  if (state.conversationId) {
    try {
      const saved = await request(`/api/conversations/${encodeURIComponent(state.conversationId)}`);
      state.messages = saved.messages.map(message => ({ role: message.role, content: message.content,
        sources: message.scope?.sources || [], verified: message.scope?.verified || false,
        cost_is_estimate: message.scope?.cost_is_estimate || false,
        cost_unavailable: message.scope?.cost_unavailable || false, cost_usd: message.cost_usd }));
      renderMessages();
    } catch (_) { state.conversationId = null; localStorage.removeItem("ragConversationId"); }
  }
}).catch(error => toast(error.message, true));
if (!DEMO) window.setInterval(() => request("/api/jobs").then(payload => { renderJobs(payload.jobs); return loadState(); }).catch(() => {}), 5000);

function isWebUrl(url) { return /^https?:\/\//.test(String(url || "")); }
function sourceHref(source) {
  if (!isWebUrl(source.url)) return null;
  if (source.timestamp_seconds == null) return source.url;
  const youtube = /youtube\.com\/watch|youtu\.be\//.test(source.url);
  return source.url + (youtube ? (source.url.includes("?") ? "&" : "?") + `t=${source.timestamp_seconds}s` : `#t=${source.timestamp_seconds}`);
}

"use strict";

function parseMemo(memo) {
  let start = 0;
  let hasStart = false;
  let untilEnd = false;
  const ends = [];
  for (const [index, raw] of memo.split(/\r?\n/).entries()) {
    const line = raw.normalize("NFKC").trim();
    if (!line) continue;
    if (untilEnd) throw new Error("「最後まで」は最終行に入力してください。");
    const startLabel = /^(?:スタート|開始|start)\s*[:：]?\s*/i.exec(line);
    const numberLabel = /^\d+(?:\.\s+|\.(?=\d+:)|[)、]\s*)/;
    const value = startLabel ? line.slice(startLabel[0].length) : line.replace(numberLabel, "");
    if (!startLabel && value === "最後まで") {
      untilEnd = true;
      continue;
    }
    const invalid = () => new Error(`${index + 1} 行目の時刻を確認してください。`);
    if (!/^\d+(?::[0-5]\d){0,2}(?:\.\d+)?$/.test(value)) throw invalid();
    const seconds = value.split(":").reduce((total, part) => total * 60 + Number(part), 0);
    if (!Number.isFinite(seconds)) throw invalid();
    if (startLabel) {
      if (hasStart || ends.length) throw new Error("開始時刻は最初の行に1回だけ入力してください。");
      start = seconds;
      hasStart = true;
      continue;
    }
    if (seconds <= (ends.at(-1) ?? start)) {
      throw new Error(`${index + 1} 行目の終了時刻は、直前の時刻より後にしてください。`);
    }
    ends.push(seconds);
  }
  return { start, ends, untilEnd };
}

function buildSegments({ start, ends, untilEnd }, duration) {
  if (start >= duration || ends.at(-1) > duration) {
    throw new Error("メモの時刻が動画の長さを超えています。");
  }
  if (untilEnd && ends.at(-1) === duration) {
    throw new Error("「最後まで」の直前の時刻が動画の末尾と同じです。");
  }
  const boundaries = untilEnd || !ends.length ? [...ends, duration] : ends;
  return boundaries.map((end, index) => ({
    start: boundaries[index - 1] ?? start,
    end,
  }));
}

function formatTime(seconds) {
  const [integer, decimals] = seconds.toFixed(3).split(".");
  const whole = Number(integer);
  const fraction = decimals.replace(/0+$/, "");
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}${fraction ? "." + fraction : ""}`;
}

const byId = (id) => document.getElementById(id);
const video = byId("video");
const transcript = byId("transcript");
const transcriptLines = byId("transcript-lines");
const transcriptIndices = byId("transcript-indices");
const fileInput = byId("file");
const position = byId("position");
const list = byId("segments");
const play = byId("play");
const previous = byId("previous");
const next = byId("next");
const repeat = byId("repeat");
const speed = byId("speed");
const memoStatus = byId("memo-status");
const mediaStatus = byId("media-status");
let sourceUrl;
let memo = parseMemo("");
let segments = [];
let selected = 0;
let lowerBound = 0;
let frame = 0;

function syncTranscriptScroll() {
  const offset = `translateY(${-transcript.scrollTop}px)`;
  transcriptLines.style.transform = offset;
  transcriptIndices.style.transform = offset;
}

function renderTranscriptLines() {
  const lineCount = transcript.value.split("\n").length;
  transcriptLines.textContent = Array.from({ length: lineCount }, (_, index) => index + 1).join("\n");
  transcriptIndices.textContent = Array.from({ length: lineCount }, (_, index) => Math.floor(index / 6) + 1).join("\n");
  syncTranscriptScroll();
}

transcript.addEventListener("input", renderTranscriptLines);
transcript.addEventListener("scroll", syncTranscriptScroll);
transcript.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.altKey || event.ctrlKey || event.metaKey ||
      event.isComposing || event.keyCode === 229 || !segments.length) return;
  event.preventDefault();
  if (!event.repeat) play.click();
});
window.addEventListener("pageshow", renderTranscriptLines);

function setStatus(element, message, error = false) {
  element.textContent = message;
  element.dataset.error = String(error);
}

function renderPosition() {
  const segment = segments[selected];
  if (!segment) return;
  position.value = video.currentTime;
  byId("time").textContent = `${formatTime(video.currentTime)} / ${formatTime(segment.end)}`;
}

function seek(seconds) {
  video.currentTime = seconds;
  renderPosition();
}

function playVideo() {
  const url = sourceUrl;
  video.play().catch((error) => {
    if (url === sourceUrl && error.name !== "AbortError") {
      setStatus(mediaStatus, "動画を再生できませんでした。", true);
    }
  });
}

function applySpeed() {
  const rate = Number(speed.value);
  video.defaultPlaybackRate = rate;
  video.playbackRate = rate;
  const label = `${rate}倍速`;
  byId("speed-value").textContent = label;
  speed.setAttribute("aria-valuetext", label);
}

speed.addEventListener("input", applySpeed);

function selectSegment(index, autoplay = false) {
  const segment = segments[index];
  if (!segment) return;
  if (!autoplay) video.pause();
  selected = index;
  lowerBound = segment.start;
  position.min = lowerBound;
  position.max = segment.end;
  previous.disabled = index === 0;
  next.disabled = index === segments.length - 1;
  Array.from(list.querySelectorAll("button")).forEach((button, number) => {
    button.setAttribute("aria-current", String(number === index));
  });
  seek(segment.start);
  if (autoplay) playVideo();
}

function renderSegments() {
  byId("playback").disabled = !segments.length;
  byId("segment-empty").hidden = Boolean(segments.length);
  list.replaceChildren();
  segments.forEach(({ start, end }, index) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    const label = document.createElement("span");
    const range = document.createElement("span");
    label.textContent = `区間 ${index + 1}`;
    range.textContent = `${formatTime(start)} ～ ${formatTime(end)}`;
    button.append(label, range);
    button.addEventListener("click", () => selectSegment(index, true));
    item.append(button);
    list.append(item);
  });
  selectSegment(0);
}

function checkBoundary() {
  const segment = segments[selected];
  if (!segment || video.seeking || video.currentTime < segment.end) return;
  if (repeat.checked && (!video.paused || video.ended)) {
    seek(segment.start);
    if (video.paused) playVideo();
  } else if (!video.paused || video.currentTime > segment.end) {
    video.pause();
    seek(segment.end);
  }
}

function tick() {
  frame = 0;
  checkBoundary();
  renderPosition();
  if (!video.paused) frame = requestAnimationFrame(tick);
}

function applyMemo(candidate) {
  if (Number.isFinite(video.duration) && video.duration > 0) {
    const updated = buildSegments(candidate, video.duration);
    segments = updated;
    renderSegments();
  }
  memo = candidate;
  setStatus(memoStatus, segments.length ? `${segments.length} 区間を表示しています。` : "動画を読み込むと区切りが反映されます。");
}

byId("markers").addEventListener("submit", (event) => {
  event.preventDefault();
  try {
    applyMemo(parseMemo(byId("memo").value));
  } catch (error) {
    setStatus(memoStatus, error.message, true);
  }
});

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  if (!file) return;
  video.pause();
  if (sourceUrl) URL.revokeObjectURL(sourceUrl);
  segments = [];
  renderSegments();
  video.hidden = true;
  byId("empty").hidden = false;
  setStatus(mediaStatus, `${file.name} を読み込んでいます…`);
  // Some systems assign an unknown MIME type to QuickTime files named .MOVE.
  const media = /\.mov[e]?$/i.test(file.name) ? file.slice(0, file.size, "video/quicktime") : file;
  sourceUrl = URL.createObjectURL(media);
  video.src = sourceUrl;
});

video.addEventListener("loadedmetadata", () => {
  if (!Number.isFinite(video.duration) || video.duration <= 0) {
    setStatus(mediaStatus, "動画の長さを取得できませんでした。", true);
    return;
  }
  video.hidden = false;
  applySpeed();
  byId("empty").hidden = true;
  setStatus(mediaStatus, `${fileInput.files[0].name} · ${formatTime(video.duration)}`);
  try {
    applyMemo(memo);
  } catch (error) {
    segments = buildSegments(parseMemo(""), video.duration);
    renderSegments();
    setStatus(memoStatus, error.message, true);
  }
});

video.addEventListener("error", () => {
  segments = [];
  renderSegments();
  setStatus(mediaStatus, "動画を読み込めませんでした。ブラウザが動画の形式やコーデックに対応しているか確認してください。", true);
});

video.addEventListener("play", () => {
  play.textContent = "一時停止";
  if (!frame) frame = requestAnimationFrame(tick);
});
video.addEventListener("pause", () => {
  play.textContent = "再生";
  cancelAnimationFrame(frame);
  frame = 0;
});
video.addEventListener("timeupdate", () => {
  checkBoundary();
  renderPosition();
});
video.addEventListener("ended", checkBoundary);

play.addEventListener("click", () => {
  if (!video.paused) {
    video.pause();
    return;
  }
  const segment = segments[selected];
  if (video.currentTime >= segment.end) seek(segment.start);
  playVideo();
});
previous.addEventListener("click", () => selectSegment(selected - 1, true));
next.addEventListener("click", () => selectSegment(selected + 1, true));
byId("restart").addEventListener("click", () => selectSegment(selected, true));
position.addEventListener("input", () => seek(Number(position.value)));

function playOffset(offset) {
  const { end } = segments[selected];
  const target = Math.max(0, video.currentTime + offset);
  if (target >= end) {
    video.pause();
    seek(end);
    return;
  }
  lowerBound = Math.min(lowerBound, target);
  position.min = lowerBound;
  seek(target);
  playVideo();
}
byId("early").addEventListener("click", () => playOffset(-1));
byId("late").addEventListener("click", () => playOffset(1));

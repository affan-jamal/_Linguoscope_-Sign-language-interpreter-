import { Hold, toPieces } from "./composer.js";
import { Scene, toHand } from "./scene.js";
import { shape, Taught } from "./taught.js";

const LETTERS = [..."ABCDEFGHIKLMNOPQRSTUVWXY"];
const WORDS = ["Hi", "I Love You"];
const IDEAS = ["Thank You", "This", "Machine", "Food", "Z"];
const FRAME_GAP_MS = 40;
const RETRY_MS = 1000;
const FRAME_WIDTH = 640;
const TEACH_SHAPES = 24;
const SPELL_MS = 2600;
const CHECK = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="3" aria-hidden="true"><path pathLength="1" d="M4 13l5 5L20 6"/></svg>';

const $ = (id) => document.getElementById(id);
const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const calm = matchMedia("(prefers-reduced-motion: reduce)");
const video = $("video");
const frame = document.createElement("canvas");
// In main memory, because reading a picture back would wait for the graphics card to finish the hall.
const sketch = frame.getContext("2d", { willReadFrequently: true });

const taught = new Taught(safeStorage());
const tiles = new Map();
let scene = null;
let poses = {};
let hold = new Hold();
let entries = [];
let stream = null;
let recording = null;

function safeStorage() {
  try {
    return localStorage;
  } catch {
    return { getItem: () => null, setItem: () => { throw new Error("Storage is blocked"); } };
  }
}

/* Opening */

async function open() {
  let visited = false;
  try {
    visited = Boolean(sessionStorage.getItem("opened"));
    sessionStorage.setItem("opened", "yes");
  } catch {
    // Blocked storage only means that the opening plays in full again.
  }
  // The sun moves on as each part arrives, and on a first visit it never rushes past the name.
  const parts = [
    document.fonts.load("700 20px Commissioner"),
    fetch("poses.json").then((response) => response.json()).then((known) => (poses = known)),
    openHall(),
    fetch("healthz").catch(() => null),
    wait(visited || calm.matches ? 0 : 500),
    wait(visited || calm.matches ? 0 : 1100),
  ];
  let arrived = 0;
  const light = () => document.querySelector(".loader").style.setProperty("--sun", ++arrived / parts.length);
  await Promise.allSettled(parts.map((part) => part.then(light)));
  await wait(visited || calm.matches ? 60 : 380);
  document.body.classList.remove("loading");
  showTaught();
  spellWhileIdle();
}

async function openHall() {
  try {
    const hall = new Scene($("wall"), calm, showStill);
    await hall.ready();
    await document.fonts.load("640 100px Commissioner");
    scene = hall;
    new ResizeObserver(() => scene?.resize($("ledge").offsetHeight)).observe($("ledge"));
    new ResizeObserver(() => scene?.wake()).observe($("hall"));
  } catch (error) {
    console.info("Showing the still version:", error.message);
    showStill();
  }
}

/** The hall without a graphics card, or on one that is too slow for it. */
function showStill() {
  scene = null;
  $("wall").hidden = true;
  $("still").hidden = false;
}

function writeOnWall(word, progress, accepted) {
  scene?.write(word, progress, accepted);
  if (scene || $("still-letter").textContent === (word ?? "")) return;
  $("still-letter").textContent = word?.length === 1 ? word : "";
  $("still-hand").hidden = !word || !tiles.has(word) || taught.names.includes(word);
  if (!$("still-hand").hidden) $("still-hand").src = picture(word);
}

const mayShow = () => !stream && !recording && !document.hidden;

/** Until the camera is on, the cast shows how it works: a sign, the sun, a letter. */
async function spellWhileIdle() {
  const words = [..."HELLO", ...LETTERS, "I Love You"];
  for (let i = 0; ; i++) {
    const word = words[i % words.length];
    if (mayShow() && poses[word]) {
      scene?.show(toHand(poses[word]));
      writeOnWall(null, 0, false);
      await wait(520);
      for (const start = performance.now(); mayShow(); await wait(60)) {
        const progress = calm.matches ? 1 : Math.min(1, (performance.now() - start) / 1000);
        writeOnWall(word, progress, progress === 1);
        if (progress === 1) break;
      }
      // Someone who asked for less motion gets one still hand.
      if (calm.matches) while (mayShow()) await wait(500);
    }
    await wait(SPELL_MS - 1520);
  }
}

/* The collection below the hall */

const picture = (name) => `signs/${name.replaceAll(" ", "-")}.webp`;

const arriving = new IntersectionObserver((seen) => {
  seen.filter((entry) => entry.isIntersecting).forEach((entry, i) => {
    entry.target.style.setProperty("--wait", `${i * 45}ms`);
    entry.target.classList.add("here");
    arriving.unobserve(entry.target);
  });
}, { rootMargin: "0px 0px -8% 0px" });

function addTile(list, name, content, before = null) {
  const item = document.createElement("li");
  const tile = document.createElement("div");
  const label = document.createElement("span");
  tile.className = "niche";
  label.textContent = name;
  tile.innerHTML = CHECK;
  tile.prepend(label, ...content);
  item.append(tile);
  list.insertBefore(item, before);
  tiles.set(name, tile);
  arriving.observe(tile);
  return tile;
}

function showSigns() {
  for (const name of [...LETTERS, ...WORDS]) {
    const cast = new Image(360, 400);
    cast.alt = `Hand making the sign for ${name}`;
    cast.loading = "lazy";
    const tile = addTile($("letters"), name, [cast]);
    tile.classList.add("skeleton");
    cast.onload = cast.onerror = () => tile.classList.remove("skeleton");
    cast.src = picture(name);
  }
}

function showTaught() {
  for (const item of [...$("own").children].slice(0, -1)) item.remove();
  for (const name of taught.names) {
    const remove = document.createElement("button");
    remove.type = "button";
    remove.textContent = "Remove";
    remove.ariaLabel = `Remove ${name}`;
    remove.addEventListener("click", () => {
      taught.remove(name);
      tiles.delete(name);
      showTaught();
      $("teach-add").focus();
    });
    const cast = document.createElement("canvas");
    [cast.width, cast.height] = [360, 400];
    cast.ariaHidden = "true";
    const pose = taught.pose(name);
    if (scene && pose) scene.portrait(toHand(pose), cast);
    addTile($("own"), name, [cast, remove], $("own").lastElementChild);
  }
}

/* The text */

let pieces = [];

function showText(isNew = false) {
  pieces = toPieces(entries);
  $("text").replaceChildren(...pieces.map((piece, i) => {
    const span = document.createElement("span");
    span.textContent = piece;
    if (isNew && i === pieces.length - 1) span.className = "new";
    return span;
  }));
  $("text").scrollTop = $("text").scrollHeight;
  for (const id of ["space", "undo", "clear"]) $(id).disabled = !entries.length;
  $("speak").disabled = !pieces.join("").trim() || !("speechSynthesis" in window);
  // The day goes on while someone writes.
  if (scene) scene.hour = Math.min(1, entries.length / 14);
}

function add(sign) {
  entries.push(sign);
  showText(true);
  tiles.get(sign)?.classList.add("made");
  if (!calm.matches) flyToText(sign);
}

/** The accepted letter travels from the wall to the ledge. */
function flyToText(sign) {
  if (!scene) return;
  const from = scene.spot;
  const to = $("text").lastElementChild.getBoundingClientRect();
  const scale = (from.side * 0.62) / to.height;
  const copy = document.createElement("span");
  copy.className = "flying";
  copy.textContent = sign;
  copy.style.left = `${to.left}px`;
  copy.style.top = `${to.top}px`;
  document.body.append(copy);
  const left = from.left + (from.side - to.width * scale) / 2 - to.left;
  const top = from.top + (from.side - to.height * scale) / 2 - to.top;
  copy.animate(
    [{ transform: `translate(${left}px, ${top}px) scale(${scale})`, opacity: 0 }, { opacity: 1, offset: 0.25 }, { transform: "none", opacity: 1 }],
    { duration: 560, easing: "cubic-bezier(0.77, 0, 0.175, 1)" },
  ).finished.finally(() => copy.remove());
}

function speak() {
  if (speechSynthesis.speaking) {
    speechSynthesis.cancel();
    return;
  }
  // Lower case, because some voices spell out words written in capitals.
  const speech = new SpeechSynthesisUtterance(pieces.join("").toLowerCase());
  const spans = [...$("text").children];
  const during = (isOn) => {
    $("speak").classList.toggle("speaking", isOn);
    $("speak-label").textContent = isOn ? "Stop" : "Read aloud";
    if (!isOn) for (const span of spans) span.classList.remove("spoken");
  };
  speech.onstart = () => during(true);
  speech.onend = speech.onerror = () => during(false);
  speech.onboundary = ({ charIndex }) => {
    let end = 0;
    for (const span of spans) {
      end += span.textContent.length;
      span.classList.toggle("spoken", end <= charIndex);
    }
  };
  speechSynthesis.speak(speech);
}

const actions = {
  speak,
  space() {
    if (entries.at(-1) !== " ") entries.push(" ");
    showText();
  },
  undo() {
    entries.pop();
    showText();
  },
  clear() {
    entries = [];
    showText();
  },
};
const keys = { r: "speak", " ": "space", backspace: "undo", c: "clear" };

/* Reading the camera */

function setHint(message) {
  // A status region is read out on every write, so only write when it changes.
  if ($("hint").textContent !== message) $("hint").textContent = message;
}

function showSign(sign, progress) {
  if ($("sign").textContent !== (sign ?? "")) $("sign").textContent = sign ?? "";
  writeOnWall(sign, progress, progress === 1);
  for (const [name, tile] of tiles) tile.classList.toggle("now", name === sign);
}

/** The cast copies the hand the server read: the nearest one, mirrored like a mirror. */
function showHand(hands) {
  const aspect = video.videoWidth / video.videoHeight;
  const palm = (hand) => Math.hypot((hand[9][0] - hand[0][0]) * aspect, hand[9][1] - hand[0][1]);
  // shortcut: one cast on the wall. A second hand is still read for taught signs; add a cast when signs need both.
  const nearest = [...hands].sort((a, b) => palm(b) - palm(a))[0];
  if (!nearest) return scene?.show(null);
  scene?.show(toHand(nearest, aspect, true), [(0.5 - nearest[9][0]) * 0.7, (0.5 - nearest[9][1]) * 0.35]);
}

function showReading({ sign, hands }) {
  showHand(hands);
  if (recording) {
    record(hands);
    return;
  }
  // Nothing is written behind the open form.
  if (!$("teach").hidden) return;
  // A sign someone taught goes before the built-in ones, so they can replace a letter.
  const seen = taught.match(hands, video.videoWidth / video.videoHeight) ?? sign;
  const held = hold.update(seen, performance.now());
  showSign(held.sign, held.progress);
  if (held.accepted) add(held.sign);
  if (!hands.length && !held.sign) setHint("Show your hand to the camera.");
  else if (!held.sign) setHint("No sign recognised. Turn your palm to the camera.");
  else setHint(held.progress === 1 ? "Added. Lower your hand to repeat it." : "Hold still.");
}

async function readFrame() {
  frame.width = FRAME_WIDTH;
  frame.height = Math.round((FRAME_WIDTH * video.videoHeight) / video.videoWidth);
  sketch.drawImage(video, 0, 0, frame.width, frame.height);
  const picture = await new Promise((resolve) => frame.toBlob(resolve, "image/jpeg", 0.85));
  const response = await fetch("api/v1/recognise", {
    method: "POST",
    headers: { "Content-Type": "image/jpeg" },
    body: picture,
    signal: AbortSignal.timeout(10_000),
  });
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

async function run(active) {
  while (stream === active) {
    // One picture at a time, so a slow connection lowers the frame rate instead of queueing.
    if (!document.hidden && video.videoWidth) {
      try {
        const reading = await readFrame();
        if (stream === active) showReading(reading);
        $("camera").classList.remove("waiting");
      } catch (error) {
        console.error(error);
        if (stream === active) setHint("The server did not answer. Trying again.");
        await wait(RETRY_MS);
      }
    }
    await wait(FRAME_GAP_MS);
  }
}

const cameraErrors = {
  NotAllowedError: "The browser blocked the camera. Allow it in the address bar, then try again.",
  NotFoundError: "No camera found. Connect one, then try again.",
  NotReadableError: "Another app is using the camera. Close it, then try again.",
};

async function start() {
  if (stream) return;
  if (!navigator.mediaDevices) {
    $("note").textContent = "Browsers only open the camera on https:// or localhost addresses.";
    return;
  }
  $("start").disabled = true;
  $("camera").hidden = false;
  $("camera").classList.add("waiting");
  $("note").textContent = "Allow the camera in your browser.";
  try {
    const camera = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 960 } },
    });
    camera.getVideoTracks()[0].addEventListener("ended", stop);
    stream = camera;
    if (scene) scene.shares = true;
    video.srcObject = camera;
    await video.play();
    $("camera").classList.add("on");
    $("pitch").hidden = true;
    $("writing").hidden = false;
    writeOnWall(null, 0, false);
    scene?.show(null);
    setHint("Show your hand to the camera.");
    run(camera);
  } catch (error) {
    stop();
    $("note").textContent = cameraErrors[error.name] ?? `The camera did not start: ${error.message}`;
  } finally {
    $("start").disabled = false;
  }
}

function stop() {
  stream?.getTracks().forEach((track) => track.stop());
  stream = null;
  if (scene) scene.shares = false;
  hold = new Hold();
  if (recording) {
    recording = null;
    $("teach-start").disabled = false;
    $("teach-note").textContent = "The camera is off. Press Record to start again.";
  }
  showSign(null, 0);
  $("camera").classList.remove("on", "waiting");
  $("camera").hidden = true;
  $("pitch").hidden = false;
  $("writing").hidden = true;
  $("note").textContent = "Pictures go to this server to be read and are never saved.";
}

/* Teaching */

function openTeach() {
  hold = new Hold();
  showSign(null, 0);
  $("teach").hidden = false;
  document.body.classList.add("teaching");
  $("teach-name").focus({ preventScroll: true });
  scrollTo({ top: 0, behavior: calm.matches ? "auto" : "smooth" });
}

function closeTeach() {
  recording = null;
  writeOnWall(null, 0, false);
  $("teach").hidden = true;
  document.body.classList.remove("teaching");
  $("teach-start").disabled = false;
}

async function teach(event) {
  event.preventDefault();
  const name = $("teach-name").value.trim();
  if (!name) return;
  $("teach-start").disabled = true;
  await start();
  if (!stream) {
    $("teach-note").textContent = $("note").textContent;
    $("teach-start").disabled = false;
    return;
  }
  const mine = { name, shapes: [], pose: null, isOn: false };
  recording = mine;
  for (const number of ["3", "2", "1"]) {
    writeOnWall(number, 1, false);
    await wait(800);
    if (recording !== mine) return;
  }
  $("teach-note").textContent = "Recording. Hold the sign and move your hand a little.";
  mine.isOn = true;
}

function record(hands) {
  if (!recording.isOn || !hands.length) return;
  const aspect = video.videoWidth / video.videoHeight;
  recording.shapes.push(shape(hands, aspect));
  recording.pose ??= hands[0].map(([x, y, z]) => [-x * aspect, y, z * aspect].map((v) => Math.round(v * 1000) / 1000));
  writeOnWall(recording.name, recording.shapes.length / TEACH_SHAPES, false);
  if (recording.shapes.length < TEACH_SHAPES) return;
  const { name, shapes, pose } = recording;
  const isKept = taught.set(name, shapes, pose);
  showTaught();
  writeOnWall(name, 1, true);
  recording = null;
  hold = new Hold();
  $("teach-name").value = "";
  $("teach-start").disabled = false;
  $("teach-note").textContent = isKept
    ? `Saved “${name}”. Close this and make the sign to try it.`
    : `“${name}” works until you leave. This browser does not allow saving.`;
}

/* Wiring */

for (const idea of IDEAS) {
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = idea;
  button.addEventListener("click", () => ($("teach-name").value = idea));
  $("ideas").append(button);
}
$("start").addEventListener("click", start);
$("stop").addEventListener("click", stop);
for (const id of ["teach-open", "teach-add"]) $(id).addEventListener("click", openTeach);
$("teach-close").addEventListener("click", closeTeach);
$("teach").addEventListener("submit", teach);
for (const [id, action] of Object.entries(actions)) $(id).addEventListener("click", action);
document.addEventListener("keydown", (event) => {
  if (event.ctrlKey || event.metaKey || event.altKey || event.repeat || event.target.closest("input")) return;
  if (event.key === "Escape" && !$("teach").hidden) closeTeach();
  // Space on a focused button or link has to press that.
  if (event.key === " " && event.target.closest("button, a")) return;
  const id = keys[event.key.toLowerCase()];
  if (!id || $(id).disabled) return;
  event.preventDefault();
  actions[id]();
});

showSigns();
open();

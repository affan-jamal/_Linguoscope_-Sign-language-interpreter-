// The hall: a painted wall in sunlight, a plaster hand in front of it and a letter cut into it.
// Everything is drawn by the graphics card from the 21 joints of one hand.

const WALL = -0.8; // How far the wall is behind the hand, where 1 is the length of a palm.
const RADII = [
  0.17, 0.175, 0.158, 0.14, 0.112, 0.142, 0.134, 0.12, 0.1, 0.146, 0.138, 0.124, 0.104, 0.142, 0.132, 0.118, 0.098,
  0.126, 0.112, 0.1, 0.084,
];
const BONES = 26;
const SHADOW_SIDE = 144;

const VERTEX = `#version 300 es
in vec2 corner; void main() { gl_Position = vec4(corner, 0., 1.); }`;

const COMMON = `#version 300 es
precision highp float; precision highp sampler2D;
uniform vec2 size, origin, stretch; uniform float unit; uniform vec3 toSun; out vec4 colour;
const float WALL = ${WALL.toFixed(2)};
vec2 place() { return (gl_FragCoord.xy * stretch - origin) / unit; }`;

// A hand is a chain of rounded bones that melt into each other.
const HAND = `
uniform vec4 from[${BONES}], to[${BONES}]; uniform float melt[${BONES}];
float map(vec3 p) {
  float d = 9.;
  for (int i = 0; i < ${BONES}; i++) {
    vec3 q = p - from[i].xyz, b = to[i].xyz - from[i].xyz; float along = clamp(dot(q, b) / dot(b, b), 0., 1.);
    float e = length(q - b * along) - mix(from[i].w, to[i].w, along), h = max(melt[i] - abs(d - e), 0.) / melt[i];
    d = min(d, e) - h * h * melt[i] * .25;
  }
  return d;
}
float sunlight(vec3 p, float hardness, int steps) {
  float s = 1., t = .04;
  for (int i = 0; i < steps; i++) { float h = map(p + toSun * t); s = min(s, hardness * h / t); t += clamp(h, .03, .3); if (s < .01 || t > 4.) break; }
  s = clamp(s, 0., 1.); return s * s * (3. - 2. * s);
}`;

// Sun that came through a tall window. "pane" is left, right, bottom and top of the light on the wall.
const WINDOW = `
uniform vec4 pane; uniform vec3 sun, shade, paint; uniform float bars;
float window(vec3 p) {
  vec2 q = p.xy - toSun.xy / toSun.z * (p.z - WALL); q.x += .16 * (q.y - pane.w);
  vec2 low = smoothstep(vec2(-.035), vec2(.035), q - pane.xz), high = smoothstep(vec2(.035), vec2(-.035), q - pane.yw);
  vec2 bar = abs(mod(vec2(q.x - pane.x, pane.w - q.y) + vec2(.5), vec2(1., .98)) - vec2(.5)); bar.x = q.x - pane.x < .5 ? 1. : bar.x; bar.y = pane.w - q.y < .5 ? 1. : bar.y;
  vec2 open = smoothstep(vec2(.02), vec2(.062), bar); return low.x * low.y * high.x * high.y * mix(1. - .88 * bars, 1., open.x * open.y);
}
vec3 finish(vec3 c) { c = c / (1. + c * .28) * 1.18; return pow(clamp(c, 0., 1.), vec3(1. / 2.2)); }`;

// Unevenness of the plaster, made once: tone, grain and slope. It repeats without a seam.
const GRAIN = `
float hash(vec2 p, float n) { p = mod(p, n); p = fract(p * vec2(.1234, .4562) + .37); p += dot(p, p + 45.32); return fract(p.x * p.y * 95.4); }
float noise(vec2 p, float n) { vec2 i = floor(p), f = fract(p); f = f * f * (3. - 2. * f); return mix(mix(hash(i, n), hash(i + vec2(1, 0), n), f.x), mix(hash(i + vec2(0, 1), n), hash(i + 1., n), f.x), f.y); }
float cloud(vec2 p, float n) { float s = 0., a = .5; for (int i = 0; i < 5; i++) { s += a * noise(p * n, n); n *= 2.; a *= .5; } return s; }
void main() { vec2 p = gl_FragCoord.xy / size; float e = 1.5 / size.x;
  colour = vec4(cloud(p, 9.), cloud(p, 84.), .5 + 3.2 * (cloud(p + vec2(e, 0.), 44.) - cloud(p - vec2(e, 0.), 44.)), .5 + 3.2 * (cloud(p + vec2(0., e), 44.) - cloud(p - vec2(0., e), 44.))); }`;

const SHADOW = `${HAND}
void main() { colour = vec4(sunlight(vec3(place(), WALL), 7., 26), 0., 0., 1.); }`;

const ROOM = `${WINDOW}
uniform sampler2D grain, shadow, letter; uniform vec3 spot; uniform float cut, ink, ledge, glow;
const vec3 INK = vec3(.012, .0085, .0025);
void main() {
  vec2 p = place(); vec4 g = texture(grain, p * .24);
  if (gl_FragCoord.y < ledge) { // The plaster ledge in front of the hand.
    float top = (ledge - gl_FragCoord.y) / unit, s = window(vec3(p, 1.)); vec3 c = vec3(.84, .825, .785) * (.95 + .1 * (g.g - .5) + .07 * (g.r - .5));
    c *= shade * .74 + sun * .4 * s; c += vec3(.2) * smoothstep(.03, .0, top); colour = vec4(finish(c), 1.); return;
  }
  vec3 n = normalize(vec3((g.ba - .5) * -.3, 1.)); vec2 t = (p - spot.xy) / spot.z + .5; float inside = 0., deep = 0.;
  if (cut > 0. && t.x > 0. && t.x < 1. && t.y > 0. && t.y < 1.) {
    t.y = 1. - t.y; float e = 1.5 / 512.; deep = texture(letter, t).r; inside = smoothstep(.0008, .004, deep);
    vec2 s = vec2(texture(letter, t + vec2(e, 0.)).r - texture(letter, t - vec2(e, 0.)).r, texture(letter, t - vec2(0., e)).r - texture(letter, t + vec2(0., e)).r) / (2. * e);
    n = normalize(mix(n, normalize(vec3(s * 1.05 * cut, 1.)), inside));
  }
  float lit = window(vec3(p, WALL)), clear = mix(1., texture(shadow, gl_FragCoord.xy / size).r, step(.001, lit));
  vec3 base = paint * (.86 + .3 * (g.r - .5) + .14 * (g.g - .5)); base = mix(base, INK, inside * ink * .86);
  float corner = smoothstep(4.2, .4, length(p * vec2(.62, .9))), low = smoothstep(0., .5, (gl_FragCoord.y - ledge) / unit);
  vec3 c = base * (shade * (.46 + .36 * corner) * mix(.7, 1., low) * (.75 + .25 * n.y) * mix(1., .6, inside * cut * smoothstep(0., .08, deep)) + sun * max(dot(n, toSun), 0.) * lit * clear * (1.9 + glow));
  colour = vec4(finish(c), 1.);
}`;

const CAST = `${HAND}${WINDOW}
uniform sampler2D grain; uniform float ledge, glow; uniform vec2 depth;
void main() {
  if (gl_FragCoord.y < ledge) discard;
  vec2 at = place(); vec3 p; float t = 0., near = 1., d; bool hit = false;
  for (int i = 0; i < 40; i++) { p = vec3(at, depth.y - t); d = map(p); near = min(near, d); if (d < .003) { hit = true; break; } t += d * .95; if (depth.y - t < depth.x) break; }
  float edge = hit ? 1. : clamp(1. - near * unit / 1.3, 0., 1.); if (edge <= 0.) discard; if (!hit) p.z = 0.;
  vec3 n = vec3(0.); for (int i = 0; i < 4; i++) { vec3 e = .5773 * (2. * vec3(float(((i + 3) >> 1) & 1), float((i >> 1) & 1), float(i & 1)) - 1.); n += e * map(p + e * .005); } n = normalize(n);
  float open = 0.; for (int i = 1; i < 5; i++) { float h = .012 + .028 * float(i * i); open += (h - map(p + n * h)) / h / float(i + 1); } open = clamp(1. - .66 * open, 0., 1.);
  float facing = max(dot(n, toSun), 0.), lit = window(p), s = facing * lit > .002 ? sunlight(p + n * .012, 10., 16) : 0.;
  vec3 plaster = vec3(.93, .915, .87) * (.965 + .09 * (texture(grain, p.xy * .5).g - .5));
  vec3 c = plaster * (shade * (.46 + .18 * n.y + .16 * n.z) * mix(.42, 1., open) + paint * .5 * max(.25 - n.z * .3 - n.x * toSun.x * .5, 0.) * open + sun * facing * s * lit * (1.25 + glow * .5));
  colour = vec4(finish(c) * edge, edge);
}`;

const linear = (hex) => [1, 3, 5].map((i) => (parseInt(hex.slice(i, i + 2), 16) / 255) ** 2.2);
const mix = (a, b, t) => a.map((v, i) => v + (b[i] - v) * t);
const NOON = { sun: linear("#fff0cc"), toSun: [0.62, 0.5, 0.8] };
const EVENING = { sun: linear("#ffd092"), toSun: [0.8, 0.3, 0.72] };

const add = (a, b, s = 1) => a.map((v, i) => v + b[i] * s);
const unitOf = (v) => add([0, 0, 0], v, 1 / (Math.hypot(...v) || 1));
const middle = (points) => points.reduce((sum, p) => add(sum, p, 1 / points.length), [0, 0, 0]);
const KNUCKLES = [5, 9, 13, 17];

/** Joints as the server or poses.json give them, turned into a hand of standard size around its palm. */
export function toHand(joints, aspect = 1, mirrored = false) {
  const points = joints.map(([x, y, z]) => [(mirrored ? -x : x) * aspect, -y, -z * aspect]);
  const palm = Math.hypot(...add(points[9], points[0], -1)) || 1;
  const box = [0, 1].map((axis) => (Math.min(...points.map((p) => p[axis])) + Math.max(...points.map((p) => p[axis]))) / 2);
  // Between the palm and the middle of the fingers, so an opening hand does not jump.
  const centre = middle([middle([0, ...KNUCKLES].map((i) => points[i])), [...box, points[9][2]]]);
  return points.map((p) => add(p, centre, -1).map((v) => v / palm));
}

/** The bones of a hand, with the forearm that carries it, ready for the graphics card. */
function skeleton(hand, [dx, dy]) {
  const at = hand.map(([x, y, z]) => [x + dx, y + dy, z]);
  const [from, to, melt] = [[], [], []];
  const bone = (a, b, r, s, k) => { from.push(...a, r); to.push(...b, s); melt.push(k); };
  const wrist = at[0];
  const down = unitOf(add(wrist, middle(KNUCKLES.map((i) => at[i])), -1));
  const side = unitOf([down[1], -down[0], 0]);
  bone(wrist, at[5], 0.15, 0.125, 0.16);
  bone(wrist, at[9], 0.16, 0.13, 0.16);
  bone(wrist, at[13], 0.16, 0.124, 0.16);
  bone(wrist, at[17], 0.15, 0.11, 0.16);
  bone(wrist, at[1], 0.15, 0.17, 0.14);
  bone(at[1], at[2], 0.185, 0.152, 0.13);
  bone(add(at[1], add(at[2], at[1], -1), 0.7), add(wrist, add(at[5], wrist, -1), 0.72), 0.11, 0.1, 0.2);
  bone(at[5], at[17], 0.13, 0.115, 0.1);
  // Forearms hang, so the arm of a hand that points sideways still comes from below.
  const elbow = add(wrist, unitOf(down[1] < 0.3 ? add(down, [0, -0.45, 0]) : down), 4);
  for (const s of [0.07, -0.07]) bone(add(wrist, side, s), add(elbow, side, s * 1.8), 0.14, 0.2, 0.14);
  for (const f of KNUCKLES) bone(at[f], at[f + 1], RADII[f], RADII[f + 1], 0.06);
  bone(at[2], at[3], RADII[2], RADII[3], 0.035);
  bone(at[3], at[4], RADII[3], RADII[4], 0.014);
  for (const f of KNUCKLES) {
    bone(at[f + 1], at[f + 2], RADII[f + 1], RADII[f + 2], 0.03);
    bone(at[f + 2], at[f + 3], RADII[f + 2], RADII[f + 3], 0.014);
  }
  bone(at[9], at[13], 0.13, 0.12, 0.08);
  bone(at[5], at[9], 0.13, 0.13, 0.08);
  return { from, to, melt, at };
}

/** How deep each point of a word lies inside its strokes: the wall is cut along this. */
function carve(text, side = 512) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = side;
  const context = canvas.getContext("2d", { willReadFrequently: true });
  const lines = text.split(" ");
  const font = (px) => (context.font = `640 ${px}px Commissioner`);
  font(100);
  const widest = Math.max(...lines.map((line) => context.measureText(line).width));
  const px = Math.min(text.length > 1 ? 210 : 470, (side * 0.92 * 100) / widest, (side * 0.9) / lines.length);
  font(px);
  lines.forEach((line, i) => {
    const m = context.measureText(line);
    const [left, right, up, low] = [m.actualBoundingBoxLeft, m.actualBoundingBoxRight, m.actualBoundingBoxAscent, m.actualBoundingBoxDescent];
    const middleOfLine = side / 2 + (i - (lines.length - 1) / 2) * px;
    context.fillText(line, (side - right + left) / 2, lines.length > 1 ? middleOfLine + px * 0.35 : (side + up - low) / 2);
  });
  const filled = context.getImageData(0, 0, side, side).data;
  const far = new Float64Array(side * side);
  for (let i = 0; i < far.length; i++) far[i] = filled[i * 4 + 3] > 127 ? 1e9 : 0;
  // Exact distances in two passes, first along the columns, then along the rows (Felzenszwalb).
  const v = new Int32Array(side);
  const z = new Float64Array(side + 1);
  const line = new Float64Array(side);
  const pass = (start, step) => {
    for (let i = 0; i < side; i++) line[i] = far[start + i * step];
    let k = 0;
    v[0] = 0; z[0] = -Infinity; z[1] = Infinity;
    for (let q = 1; q < side; q++) {
      let s = (line[q] + q * q - line[v[k]] - v[k] * v[k]) / (2 * (q - v[k]));
      while (s <= z[k]) { k--; s = (line[q] + q * q - line[v[k]] - v[k] * v[k]) / (2 * (q - v[k])); }
      v[++k] = q; z[k] = s; z[k + 1] = Infinity;
    }
    k = 0;
    for (let q = 0; q < side; q++) { while (z[k + 1] < q) k++; far[start + q * step] = (q - v[k]) ** 2 + line[v[k]]; }
  };
  for (let i = 0; i < side; i++) pass(i, side);
  for (let i = 0; i < side; i++) pass(i * side, 1);
  return Float32Array.from(far, (value) => Math.sqrt(value) / side);
}

export class Scene {
  #gl; #canvas; #programs; #textures = {}; #target; #calm; #carved = new Map();
  #hand = null; #goal = null; #height = -3.4; #drift = [0, 0]; #driftGoal = [0, 0];
  #letter = null; #next = null; #cut = 0; #ink = 0; #inked = false; #hold = 0; #holdGoal = 0; #hour = 0; #hourGoal = 0; #glow = 0;
  /** Set while camera pictures are read. They need the graphics card too, so the hall then draws less often. */
  shares = false;
  #last = 0; #running = false; #visible = true; #quality = 1; #slow = 0; #ledge = 0; #lost;

  /** Throws when the browser has no graphics card to draw with. */
  constructor(canvas, calm, lost) {
    this.#canvas = canvas;
    this.#calm = calm;
    this.#lost = lost;
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, powerPreference: "high-performance", failIfMajorPerformanceCaveat: true });
    if (!gl) throw new Error("No WebGL 2");
    this.#gl = gl;
    canvas.addEventListener("webglcontextlost", () => lost());
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    // All four are handed over first and asked about later, so the browser can compile them side by side.
    this.#programs = Object.fromEntries(Object.entries({ grain: GRAIN, shadow: SHADOW, room: ROOM, cast: CAST }).map(([name, body]) => {
      const program = gl.createProgram();
      for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, COMMON + body]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, source);
        gl.compileShader(shader);
        gl.attachShader(program, shader);
      }
      gl.bindAttribLocation(program, 0, "corner");
      gl.linkProgram(program);
      return [name, { program, places: new Map() }];
    }));
  }

  async ready() {
    const gl = this.#gl;
    const parallel = gl.getExtension("KHR_parallel_shader_compile");
    for (const { program } of Object.values(this.#programs)) {
      while (parallel && !gl.getProgramParameter(program, parallel.COMPLETION_STATUS_KHR) && !gl.isContextLost()) await new Promise((next) => setTimeout(next, 30));
      if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(`Shader: ${gl.getProgramInfoLog(program)} ${gl.getAttachedShaders(program).map((s) => gl.getShaderInfoLog(s))}`);
    }
    this.#textures.grain = this.#texture(gl.RGBA8, 1024, 1024, gl.RGBA, gl.UNSIGNED_BYTE, null, gl.REPEAT);
    this.#target = gl.createFramebuffer();
    this.#into(this.#textures.grain, 1024, 1024);
    this.#draw("grain", { size: [1024, 1024] });
    gl.bindTexture(gl.TEXTURE_2D, this.#textures.grain);
    gl.generateMipmap(gl.TEXTURE_2D);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    this.#textures.shadow = this.#texture(gl.RGBA8, SHADOW_SIDE, SHADOW_SIDE, gl.RGBA, gl.UNSIGNED_BYTE, null);
    this.#textures.letter = this.#texture(gl.R16F, 512, 512, gl.RED, gl.FLOAT, null);
    new IntersectionObserver(([entry]) => { this.#visible = entry.isIntersecting; this.wake(); }).observe(this.#canvas);
    document.addEventListener("visibilitychange", () => this.wake());
  }

  /** The height of the ledge in CSS pixels. */
  resize(ledge) {
    this.#ledge = ledge;
    this.wake();
  }

  /** A hand from toHand(), and where it is in the picture. Without one the arm goes down behind the ledge. */
  show(hand, drift = [0, 0]) {
    if (hand) this.#hand ??= hand.map((p) => [...p]);
    this.#goal = hand;
    this.#driftGoal = drift;
    this.wake();
  }

  /** The word on the wall, how much of it the sun has reached, and whether it is accepted. */
  write(word, progress, accepted) {
    this.#next = word || null;
    this.#holdGoal = word ? progress : 0;
    if (accepted && !this.#inked) this.#glow = 1;
    this.#inked = accepted;
    this.wake();
  }

  /** 0 is noon, 1 is evening. */
  set hour(value) {
    this.#hourGoal = value;
    this.wake();
  }

  /** Where the letter is on the page, for things that fly out of it. */
  get spot() {
    const { unit, origin, letter, box } = this.#layout(1);
    const side = letter[2] * unit;
    return { left: box.left + origin[0] + letter[0] * unit - side / 2, top: box.top + box.height - origin[1] - letter[1] * unit - side / 2, side };
  }

  wake() {
    if (this.#running || !this.#visible || document.hidden || !this.#textures.letter) return;
    this.#running = true;
    this.#last = performance.now();
    requestAnimationFrame((now) => this.#frame(now));
  }

  /** A still picture of one hand, for signs that people teach. */
  portrait(hand, canvas) {
    const { width, height } = canvas;
    const old = [this.#canvas.width, this.#canvas.height];
    [this.#canvas.width, this.#canvas.height] = [width, height];
    const unit = height / 2.95;
    // The name stands at the top, so a long finger moves the hand down.
    const middleLine = Math.min(height * 0.45, height * 0.79 - Math.max(...hand.map((p) => p[1])) * unit);
    this.#render({ width, height, unit, origin: [width * 0.54, middleLine], ledge: 0, letter: [0, 0, 1], pane: [-9, 9, -9, 9], bars: 0 }, skeleton(hand, [0, 0]), { cut: 0, ink: 0, glow: 0, hour: 0 });
    canvas.getContext("2d").drawImage(this.#canvas, 0, 0);
    [this.#canvas.width, this.#canvas.height] = old;
    this.wake();
  }

  #layout(scale) {
    const box = this.#canvas.getBoundingClientRect();
    const [width, height, ledge] = [box.width * scale, box.height * scale, this.#ledge * scale];
    const wall = height - ledge;
    const aspect = width / wall;
    const wide = aspect > 1.15;
    // Units are palm lengths. Wide windows put hand and letter side by side, tall ones the letter above the hand.
    const unit = wall / (wide ? Math.max(3.25, 6.2 / aspect) : Math.max(4.15, 2.75 / aspect));
    const [halfWide, half] = [width / unit / 2, wall / unit / 2];
    const head = half - (70 * scale) / unit;
    const letter = wide ? [0.72, head - 1.35, 2.62] : [-halfWide + 1.12, head - 0.93, 1.9];
    const place = wide ? [-1.28, -0.12] : [Math.min(0.28, halfWide - 1.1), -half + 1.42];
    const left = wide ? Math.max(-halfWide - 1, -3.3) : -halfWide - 1;
    return { box, width, height, unit, ledge, letter, place, origin: [width / 2, ledge + wall / 2], wide, left, head, halfWide, low: -half - 2.4 };
  }

  #frame(now) {
    // Fast screens would ask for 165 frames a second, which nobody sees and every battery feels.
    if (now - this.#last < (this.shares ? 28 : 14)) { requestAnimationFrame((next) => this.#frame(next)); return; }
    this.#running = false;
    if (!this.#visible || document.hidden || this.#gl.isContextLost()) return;
    const passed = Math.min(90, Math.max(1, now - this.#last));
    this.#last = now;
    const calm = this.#calm.matches;
    const toward = (ms) => (calm ? 1 : 1 - Math.exp(-passed / ms));
    let moving = false;
    const glide = (value, goal, ms, close = 0.002) => {
      const left = goal - value;
      if (Math.abs(left) < close) return goal;
      moving = true;
      return value + left * toward(ms);
    };
    const { width: boxWidth, height: boxHeight } = this.#canvas.getBoundingClientRect();
    const scale = Math.min(devicePixelRatio, 1.5) * this.#quality;
    const size = [Math.round(boxWidth * scale), Math.round(boxHeight * scale)];
    if (!size[0] || !size[1]) return;
    if (this.#canvas.width !== size[0] || this.#canvas.height !== size[1]) [this.#canvas.width, this.#canvas.height] = size;
    const layout = this.#layout(scale);

    if (this.#hand && this.#goal) this.#hand.forEach((p, i) => p.forEach((v, axis) => (p[axis] = glide(v, this.#goal[i][axis], 75))));
    this.#drift = this.#drift.map((v, i) => glide(v, this.#driftGoal[i], 140));
    this.#height = glide(this.#height, this.#goal ? 0 : -3.4, this.#goal ? 260 : 420, 0.004);
    // A cut letter is filled in again before the next one is cut.
    if (this.#letter !== this.#next) {
      this.#cut = glide(this.#cut, 0, 45, 0.03);
      if (this.#cut === 0) { this.#letter = this.#next; this.#ink = this.#hold = 0; if (this.#letter) this.#load(this.#letter); }
      moving = true;
    } else if (this.#letter) this.#cut = glide(this.#cut, 1, 110);
    const isSettled = this.#letter === this.#next;
    this.#ink = glide(this.#ink, isSettled && this.#inked ? 1 : 0, 90, 0.01);
    this.#hold = glide(this.#hold, isSettled ? this.#holdGoal : 0, 60);
    this.#glow = glide(this.#glow, 0, 260, 0.01);
    this.#hour = glide(this.#hour, this.#hourGoal, 900, 0.004);

    const reach = this.#hold;
    // While a sign is held the window opens further, until the sun has crossed the whole letter.
    const pane = layout.wide
      ? [layout.left, -0.48 + reach * 2.55, layout.low, layout.head]
      : [layout.left, layout.halfWide + 2, layout.low, layout.letter[1] - 0.9 + reach * 1.86];
    this.#render({ ...layout, pane }, this.#hand && this.#height > -3.3 ? skeleton(this.#hand, add([...layout.place, 0], [this.#drift[0], this.#drift[1] + this.#height, 0])) : null, { cut: this.#cut, ink: this.#ink, glow: this.#glow, hour: this.#hour });

    // Too slow for this device: draw fewer pixels, and give up when even that does not help.
    if (passed > 45) this.#slow++;
    else this.#slow = Math.max(0, this.#slow - 0.5);
    if (this.#slow > 14) {
      this.#slow = 0;
      if (this.#quality <= 0.4) { this.#lost(); return; }
      this.#quality *= 0.8;
    }
    if (moving) { this.#running = true; requestAnimationFrame((next) => this.#frame(next)); }
  }

  #render({ width, height, unit, origin, ledge, letter, pane, bars = 1 }, bones, { cut, ink, glow, hour }) {
    const gl = this.#gl;
    const shared = {
      size: [width, height], stretch: [1, 1], origin, unit, ledge, pane, bars, glow, cut, ink, spot: letter,
      toSun: unitOf(mix(NOON.toSun, EVENING.toSun, hour)), sun: mix(NOON.sun, EVENING.sun, hour), shade: linear("#c4cbe0"), paint: linear("#cb9c2c"), grain: 0, shadow: 1, letter: 2,
    };
    const hand = bones && { from: bones.from, to: bones.to, melt: bones.melt };
    this.#into(this.#textures.shadow, SHADOW_SIDE, SHADOW_SIDE);
    gl.clearColor(1, 1, 1, 1);
    gl.clear(gl.COLOR_BUFFER_BIT);
    // The shadow is soft, so a small picture of it is enough.
    if (hand) this.#draw("shadow", { ...shared, ...hand, stretch: [width / SHADOW_SIDE, height / SHADOW_SIDE] });
    this.#into(null, width, height);
    ["grain", "shadow", "letter"].forEach((name, i) => { gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, this.#textures[name]); });
    this.#draw("room", shared);
    if (!hand) return;
    const xs = bones.at.map((p) => p[0]);
    const ys = bones.at.map((p) => p[1]);
    const zs = bones.at.map((p) => p[2]);
    const [left, right, top] = [Math.min(...xs) - 1.1, Math.max(...xs) + 1.1, Math.max(...ys) + 0.24].map((v, i) => v * unit + origin[i === 2 ? 1 : 0]);
    gl.enable(gl.SCISSOR_TEST);
    gl.scissor(Math.floor(left), Math.floor(ledge), Math.ceil(right - left), Math.max(0, Math.ceil(top - ledge)));
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    this.#draw("cast", { ...shared, ...hand, depth: [Math.min(...zs) - 0.3, Math.max(...zs) + 0.3] });
    gl.disable(gl.BLEND);
    gl.disable(gl.SCISSOR_TEST);
  }

  #draw(name, values) {
    const gl = this.#gl;
    const { program, places } = this.#programs[name];
    gl.useProgram(program);
    for (const [key, value] of Object.entries(values)) {
      if (!places.has(key)) places.set(key, gl.getUniformLocation(program, key));
      const place = places.get(key);
      if (!place) continue;
      if (key === "from" || key === "to") gl.uniform4fv(place, value);
      else if (key === "melt") gl.uniform1fv(place, value);
      else if (key === "grain" || key === "shadow" || key === "letter") gl.uniform1i(place, value);
      else if (typeof value === "number") gl.uniform1f(place, value);
      else gl[`uniform${value.length}fv`](place, value);
    }
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  #texture(inside, width, height, format, type, data, wrap = this.#gl.CLAMP_TO_EDGE) {
    const gl = this.#gl;
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texImage2D(gl.TEXTURE_2D, 0, inside, width, height, 0, format, type, data);
    for (const [key, value] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, wrap], [gl.TEXTURE_WRAP_T, wrap]]) gl.texParameteri(gl.TEXTURE_2D, key, value);
    return texture;
  }

  #into(texture, width, height) {
    const gl = this.#gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, texture ? this.#target : null);
    if (texture) gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
    gl.viewport(0, 0, width, height);
  }

  #load(word) {
    if (!this.#carved.has(word)) this.#carved.set(word, carve(word));
    const gl = this.#gl;
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, this.#textures.letter);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 512, 512, gl.RED, gl.FLOAT, this.#carved.get(word));
  }
}

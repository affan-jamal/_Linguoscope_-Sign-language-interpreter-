// Signs people teach the app themselves. Only joint positions are kept, and only in this browser.
const KEY = "linguoscope.taught";
// The mean distance between joints, where 1 is the size of the hand. On recorded hands, 0.2 found
// 97% of the taught signs and mistook 0.1% of the others for one.
const LIMIT = 0.2;

/** The joints of all hands, from left to right, independent of place and size in the picture. */
export function shape(hands, aspect) {
  const joints = [...hands].sort((a, b) => a[0][0] - b[0][0]).flat().map(([x, y]) => [x * aspect, y]);
  const middle = [0, 1].map((axis) => joints.reduce((sum, joint) => sum + joint[axis], 0) / joints.length);
  const size = joints.reduce((sum, [x, y]) => sum + Math.hypot(x - middle[0], y - middle[1]), 0) / joints.length || 1;
  return joints.map(([x, y]) => [(x - middle[0]) / size, (y - middle[1]) / size].map((v) => Math.round(v * 1000) / 1000));
}

function distance(a, b) {
  if (a.length !== b.length) return Infinity;
  return a.reduce((sum, [x, y], i) => sum + Math.hypot(x - b[i][0], y - b[i][1]), 0) / a.length;
}

export class Taught {
  #storage;
  #signs = {};

  constructor(storage) {
    this.#storage = storage;
    try {
      this.#signs = JSON.parse(storage.getItem(KEY)) ?? {};
    } catch {
      // Storage can be blocked or damaged. The app then starts without taught signs.
    }
  }

  get names() {
    return Object.keys(this.#signs);
  }

  /** One recorded hand with depth, for its picture in the collection. */
  pose(name) {
    return this.#signs[name].pose;
  }

  /** Returns false when the browser could not keep the sign for the next visit. */
  set(name, shapes, pose = null) {
    this.#signs = { ...this.#signs, [name]: { shapes, pose } };
    return this.#save();
  }

  remove(name) {
    this.#signs = Object.fromEntries(Object.entries(this.#signs).filter(([key]) => key !== name));
    return this.#save();
  }

  match(hands, aspect) {
    if (!hands.length || !this.names.length) return null;
    const seen = shape(hands, aspect);
    let best = { name: null, far: LIMIT };
    for (const [name, { shapes }] of Object.entries(this.#signs)) {
      for (const known of shapes) {
        const far = distance(seen, known);
        if (far < best.far) best = { name, far };
      }
    }
    return best.name;
  }

  #save() {
    try {
      this.#storage.setItem(KEY, JSON.stringify(this.#signs));
      return true;
    } catch {
      return false;
    }
  }
}

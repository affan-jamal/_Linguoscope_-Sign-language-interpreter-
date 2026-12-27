const HOLD_MS = 800;
const GRACE_MS = 250;

/** Accepts a sign once it was held long enough, and again only after it was released. */
export class Hold {
  #sign = null;
  #since = 0;
  #seen = 0;
  #accepted = false;

  update(sign, now) {
    if (sign === this.#sign) {
      this.#seen = now;
    } else if (!this.#sign || now - this.#seen >= GRACE_MS) {
      this.#sign = sign;
      this.#since = this.#seen = now;
      this.#accepted = false;
    } // Otherwise it is a short misread, which neither shows nor starts the count again.
    if (!this.#sign) return { sign: null, progress: 0, accepted: false };
    const progress = Math.min(1, (now - this.#since) / HOLD_MS);
    const accepted = progress === 1 && sign === this.#sign && !this.#accepted;
    if (accepted) this.#accepted = true;
    return { sign: this.#sign, progress, accepted };
  }
}

/** The text of each entry. Letters join up into words; whole-word signs get spaces around them. */
export function toPieces(entries) {
  return entries.map((entry, i) => {
    const previous = entries[i - 1];
    const apart = previous && previous !== " " && entry !== " ";
    return apart && (entry.length > 1 || previous.length > 1) ? ` ${entry}` : entry;
  });
}

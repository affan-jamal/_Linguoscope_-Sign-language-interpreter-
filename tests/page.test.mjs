import assert from "node:assert/strict";
import { test } from "node:test";
import { Hold, toPieces } from "../app/static/composer.js";
import { toHand } from "../app/static/scene.js";
import { shape, Taught } from "../app/static/taught.js";

test("a sign counts once when held, and again only after it was released", () => {
  const hold = new Hold();
  assert.equal(hold.update("A", 0).accepted, false);
  assert.deepEqual(hold.update("A", 400), { sign: "A", progress: 0.5, accepted: false });
  assert.equal(hold.update("A", 800).accepted, true);
  assert.equal(hold.update("A", 5000).accepted, false);
  hold.update(null, 5300);
  hold.update("A", 5400);
  assert.equal(hold.update("A", 6200).accepted, true);
});

test("a short misread neither shows nor starts the count again, a longer change does", () => {
  const hold = new Hold();
  hold.update("A", 0);
  hold.update("A", 400);
  assert.equal(hold.update("S", 500).sign, "A");
  assert.equal(hold.update("A", 800).accepted, true);
  assert.equal(hold.update("S", 1100).sign, "S");
  assert.equal(hold.update("S", 1500).accepted, false);
});

test("letters join up and word signs get spaces", () => {
  assert.equal(toPieces(["Hi", "A", "B", "Thank You", " ", "C"]).join(""), "Hi AB Thank You C");
  assert.deepEqual(toPieces([]), []);
});

const hand = (bend = 0) => Array.from({ length: 21 }, (_, i) => [0.4 + 0.01 * (i % 5), 0.6 - 0.02 * i + bend * (i % 3)]);
const moved = (joints, by, size) => joints.map(([x, y]) => [by + x * size, by + y * size]);
const memory = (start = null) => {
  let kept = start;
  return { getItem: () => kept, setItem: (_, value) => (kept = value) };
};

test("a taught sign is found anywhere in the picture and at any size, other hands are not", () => {
  const taught = new Taught(memory());
  taught.set("Food", [shape([hand()], 1)]);
  assert.equal(taught.match([moved(hand(), 0.2, 0.5)], 1), "Food");
  assert.equal(taught.match([hand(0.2)], 1), null);
  assert.equal(taught.match([hand(), moved(hand(), 0.3, 1)], 1), null);
  assert.equal(taught.match([], 1), null);
});

test("taught signs survive a visit, can be removed, and damaged storage is ignored", () => {
  const storage = memory();
  new Taught(storage).set("Food", [shape([hand()], 1)]);
  const next = new Taught(storage);
  assert.deepEqual(next.names, ["Food"]);
  next.remove("Food");
  assert.deepEqual(new Taught(storage).names, []);
  assert.deepEqual(new Taught(memory("{broken")).names, []);
  const full = { getItem: () => null, setItem: () => { throw new Error("full"); } };
  assert.equal(new Taught(full).set("Food", []), false);
});

test("the cast is the same for a hand anywhere, at any size and in any picture shape", () => {
  const joints = hand(0.05).map(([x, y], i) => [x, y, 0.01 * i]);
  const near = (a, b) => a.forEach((p, i) => p.forEach((v, axis) => assert.ok(Math.abs(v - b[i][axis]) < 1e-9)));
  const cast = toHand(joints);
  near(toHand(joints.map(([x, y, z]) => [0.1 + x / 2, 0.3 + y / 2, z / 2])), cast);
  near(toHand(joints.map(([x, y, z]) => [x / 2, y, z / 2]), 2), cast);
  near(toHand(joints, 1, true), cast.map(([x, y, z]) => [-x, y, z]));
  assert.ok(Math.abs(Math.hypot(...cast[9].map((v, axis) => v - cast[0][axis])) - 1) < 1e-9);
});

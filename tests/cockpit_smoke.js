// Load-time smoke test for the Cockpit front end (run by tests/test_cockpit_frontend.py).
//
// Usage: node cockpit_smoke.js <script.js> [<script.js> ...]
//
// Runs the given classic scripts, in order, in ONE shared V8 context (like <script src>
// tags on one page: top-level let/const and functions are shared). The DOM, timers and
// network are replaced by permissive stubs, so only real JavaScript failures surface:
// syntax errors, a top-level reference to a name no script defines (for example a
// function moved to a later file), or a TypeError raised while the page wires itself up.
// Prints a JSON report and exits 1 if any script threw.
"use strict";

const fs = require("fs");
const vm = require("vm");

// A value that tolerates any property access, call, construction, iteration or coercion.
function makeStub(name) {
  const target = function () {};
  const handler = {
    get(_t, prop) {
      if (prop === Symbol.toPrimitive) return (hint) => (hint === "number" ? 0 : "");
      if (prop === Symbol.iterator) return function* () {};
      if (prop === "then") return undefined; // never look like a Promise
      if (prop === "length") return 0;
      if (prop === "toString" || prop === "valueOf") return () => "";
      return makeStub(`${name}.${String(prop)}`);
    },
    set() {
      return true;
    },
    has() {
      return true;
    },
    apply() {
      return makeStub(`${name}()`);
    },
    construct() {
      return makeStub(`new ${name}`);
    },
  };
  return new Proxy(target, handler);
}

const timers = { intervals: 0, timeouts: 0 };
const pendingErrors = [];

const sandbox = {
  console,
  document: makeStub("document"),
  navigator: makeStub("navigator"),
  location: makeStub("location"),
  history: makeStub("history"),
  localStorage: {
    _d: {},
    getItem(k) {
      return Object.prototype.hasOwnProperty.call(this._d, k) ? this._d[k] : null;
    },
    setItem(k, v) {
      this._d[k] = String(v);
    },
    removeItem(k) {
      delete this._d[k];
    },
  },
  // Async work never resolves: load-time wiring is what this smoke test checks.
  fetch: () => new Promise(() => {}),
  EventSource: function () {
    return makeStub("EventSource");
  },
  Headers: Map,
  setInterval: () => ++timers.intervals,
  setTimeout: () => ++timers.timeouts,
  clearInterval: () => {},
  clearTimeout: () => {},
  requestAnimationFrame: () => 0,
  cancelAnimationFrame: () => {},
  matchMedia: () => makeStub("matchMedia()"),
  getComputedStyle: () => makeStub("computedStyle"),
  ResizeObserver: function () {
    return makeStub("ResizeObserver");
  },
  MutationObserver: function () {
    return makeStub("MutationObserver");
  },
  Image: function () {
    return makeStub("Image");
  },
  Path2D: function () {
    return makeStub("Path2D");
  },
  alert: () => {},
  confirm: () => false,
  prompt: () => null,
  performance: { now: () => 0 },
  devicePixelRatio: 1,
  innerWidth: 1440,
  innerHeight: 900,
  addEventListener: () => {},
  removeEventListener: () => {},
  URL,
  URLSearchParams,
  TextEncoder,
  TextDecoder,
  AbortController,
};
sandbox.window = sandbox;
sandbox.self = sandbox;
sandbox.globalThis = sandbox;

const context = vm.createContext(sandbox);
process.on("unhandledRejection", (err) => pendingErrors.push(String((err && err.stack) || err)));

const results = [];
for (const file of process.argv.slice(2)) {
  const code = fs.readFileSync(file, "utf8");
  try {
    new vm.Script(code, { filename: file }).runInContext(context);
    results.push({ file, ok: true });
  } catch (err) {
    const where = String((err && err.stack) || "").split("\n").slice(0, 2).join(" | ");
    results.push({ file, ok: false, error: `${err && err.name}: ${err && err.message} @ ${where}` });
  }
}

setImmediate(() => {
  const ok = results.every((r) => r.ok) && pendingErrors.length === 0;
  process.stdout.write(JSON.stringify({ ok, results, pendingErrors, timers }, null, 2) + "\n");
  process.exit(ok ? 0 : 1);
});

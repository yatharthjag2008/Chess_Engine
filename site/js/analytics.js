// Counting how the site is used, with GoatCounter (https://www.goatcounter.com): no cookies, nothing personal.
//
// Every page loads GoatCounter's script, which counts the visit. On top of that, track() counts an action, such as
// a game started or a review run, as an anonymous tally: a short path like "game-start/1500/5min" and nothing else.
// Moves, games, usernames and anything typed are never sent. If the script is blocked (an ad blocker) or has not
// loaded yet, track() waits a little and otherwise gives up quietly: the site works the same either way. GoatCounter
// itself does not count visits from localhost or 127.0.0.1, so tests and local runs are not counted.

const pending = [];
let timer = null;
let tries = 0;

/** The page's GoatCounter, if its script has loaded. */
function counter(win = typeof window !== "undefined" ? window : null) {
  const gc = win && win.goatcounter;
  return gc && typeof gc.count === "function" ? gc : null;
}

function flush() {
  timer = null;
  const gc = counter();
  if (gc) {
    while (pending.length) send(gc, pending.shift());
    return;
  }
  if (++tries < 10) timer = setTimeout(flush, 1000);     // the script loads asynchronously: try for 10 seconds
  else pending.length = 0;                               // blocked: forget the counts, never the page
}

function send(gc, { path, title }) {
  try {
    gc.count({ path, title, event: true });
  } catch {
    // counting must never break the page
  }
}

/** Count one action: `path` like "game-start/1500/5min" (no personal data), `title` a readable name. */
export function track(path, title = path) {
  const event = { path: String(path).slice(0, 200), title: String(title).slice(0, 200) };
  const gc = counter();
  if (gc) {
    send(gc, event);
    return true;
  }
  pending.push(event);
  if (pending.length > 50) pending.shift();
  if (!timer) timer = setTimeout(flush, 1000);
  return false;
}

/** For tests: the counts waiting for the script. */
export function pendingCount() {
  return pending.length;
}

/** For tests: forget the counts waiting for the script (so one test's actions do not show up in the next). */
export function clearPending() {
  pending.length = 0;
  if (timer) clearTimeout(timer);
  timer = null;
  tries = 0;
}

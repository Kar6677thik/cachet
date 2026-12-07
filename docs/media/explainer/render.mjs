// Render docs/media/explainer/index.html to an MP4, frame by frame, in headless Chrome.
//
//   node docs/media/explainer/render.mjs --chrome <chrome.exe> --ffmpeg <ffmpeg> --out <file.mp4>
//   node docs/media/explainer/render.mjs --chrome <chrome.exe> --stills 4,12,30 --out <dir>
//
// The page exposes render(t); each frame calls it and takes a screenshot, so the film does not
// depend on the speed of the machine. Needs Node 22+ (global WebSocket) and a Chrome or Edge.
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, mkdtempSync, readFileSync, renameSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const args = Object.fromEntries(
  process.argv.slice(2).reduce((acc, a, i, all) => (a.startsWith("--") ? [...acc, [a.slice(2), all[i + 1]]] : acc), []),
);
// Check the arguments before creating anything that would need cleaning up.
for (const need of ["chrome", "out", ...(args.stills ? [] : ["ffmpeg"])]) {
  if (!args[need]) {
    console.error(`missing --${need}; see the usage at the top of this file`);
    process.exit(2);
  }
}
const FPS = Number(args.fps ?? 30);
if (!(FPS > 0)) {
  console.error("--fps must be a positive number");
  process.exit(2);
}
const page = pathToFileURL(join(dirname(fileURLToPath(import.meta.url)), "index.html")).href;

const profile = mkdtempSync(join(tmpdir(), "cachet-film-"));
const chrome = spawn(args.chrome, [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`,
  "--hide-scrollbars", "--force-device-scale-factor=1", "--window-size=1920,1080", "about:blank",
], { stdio: "ignore" });
// Settles once Chrome is gone, whether it exited or never started.
let chromeError = null;
const chromeGone = new Promise((r) => {
  chrome.once("error", (e) => { chromeError = e; r(); });
  chrome.once("exit", r);
});

// Chrome picks a free port and writes it into this run's own profile, so the renderer always
// talks to the browser it launched, even when another render is running.
async function json(path) {
  for (let i = 0; i < 100; i++) {
    if (chromeError) throw chromeError;
    try {
      const port = readFileSync(join(profile, "DevToolsActivePort"), "utf8").split(/\r?\n/)[0].trim();
      return await (await fetch(`http://127.0.0.1:${port}${path}`)).json();
    } catch { await new Promise((r) => setTimeout(r, 100)); }
  }
  throw new Error("Chrome did not start");
}

let ffmpeg, exited, partial;
// On Ctrl+C or a kill, stop both children and remove the profile before exiting.
for (const sig of ["SIGINT", "SIGTERM"]) {
  process.once(sig, () => {
    ffmpeg?.kill();
    chrome.kill();
    Promise.all([chromeGone, exited]).then(() => {
      if (partial) rmSync(partial, { force: true });
      rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
      process.exit(130);
    });
  });
}

let ws;
try {
  const targets = await json("/json/list");
  ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r, { once: true }));
  let nextId = 0;
  const pending = new Map();
  ws.addEventListener("message", (e) => {
    const msg = JSON.parse(e.data);
    if (msg.id && pending.has(msg.id)) {
      const { ok, fail } = pending.get(msg.id);
      pending.delete(msg.id);
      msg.error ? fail(new Error(msg.error.message)) : ok(msg.result);
    }
  });
  const send = (method, params = {}) => new Promise((ok, fail) => {
    const id = ++nextId;
    pending.set(id, { ok, fail });
    ws.send(JSON.stringify({ id, method, params }));
  });
  const evaluate = async (expression) =>
    (await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result.value;

  await send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false });
  await send("Page.enable");
  await send("Page.navigate", { url: page });
  const ready = `location.href === ${JSON.stringify(page)} && document.readyState === "complete"`;
  for (let i = 0; !(await evaluate(ready)); i++) {
    if (i > 300) throw new Error("the explainer page did not load");
    await new Promise((r) => setTimeout(r, 100));
  }
  await evaluate("document.fonts.ready.then(() => document.fonts.size)");
  const loaded = await evaluate("[...document.fonts].filter(f => f.status === 'loaded').map(f => f.family).join(',')");
  if (!loaded.includes("Bricolage")) throw new Error(`web fonts did not load: ${loaded}`);

  const shot = async (t, format = "jpeg") => {
    await evaluate(`render(${t}); new Promise(r => requestAnimationFrame(() => r(1)))`);
    const { data } = await send("Page.captureScreenshot", { format, quality: format === "jpeg" ? 95 : undefined });
    return Buffer.from(data, "base64");
  };

  if (args.stills) {
    mkdirSync(args.out, { recursive: true });
    for (const t of args.stills.split(",").map(Number)) writeFileSync(join(args.out, `t${String(t).padStart(5, "0")}.png`), await shot(t, "png"));
  } else {
    const duration = await evaluate("window.DURATION");
    // Encode to a side file and rename it only on success, so a failed run keeps the old film.
    const out = resolve(args.out);
    partial = join(dirname(out), `.partial-${process.pid}-${basename(out)}`);
    ffmpeg = spawn(args.ffmpeg, [
      "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", String(FPS), "-c:v", "mjpeg", "-i", "-",
      "-vf", "scale=out_range=tv:out_color_matrix=bt709,format=yuv420p", "-c:v", "libx264", "-preset", "slow", "-crf", "20",
      "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", "-movflags", "+faststart", partial,
    ], { stdio: ["pipe", "inherit", "inherit"] });
    let encoderError = null;
    exited = new Promise((r) => {
      ffmpeg.once("error", (e) => { encoderError ??= e; r(); }); // e.g. the ffmpeg path is wrong
      ffmpeg.on("close", (code) => {
        if (code !== 0) encoderError ??= new Error(`ffmpeg exited ${code}`);
        r(code);
      });
    });
    // Settles when the encoder can no longer take frames: it exited, or its stdin failed.
    const stopped = Promise.race([
      exited,
      new Promise((r) => ffmpeg.stdin.on("error", (e) => { encoderError ??= e; r(); })),
    ]);
    const frames = Math.round(duration * FPS);
    for (let f = 0; f < frames; f++) {
      if (encoderError) throw encoderError;
      const buf = await shot(f / FPS);
      if (encoderError) throw encoderError;
      if (!ffmpeg.stdin.write(buf)) await Promise.race([new Promise((r) => ffmpeg.stdin.once("drain", r)), stopped]);
      if (encoderError) throw encoderError;
      if (f % (FPS * 10) === 0) process.stdout.write(`${(f / FPS).toFixed(0)}s `);
    }
    ffmpeg.stdin.end();
    await exited;
    if (encoderError) throw encoderError;
    renameSync(partial, out);
    partial = null;
    console.log(`\nwrote ${args.out}: ${frames} frames at ${FPS} fps`);
  }
} finally {
  if (ffmpeg && ffmpeg.exitCode === null && ffmpeg.signalCode === null) ffmpeg.kill();
  await exited;
  if (partial) rmSync(partial, { force: true });
  ws?.close();
  chrome.kill();
  await chromeGone;
  rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 });
}

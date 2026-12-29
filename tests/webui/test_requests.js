// Run with node tests/webui/test_requests.js.
// Simulates browsers without AbortController and controllable delayed responses.
"use strict";
const assert = require("assert");
const fs = require("fs");
const path = require("path");

const appJs = fs.readFileSync(path.join(__dirname, "../../web/app.js"), "utf8");
const html = fs.readFileSync(path.join(__dirname, "../../web/index.html"), "utf8");

function extract(name) {
  const start = appJs.indexOf("  function " + name + "(");
  if (start < 0) throw Error("Missing " + name);
  const end = appJs.indexOf("\n  }", start);
  if (end < 0) throw Error("Unterminated " + name);
  return appJs.slice(start, end + 4);
}

const functionNames = [
  "updateConfigActionLocks", "setDirty", "buildSaveSnapshot", "queueSave", "loadConfig", "safeResetOff",
  "sendSave", "saveConfig", "pollStatus", "currentStatusContext", "collectConfigPayload"
];
const source = functionNames.map(extract).join("\n");

function makeApi(options) {
  options = options || {};
  const elements = {};
  const requests = [];
  const toasts = [];
  const renderCalls = [];
  const renderStatusCalls = [];
  const offlineCalls = [];
  const refs = { setDirty: null };

  function element(id) {
    if (!elements[id]) {
      elements[id] = {
        id: id, value: "", checked: false, disabled: false, textContent: "",
        className: "", dataset: {}, classList: {
          toggle: function () {}, add: function () {}, remove: function () {},
          contains: function () { return false; }
        }
      };
    }
    return elements[id];
  }
  function $(id) { return element(id); }

  const elementInit = options.elements || {};
  for (const id in elementInit) {
    const src = elementInit[id];
    const dst = element(id);
    for (const key in src) {
      if (key === "dataset") {
        for (const dk in src.dataset) dst.dataset[dk] = src.dataset[dk];
      } else {
        dst[key] = src[key];
      }
    }
  }

  const state = Object.assign({
    config: options.config || { upscaler: "fsr31", generation: 5, exposure_bias: 12.5 },
    configLoaded: true,
    configGeneration: null,
    configTitleId: options.titleId !== undefined ? options.titleId : "PPSA_A",
    configContextKey: options.contextKey !== undefined ? options.contextKey : "PPSA_A|1",
    configReqSeq: 0,
    configAppliedSeq: 0,
    configSyncInFlight: false,
    configSyncSeq: 0,
    configSyncPending: false,
    saveInFlight: false,
    editVersion: 0,
    pendingSave: null,
    pendingRevert: null,
    statusReqSeq: 0,
    statusAppliedSeq: 0,
    statusInFlight: false,
    statusAbortCtrl: null,
    lastStatusOkMs: 0,
    wasOffline: false,
    drsFixedMode: false,
    status: Object.prototype.hasOwnProperty.call(options, "status")
      ? options.status
      : { lifecycle_state: "active", title_id: (options.titleId !== undefined ? options.titleId : "PPSA_A"), target_pid: 1 }
  }, options.state || {});
  if (state.configGeneration === null) {
    state.configGeneration = (state.config && typeof state.config.generation === "number")
      ? state.config.generation : 5;
  }

  function apiFetch(url, opts) {
    opts = opts || {};
    return new Promise(function (resolve, reject) {
      requests.push({
        url: url,
        method: opts.method || "GET",
        opts: opts,
        body: opts.body ? JSON.parse(opts.body) : null,
        resolve: resolve,
        reject: reject
      });
    });
  }

  function renderConfig(c, meta) {
    renderCalls.push({ c: c, meta: meta });
    state.config = c;
    state.configLoaded = true;
    if (c && typeof c.generation === "number" && isFinite(c.generation)) {
      state.configGeneration = c.generation;
    }
    if (meta && typeof meta.contextKey === "string" && meta.contextKey !== "") {
      state.configContextKey = meta.contextKey;
      state.configTitleId = typeof meta.titleId === "string" ? meta.titleId : "";
    }
    if (refs.setDirty) refs.setDirty(false);
    else { state.dirty = false; state.configSyncPending = false; }
  }

  const factory = new Function(
    "state", "apiFetch", "$", "showToast", "renderConfig", "renderStatus",
    "renderOfflineConn", "AbortController", "updateSectionSummaries", "isMotionAllowed",
    source + ";return {loadConfig,saveConfig,safeResetOff,pollStatus,updateConfigActionLocks,setDirty,collectConfigPayload,currentStatusContext};"
  );
  const api = factory(
    state, apiFetch, $,
    function (msg, kind) { toasts.push({ msg: msg, kind: kind }); },
    renderConfig,
    function (s) { renderStatusCalls.push(s); },
    function () { offlineCalls.push(1); },
    null,
    function () {},
    function () { return true; }
  );
  refs.setDirty = api.setDirty;

  return {
    api: api, state: state, elements: elements, $: $, requests: requests,
    toasts: toasts, renderCalls: renderCalls,
    renderStatusCalls: renderStatusCalls, offlineCalls: offlineCalls,
    posts: function () {
      return requests.filter(function (r) { return r.url === "/api/config" && r.method === "POST"; });
    },
    configGets: function () {
      return requests.filter(function (r) { return r.url === "/api/config" && r.method === "GET"; });
    }
  };
}

function flush() {
  return new Promise(function (resolve) { setTimeout(resolve, 0); });
}

async function run() {
  // 1. Existing request ordering: stale status poll cannot overwrite a newer one.
  {
    const env = makeApi();
    env.api.pollStatus();
    env.api.pollStatus();
    const first = env.requests[0];
    const second = env.requests[1];
    second.resolve({ lifecycle_state: "active", title_id: "new" });
    await flush();
    first.resolve({ lifecycle_state: "active", title_id: "stale" });
    await flush();
    assert.strictEqual(env.renderStatusCalls.length, 1);
    assert.strictEqual(env.renderStatusCalls[0].title_id, "new");

    env.api.pollStatus();
    env.api.pollStatus();
    const third = env.requests[2];
    const fourth = env.requests[3];
    fourth.reject(Error("503"));
    await flush();
    third.resolve({ lifecycle_state: "active", title_id: "stale" });
    await flush();
    assert.strictEqual(env.renderStatusCalls.length, 1);
    assert.strictEqual(env.offlineCalls.length, 1);
  }

  // 2. Context-switch load cannot apply while edits exist; Revert still works.
  {
    const env = makeApi({ config: { upscaler: "fsr31", generation: 3, fg_hud_protect: false } });
    env.api.loadConfig({ silent: true, isContextSwitch: true, contextKey: "PPSA_B|2", titleId: "PPSA_B" });
    assert.strictEqual(env.configGets().length, 1);
    assert.strictEqual(env.state.configSyncInFlight, true);
    env.$("cfg-hud").checked = true;
    env.api.setDirty(true);
    const editVersion = env.state.editVersion;
    env.configGets()[0].resolve({ upscaler: "fsr31", generation: 4, fg_hud_protect: false });
    await flush();
    assert.strictEqual(env.renderCalls.length, 0);
    assert.strictEqual(env.state.dirty, true);
    assert.strictEqual(env.state.editVersion, editVersion);
    assert.strictEqual(env.state.configSyncPending, true);
    assert.strictEqual(env.state.configSyncInFlight, false);
    assert.strictEqual(env.$("cfg-hud").checked, true);
    assert.strictEqual(env.state.configTitleId, "PPSA_A");

    env.state.status = { lifecycle_state: "active", title_id: "PPSA_B", target_pid: 2 };
    env.api.loadConfig({ revert: true });
    assert.strictEqual(env.configGets().length, 2);
    assert.strictEqual(env.state.configSyncInFlight, true);
    env.configGets()[1].resolve({ upscaler: "fsr31", generation: 4, fg_hud_protect: false });
    await flush();
    assert.strictEqual(env.renderCalls.length, 1);
    assert.strictEqual(env.renderCalls[0].c.generation, 4);
    assert.strictEqual(env.renderCalls[0].meta.contextKey, "PPSA_B|2");
    assert.strictEqual(env.state.dirty, false);
    assert.strictEqual(env.state.configSyncPending, false);
    assert.strictEqual(env.state.configGeneration, 4);
    assert.strictEqual(env.state.configTitleId, "PPSA_B");
  }

  // 3. Edits made while a save is in flight survive the save response and the
  //    next Apply uses the generation returned by the first save.
  {
    const env = makeApi({
      config: { upscaler: "fsr31", generation: 5, fg_hud_protect: false, exposure_bias: 2 },
      elements: { "cfg-hud": { checked: false } }
    });
    env.api.saveConfig();
    assert.strictEqual(env.posts().length, 1);
    assert.strictEqual(env.posts()[0].body.expected_generation, 5);
    env.$("cfg-hud").checked = true;
    env.api.setDirty(true);
    env.posts()[0].resolve({ upscaler: "fsr31", generation: 6, fg_hud_protect: false });
    await flush();
    assert.strictEqual(env.renderCalls.length, 0);
    assert.strictEqual(env.state.dirty, true);
    assert.strictEqual(env.state.configGeneration, 6);
    assert.strictEqual(env.$("cfg-hud").checked, true);
    assert.strictEqual(env.state.saveInFlight, false);

    env.api.saveConfig();
    assert.strictEqual(env.posts().length, 2);
    assert.strictEqual(env.posts()[1].body.expected_generation, 6);
    assert.strictEqual(env.posts()[1].body.fg_hud_protect, true);
    env.posts()[1].resolve({ upscaler: "fsr31", generation: 7, fg_hud_protect: true });
    await flush();
    assert.strictEqual(env.renderCalls.length, 1);
    assert.strictEqual(env.renderCalls[0].c.generation, 7);
    assert.strictEqual(env.state.dirty, false);
    assert.strictEqual(env.state.configGeneration, 7);
  }

  // 4. Rapid Split Compare saves are serialized, coalesce to the last intent,
  //    and use the generation returned by the previous save.
  {
    const env = makeApi({
      config: { upscaler: "fsr31", generation: 10, split_compare_pct: 0, exposure_bias: 2 }
    });
    env.api.saveConfig({ split_compare_pct: 50 });
    assert.strictEqual(env.posts().length, 1);
    assert.strictEqual(env.posts()[0].body.expected_generation, 10);
    assert.strictEqual(env.posts()[0].body.expected_title_id, "PPSA_A");
    env.api.saveConfig({ split_compare_pct: 60 });
    env.api.saveConfig({ split_compare_pct: 0 });
    assert.strictEqual(env.posts().length, 1);
    assert.strictEqual(env.state.saveInFlight, true);
    env.posts()[0].resolve({ upscaler: "fsr31", generation: 11, split_compare_pct: 50, exposure_bias: 2 });
    await flush();
    assert.strictEqual(env.posts().length, 2);
    assert.strictEqual(env.posts()[1].body.expected_generation, 11);
    assert.strictEqual(env.posts()[1].body.expected_title_id, "PPSA_A");
    assert.strictEqual(env.posts()[1].body.split_compare_pct, 0);
    assert.strictEqual(env.state.saveInFlight, true);
    assert.strictEqual(env.renderCalls.length, 0);
    env.posts()[1].resolve({ upscaler: "fsr31", generation: 12, split_compare_pct: 0, exposure_bias: 2 });
    await flush();
    assert.strictEqual(env.posts().length, 2);
    assert.strictEqual(env.renderCalls.length, 1);
    assert.strictEqual(env.renderCalls[0].c.generation, 12);
    assert.strictEqual(env.renderCalls[0].c.split_compare_pct, 0);
    assert.strictEqual(env.state.dirty, false);
    assert.strictEqual(env.state.configGeneration, 12);
  }

  // 4b. Queued Split B snapshots payload and edit version at click time: an
  //     unrelated edit made after B is neither sent by A nor cleared by A/B.
  {
    const env = makeApi({
      config: { upscaler: "fsr31", generation: 40, split_compare_pct: 0, fg_hud_protect: false },
      elements: { "cfg-hud": { checked: false }, "cfg-split-compare": { value: "0" } }
    });
    env.api.saveConfig({ split_compare_pct: 25 });
    env.$("cfg-split-compare").value = "50";
    env.api.saveConfig({ split_compare_pct: 50 });
    assert.strictEqual(env.posts().length, 1);
    env.$("cfg-hud").checked = true; /* unrelated edit after Split B, no Apply */
    env.api.setDirty(true);
    assert.strictEqual(env.state.editVersion, 1);
    env.posts()[0].resolve({ upscaler: "fsr31", generation: 41, split_compare_pct: 25, fg_hud_protect: false });
    await flush();
    assert.strictEqual(env.posts().length, 2);
    assert.strictEqual(env.posts()[1].body.expected_generation, 41);
    assert.strictEqual(env.posts()[1].body.split_compare_pct, 50);
    assert.strictEqual(env.posts()[1].body.fg_hud_protect, false);
    assert.strictEqual(env.state.dirty, true);
    assert.strictEqual(env.$("cfg-hud").checked, true);
    assert.strictEqual(env.renderCalls.length, 0);
    env.posts()[1].resolve({ upscaler: "fsr31", generation: 42, split_compare_pct: 50, fg_hud_protect: false });
    await flush();
    assert.strictEqual(env.posts().length, 2);
    assert.strictEqual(env.renderCalls.length, 0);
    assert.strictEqual(env.state.dirty, true);
    assert.strictEqual(env.$("cfg-hud").checked, true);
    assert.strictEqual(env.state.configGeneration, 42);
  }

  // 4c. Safe Reset clears a queued Split Compare save immediately, and Revert
  //     during POST reloads after the POST settles without dispatching the queue.
  {
    const env = makeApi({
      config: { upscaler: "fsr31", generation: 60, split_compare_pct: 0 }
    });
    env.api.saveConfig({ split_compare_pct: 25 });
    env.api.saveConfig({ split_compare_pct: 50 });
    env.api.safeResetOff();
    assert.strictEqual(env.state.pendingSave, null);
    const resetIdx = env.requests.findIndex(function (r) { return r.url === "/api/safe-reset"; });
    assert.ok(resetIdx >= 0);
    env.requests[resetIdx].resolve({ upscaler: "off", generation: 61, split_compare_pct: 0 });
    await flush();
    const firstPost = env.posts()[0];
    firstPost.resolve({ upscaler: "fsr31", generation: 61, split_compare_pct: 25 });
    await flush();
    assert.strictEqual(env.posts().length, 1);

    const env2 = makeApi({
      config: { upscaler: "fsr31", generation: 70, split_compare_pct: 0 },
      status: { lifecycle_state: "active", title_id: "PPSA_A", target_pid: 1 }
    });
    env2.api.saveConfig({ split_compare_pct: 25 });
    env2.api.saveConfig({ split_compare_pct: 50 });
    env2.api.loadConfig({ revert: true });
    assert.strictEqual(env2.configGets().length, 0);
    assert.strictEqual(env2.state.pendingSave, null);
    assert.ok(env2.state.pendingRevert);
    env2.posts()[0].resolve({ upscaler: "fsr31", generation: 71, split_compare_pct: 25 });
    await flush();
    assert.strictEqual(env2.renderCalls.length, 0);
    assert.strictEqual(env2.configGets().length, 1);
    assert.strictEqual(env2.state.configSyncInFlight, true);
    env2.configGets()[0].resolve({ upscaler: "fsr31", generation: 71, split_compare_pct: 25 });
    await flush();
    assert.strictEqual(env2.posts().length, 1);
    assert.strictEqual(env2.renderCalls.length, 1);
    assert.strictEqual(env2.renderCalls[0].c.generation, 71);
    assert.strictEqual(env2.state.dirty, false);
    assert.strictEqual(env2.state.pendingSave, null);
  }

  // 5. A queued Split Compare save is not dispatched to another game after a
  //    context change, and a 409 conflict does not auto-retry with a stale generation.
  {
    const env = makeApi({
      config: { upscaler: "fsr31", generation: 20, split_compare_pct: 0 },
      status: { lifecycle_state: "active", title_id: "PPSA_A", target_pid: 1 }
    });
    env.api.saveConfig({ split_compare_pct: 25 });
    env.api.saveConfig({ split_compare_pct: 50 });
    env.state.status = { lifecycle_state: "active", title_id: "PPSA_B", target_pid: 2 };
    env.posts()[0].resolve({ upscaler: "fsr31", generation: 21, split_compare_pct: 25 });
    await flush();
    assert.strictEqual(env.posts().length, 1);
    assert.strictEqual(env.state.pendingSave, null);
    assert.strictEqual(env.state.configSyncPending, true);
    assert.strictEqual(env.state.configTitleId, "PPSA_A");

    const env2 = makeApi({
      config: { upscaler: "fsr31", generation: 30, split_compare_pct: 0 }
    });
    env2.api.saveConfig({ split_compare_pct: 50 });
    env2.api.saveConfig({ split_compare_pct: 60 });
    const conflict = Error("Settings changed");
    conflict.status = 409;
    env2.posts()[0].reject(conflict);
    await flush();
    assert.strictEqual(env2.posts().length, 1);
    assert.strictEqual(env2.state.pendingSave, null);
    const reload = env2.configGets();
    assert.strictEqual(reload.length, 1);
    reload[0].resolve({ upscaler: "fsr31", generation: 31, split_compare_pct: 0 });
    await flush();
    assert.strictEqual(env2.renderCalls.length, 1);
    assert.strictEqual(env2.state.configGeneration, 31);
  }

  // 6. Exposure Bias range and untouched value preservation on another Apply.
  {
    assert.ok(/id="cfg-exposure-bias"[^>]*min="0\.05"[^>]*max="16"/.test(html),
      "Exposure Bias slider range must be 0.05..16");
    const env = makeApi({
      config: { upscaler: "fsr31", generation: 8, exposure_bias: 12.5, fg_hud_protect: true },
      elements: {
        "cfg-exposure-bias": { value: "4", dataset: { edited: "no" } },
        "cfg-hud": { checked: true }
      }
    });
    let payload = env.api.collectConfigPayload();
    assert.strictEqual(payload.exposure_bias, 12.5);
    env.api.saveConfig();
    assert.strictEqual(env.posts()[0].body.exposure_bias, 12.5);
    env.posts()[0].resolve({ upscaler: "fsr31", generation: 9, exposure_bias: 12.5 });
    await flush();
    env.$("cfg-exposure-bias").dataset.edited = "yes";
    env.$("cfg-exposure-bias").value = "16";
    payload = env.api.collectConfigPayload();
    assert.strictEqual(payload.exposure_bias, 16);
  }

  // 7. LSFG 4 HUD Protection is explicitly unsupported, but its saved value is
  //    preserved for other generators when the disabled checkbox is not edited.
  {
    assert.ok(html.indexOf("id=\"fg-lsfg-hud-note\"") >= 0 &&
      html.indexOf("HUD Protection is not supported by the verified graph pack") >= 0,
      "LSFG 4 HUD Protection must be marked unsupported in the UI");
    assert.ok(html.indexOf("Verified 1080p-4K pack") >= 0,
      "LSFG 4 UI must describe the verified multi-resolution graph packs");
    assert.ok(html.indexOf("Flow Scale") < 0 && appJs.indexOf("Flow Scale") < 0 &&
      appJs.indexOf("flow_scale") < 0,
      "LSFG 4 must not expose a Flow Scale UI control");
    const env = makeApi({
      config: { upscaler: "fsr31", fg_mode: "lsfg4", generation: 12, fg_hud_protect: true },
      elements: { "cfg-hud": { checked: true, disabled: true } }
    });
    let payload = env.api.collectConfigPayload();
    assert.strictEqual(payload.fg_mode, "lsfg4");
    assert.strictEqual(payload.fg_hud_protect, true); /* preserved for other generators */

    env.state.config = { upscaler: "fsr31", fg_mode: "lsfg4", generation: 12, fg_hud_protect: false };
    env.$("cfg-hud").checked = false;
    payload = env.api.collectConfigPayload();
    assert.strictEqual(payload.fg_hud_protect, false);

    env.state.config = { upscaler: "fsr31", fg_mode: "fsr3_fg", generation: 12, fg_hud_protect: true };
    env.$("cfg-hud").disabled = false;
    env.$("cfg-hud").checked = false;
    payload = env.api.collectConfigPayload();
    assert.strictEqual(payload.fg_hud_protect, false); /* other generators still editable */
  }

  console.log("PASS: web ui request ordering, edit protection, split compare serialization, exposure bias, lsfg hud protection");
}

run().catch(function (e) {
  console.error(e && e.stack ? e.stack : e);
  process.exitCode = 1;
});

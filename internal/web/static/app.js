// AIR check page. Drop or pick tracks; each is uploaded, analyzed by the
// same pipeline as a NATS job and shown as the full report. Several files
// are analyzed one after another. No framework, no build step; every text
// from a report goes through textContent.
"use strict";

(function () {

  const $ = (id) => document.getElementById(id);
  const body = document.body;
  const start = $("start"), hint = $("hint"), errorEl = $("error"), providersLine = $("providers-line");
  const work = $("work"), workName = $("work-name"), workStage = $("work-stage"), fill = $("fill"), workCount = $("work-count"), cancelLink = $("cancel");
  const report = $("report"), queueEl = $("queue");
  const envEl = $("env"), profileBox = $("profile-box"), profileSel = $("profile");
  const historyLink = $("history-link"), logoutLink = $("logout"), home = $("home");
  const login = $("login"), password = $("password"), loginError = $("login-error");
  const panel = $("panel"), panelTitle = $("panel-title"), json = $("json"), historyList = $("history");
  const copyLink = $("copy"), downloadLink = $("download"), closeLink = $("close");
  const fileInput = $("file"), drop = $("drop");

  const queue = [];   // files waiting
  let current = null; // {id, name, view, xhr}
  let busy = false;
  let authNeeded = false;
  let shown = 0;

  const UPLOAD = 30; // upload 0..30, the job 30..100
  const HEADER = "X-AIR-Request";

  // api calls the json api; a 401 asks for the password
  async function api(method, path, data) {
    const init = { method, headers: {}, credentials: "same-origin" };
    init.headers[HEADER] = "1";
    if (data !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(data);
    }

    const res = await fetch(path, init);
    const out = await res.json().catch(() => ({}));
    if (res.status === 401 && path !== "/api/login") {
      showLogin();
      throw new Error("unauthorized");
    }
    if (!res.ok) {
      throw new Error(out.message || ("http " + res.status));
    }
    return out;
  }

  // small dom helpers ------------------------------------------------------

  function el(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = String(text);
    return e;
  }

  function add(parent, ...kids) {
    for (const k of kids) {
      if (k) parent.appendChild(k);
    }
    return parent;
  }

  const has = (v) => v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && v.length === 0);
  const isObj = (v) => v && typeof v === "object" && !Array.isArray(v);
  const words = (s) => String(s).replace(/_/g, " ");

  function num(v, digits) {
    if (typeof v !== "number" || !isFinite(v)) return null;
    return v.toFixed(digits === undefined ? 2 : digits).replace(/\.?0+$/, (m) => (m.startsWith(".") ? "" : m));
  }

  function fixed(v, digits) {
    return typeof v === "number" && isFinite(v) ? v.toFixed(digits) : null;
  }

  function time(sec) {
    if (typeof sec !== "number" || !isFinite(sec)) return null;
    const m = Math.floor(sec / 60), s = sec - m * 60;
    return m + ":" + (s < 10 ? "0" : "") + s.toFixed(s % 1 ? 1 : 0);
  }

  function bytes(n) {
    if (typeof n !== "number" || n <= 0) return null;
    const u = ["B", "KB", "MB", "GB"];
    let i = 0;
    while (n >= 1024 && i < u.length - 1) { n /= 1024; i++; }
    return n.toFixed(i ? 1 : 0) + " " + u[i];
  }

  function usd(v) {
    if (typeof v !== "number") return null;
    return "$" + (v === 0 ? "0" : v.toFixed(v < 0.01 ? 4 : 3));
  }

  // value is a display text of anything; null for nothing
  function value(v) {
    if (v === null || v === undefined || v === "") return null;
    if (typeof v === "boolean") return v ? "yes" : "no";
    if (typeof v === "number") return num(v, 4);
    if (Array.isArray(v)) {
      if (!v.length) return null;
      if (v.every((x) => typeof x !== "object")) {
        return v.length > 24 ? v.length + " values" : v.map((x) => (typeof x === "number" ? num(x, 3) : x)).join(", ");
      }
      return v.length + " items";
    }
    if (isObj(v)) {
      const keys = Object.keys(v);
      if (!keys.length) return null;
      return keys.slice(0, 6).map((k) => k + ": " + (value(v[k]) ?? "—")).join(" · ");
    }
    return String(v);
  }

  // kv is a definition list; rows: [label, text, unit?]; null rows are skipped
  function kv(rows, showNull) {
    const dl = el("dl", "kv");
    for (const r of rows) {
      if (!r) continue;
      const [label, v, unit] = r;
      const text = typeof v === "string" ? v : value(v);
      if (text === null && !showNull) continue;
      add(dl, el("dt", "", label));
      add(dl, el("dd", text === null ? "null" : "", text === null ? "—" : text + (unit ? " " + unit : "")));
    }
    return dl.childElementCount ? dl : null;
  }

  // kvMap is a map as a definition list
  function kvMap(obj) {
    if (!isObj(obj)) return null;
    return kv(Object.keys(obj).sort().map((k) => [words(k), obj[k]]));
  }

  function chips(list, cls) {
    const box = el("div", "tags");
    for (const t of list || []) {
      if (!has(t)) continue;
      box.appendChild(el("span", "chip " + (cls || ""), typeof t === "string" ? words(t) : value(t)));
    }
    return box.childElementCount ? box : null;
  }

  function tagGroups(groups) {
    const box = el("div");
    for (const [label, list, cls] of groups) {
      const c = chips(list, cls);
      if (!c) continue;
      add(box, add(el("div", "taggroup"), el("div", "g", label), c));
    }
    return box.childElementCount ? box : null;
  }

  function card(title, note, ...kids) {
    const content = kids.filter(Boolean);
    if (!content.length) return null;
    const c = el("section", "card");
    const h = el("h2", "", title);
    if (note) h.appendChild(el("span", "note", note));
    c.appendChild(h);
    for (const k of content) c.appendChild(k);
    return c;
  }

  function tile(label, v, sub) {
    const t = el("div", "tile");
    add(t, el("div", "l", label), el("div", "v", v === null || v === undefined ? "—" : v));
    if (sub) t.appendChild(el("div", "s", sub));
    return t;
  }

  function table(head, rows) {
    if (!rows.length) return null;
    const t = el("table");
    const tr = el("tr");
    for (const h of head) tr.appendChild(el("th", "", h));
    add(t, add(el("thead"), tr));
    const tb = el("tbody");
    for (const r of rows) tb.appendChild(r);
    t.appendChild(tb);
    return t;
  }

  function row(cells, cls) {
    const tr = el("tr", cls || "");
    for (const c of cells) {
      if (c instanceof Node) {
        const td = el("td");
        td.appendChild(c);
        tr.appendChild(td);
      } else if (Array.isArray(c)) {
        tr.appendChild(el("td", c[1], c[0] ?? "—"));
      } else {
        tr.appendChild(el("td", "", c ?? "—"));
      }
    }
    return tr;
  }

  function paragraph(text, cls) {
    return has(text) ? el("p", cls || "", text) : null;
  }

  function sub(title, node) {
    if (!node) return null;
    const box = el("div");
    add(box, el("h3", "", title), node);
    return box;
  }

  // the screens ------------------------------------------------------------

  function show(which) {
    start.hidden = which !== "start";
    work.hidden = which !== "work";
    report.hidden = which !== "report";
    body.className = which;
  }

  function idle(message) {
    busy = false;
    show("start");
    errorEl.textContent = message || "";
    document.title = "AIR";
    showQueue();
  }

  function working(name) {
    busy = true;
    if (location.hash) history.replaceState(null, "", location.pathname);
    show("work");
    errorEl.textContent = "";
    workName.textContent = name;
    workStage.textContent = "uploading…";
    workCount.textContent = "";
    shown = 0;
    fill.style.width = "0%";
    cancelLink.hidden = false;
    showQueue();
  }

  function progress(percent, label, count) {
    shown = Math.max(shown, Math.min(99, Math.round(percent)));
    fill.style.width = shown + "%";
    if (label) workStage.textContent = label;
    workCount.textContent = count || "";
    document.title = shown + "% · AIR";
  }

  function showQueue() {
    queueEl.textContent = queue.length ? queue.length + " more in the queue" : "";
  }

  // the report -------------------------------------------------------------

  function result(check) {
    busy = false;
    current = { id: check.id, name: check.name, view: check };
    history.replaceState(null, "", "#" + check.id);
    render(check);
    show("report");
    window.scrollTo(0, 0);
    const s = check.summary || {};
    document.title = (s.genre ? words(s.genre) + " · " : "") + check.name + " · AIR";
    showQueue();
    next();
  }

  function render(check) {
    const r = check.result || {};
    const s = check.summary || {};
    const t = r.technical || {};
    const m = r.music || {};
    const sum = r.summary || null;
    const dbg = r.debug || null;

    report.textContent = "";

    // the head
    const head = el("div", "r-head");
    add(head, el("span", "r-name", check.name));
    add(head, el("span", "chip " + (r.status || ""), r.status || "unknown"));
    if (check.cached) add(head, el("span", "chip muted", "analyzed before"));
    const actions = el("span", "r-actions");
    const j = el("a", "", "json");
    j.href = "#";
    j.addEventListener("click", (e) => { e.preventDefault(); openJSON(); });
    const dl = el("a", "", "download");
    dl.href = "#";
    dl.addEventListener("click", (e) => { e.preventDefault(); downloadJSON(); });
    const again = el("a", "", "analyze another");
    again.href = "#";
    again.addEventListener("click", (e) => { e.preventDefault(); fileInput.click(); });
    add(actions, again, j, dl);
    add(head, actions);
    report.appendChild(head);

    const meta = el("div", "r-meta");
    for (const x of [
      sum ? "music report" : "technical analysis",
      r.profile ? "profile " + r.profile : "",
      r.elapsed_ms ? (r.elapsed_ms / 1000).toFixed(1) + " s" : "",
      "cost " + (usd((r.cost || {}).total) || "$0") + ((r.cost || {}).estimated ? " (estimated)" : ""),
      bytes(check.size),
      check.sha256 ? "sha256 " + check.sha256.slice(0, 12) + "…" : "",
    ]) {
      if (x) meta.appendChild(el("span", "", x));
    }
    report.appendChild(meta);

    if (s.error) {
      report.appendChild(card("Error", null, el("p", "", s.error)));
    }

    // the tiles: measured values, and the summary genre
    const tiles = el("div", "tiles");
    const loud = t.loudness || {};
    add(tiles,
      tile("Duration", time(t.duration), t.duration ? num(t.duration, 2) + " s" : null),
      tile("BPM", num(m.bpm, 1), dbg && dbg.bpm_candidates && dbg.bpm_candidates.length > 1 ? dbg.bpm_candidates.length + " readings" : provenance(r, "music.bpm")),
      tile("Key", s.key || null, [m.camelot, provenance(r, "music.key")].filter(Boolean).join(" · ") || null),
      tile("Loudness", loud.integrated_lufs != null ? fixed(loud.integrated_lufs, 1) + " LUFS" : null, loud.lra != null ? "LRA " + fixed(loud.lra, 1) + " LU" : null),
      tile("True peak", loud.true_peak_dbtp != null ? fixed(loud.true_peak_dbtp, 1) + " dBTP" : null, loud.sample_peak_dbfs != null ? "sample " + fixed(loud.sample_peak_dbfs, 1) + " dBFS" : null),
      tile("Format", [t.codec, t.lossless === true ? "lossless" : t.lossless === false ? "lossy" : ""].filter(Boolean).join(" · ") || null,
        [t.sample_rate ? t.sample_rate / 1000 + " kHz" : "", t.bit_depth ? t.bit_depth + " bit" : "", t.channel_layout || ""].filter(Boolean).join(" · ") || null),
      tile("Genre", sum && sum.genres && sum.genres.primary ? words(sum.genres.primary) : null, sum ? "AI summary" : "no summary"),
    );
    report.appendChild(tiles);

    add(report,
      summaryCard(sum, r),
      musicCard(m, r, dbg),
      structureCard(r.structure, t.duration),
      lyricsCard(r.lyrics, sum, dbg),
      similarArtists(r.similar_artists, sum),
      similarTracks(r.similar_tracks, sum),
      recognitionCard(r.recognition),
      technicalCard(t),
      vectorsCard(r.embeddings, r.fingerprints),
      providersCard(r.providers || {}, r.cost || {}, dbg),
      usageCard(r),
      problemsCard(r.warnings, r.errors, r.providers),
    );
  }

  function provenance(r, key) {
    const p = (r.provenance || {})[key];
    return p && p.provider ? "by " + p.provider : null;
  }

  function summaryCard(sum, r) {
    if (!sum) {
      const reason = summaryReason(r);
      return card("Summary", "openai_summary", el("p", "empty", "No AI summary" + (reason ? ": " + reason : ".")));
    }

    const d = sum.description || {};
    const g = sum.genres || {};
    const v = sum.vocals || {};
    const p = sum.production || {};

    const desc = el("div");
    add(desc, paragraph(d.short, "lead"), paragraph(d.medium), paragraph(d.long));
    const more = kv([["editorial", d.editorial], ["production", d.production], ["vibe", d.vibe]]);

    const genres = tagGroups([
      ["primary", g.primary ? [g.primary] : [], "primary"],
      ["secondary", g.secondary],
      ["related", g.related, "muted"],
    ]);

    const tags = tagGroups([
      ["moods", sum.moods], ["emotions", sum.emotions], ["themes", sum.themes],
      ["instruments", sum.instruments], ["textures", sum.textures], ["influences", sum.influences],
      ["eras", sum.eras], ["activities", sum.activities], ["situations", sum.situations],
      ["seasons", sum.seasons], ["time of day", sum.time_of_day], ["audience (hypotheses)", sum.audience_hypotheses],
      ["playlist tags", sum.playlist_tags], ["search tags", sum.search_tags, "muted"],
    ]);

    const vocals = kv([
      ["present", v.present], ["register", v.type ? words(v.type) : null], ["styles", v.styles],
      ["rap", v.rap], ["spoken", v.spoken], ["backing", v.backing], ["harmonies", v.harmonies], ["languages", v.languages],
    ]);

    const production = kv([
      ["style", p.style], ["character", p.character], ["arrangement", p.arrangement], ["effects", p.effects], ["recording", p.recording],
    ]);

    const lists = el("div", "grid2");
    for (const [title, list, cls] of [["Highlights", sum.highlights], ["Strengths", sum.strengths], ["Uncertainties", sum.uncertainties, "warnings"], ["Contradictions", sum.contradictions, "warnings"]]) {
      if (!has(list)) continue;
      const ul = el("ul", "plain " + (cls || ""));
      for (const x of list) ul.appendChild(el("li", "", x));
      lists.appendChild(sub(title, ul));
    }

    const info = r.report || {};
    const note = [info.model, info.prompt_version ? "prompt " + info.prompt_version : "", sum.language].filter(Boolean).join(" · ");

    return card("Summary", note || "openai_summary",
      desc, more,
      sub("Genres", genres),
      sub("Tags", tags),
      add(el("div", "grid2"), sub("Vocals", vocals), sub("Production", production)),
      lists.childElementCount ? lists : null,
      sub("Search text", paragraph(sum.search_text)),
    );
  }

  // summaryReason: why the summary is missing, from its provider result
  function summaryReason(r) {
    const p = (r.providers || {}).openai_summary;
    if (!p) return "";
    const e = p.error || {};
    return [words(p.status || ""), e.code ? words(e.code) : "", e.message || ""].filter(Boolean).join(" — ");
  }

  function musicCard(m, r, dbg) {
    dbg = dbg || {};
    const f = m.features || {};
    const bars = el("div", "bars");
    for (const k of ["energy", "danceability", "valence", "acousticness", "instrumentalness", "speechiness", "liveness"]) {
      const v = f[k];
      if (typeof v !== "number") continue;
      const tr = el("span", "t"), fl = el("span", "f");
      fl.style.width = Math.max(0, Math.min(1, v)) * 100 + "%";
      tr.appendChild(fl);
      add(bars, el("span", "n", k), tr, el("span", "v", v.toFixed(2)));
    }

    const sp = m.spectral || {};
    const basics = kv([
      ["bpm", num(m.bpm, 2)], ["bpm confidence", m.bpm_confidence],
      ["key", m.key], ["scale", m.scale], ["camelot", m.camelot], ["time signature", m.time_signature],
      ["beats", m.beats && m.beats.length ? m.beats.length + " beats" : null],
      ["downbeats", m.downbeats && m.downbeats.length ? m.downbeats.length + " downbeats" : null],
    ]);

    const spectral = kv([
      ["centroid", fixed(sp.centroid, 0), "Hz"], ["bandwidth", fixed(sp.bandwidth, 0), "Hz"],
      ["rolloff", fixed(sp.rolloff, 0), "Hz"], ["flatness", num(sp.flatness, 4)],
    ]);

    const readings = (dbg.bpm_candidates || []).map((c) => row([[c.provider, "strong"], [num(c.bpm, 2), "num"], words(c.relation || "")]));

    const sources = [];
    for (const [k, v] of Object.entries(dbg.feature_readings || {})) {
      sources.push(row([[words(k), "strong"], v.provider, value(v.value), v.scale || ""]));
    }

    const top = add(el("div", "grid2"), basics, bars.childElementCount ? sub("Features (0..1)", bars) : null);
    return card("Music", "measured and algorithmic: never changed by the summary",
      top.childElementCount ? top : null,
      sub("BPM readings", table(["provider", "bpm", "relation"], readings)),
      sub("Spectral", spectral),
      sub("Rhythm", kvMap(m.rhythm)), sub("Harmony", kvMap(m.harmony)), sub("Melody", kvMap(m.melody)), sub("Stems", kvMap(m.stems)),
      sub("Feature sources", table(["feature", "provider", "value", "scale"], sources)),
      sub("Key readings", objectTable(dbg.key_readings)),
    );
  }

  // objectTable: a list of flat objects as a table, columns from the keys; a map as key/value rows
  function objectTable(x) {
    if (Array.isArray(x)) {
      const keys = [];
      for (const o of x) if (isObj(o)) for (const k of Object.keys(o)) if (!keys.includes(k)) keys.push(k);
      if (!keys.length) return null;
      return table(keys.map((k) => words(k)), x.filter(isObj).map((o) => row(keys.map((k) => value(o[k]) || ""))));
    }
    return kvMap(x);
  }

  const COLORS = { intro: "#6d7bbd", verse: "#5bb14f", chorus: "#c98a1b", bridge: "#c77d9c", outro: "#6d7bbd", instrumental: "#4f9aa8", break: "#777", solo: "#c9473f", pre: "#a0b04a", silence: "#333", unknown: "#555" };

  function structureCard(list, duration) {
    list = list || [];
    const rows = list.map((s) => row([[words(s.label || ""), "strong"], [time(s.start), "num"], [time(s.end), "num"], [num(s.confidence, 2), "num"], s.provider || ""]));
    let line = null;
    if (list.length && duration) {
      line = el("div", "timeline");
      for (const s of list) {
        const span = el("span", "", words(s.label || ""));
        span.style.width = Math.max(0, (s.end - s.start) / duration) * 100 + "%";
        span.style.background = COLORS[(s.label || "").toLowerCase()] || "#555";
        span.title = words(s.label || "") + " " + time(s.start) + "–" + time(s.end);
        line.appendChild(span);
      }
    }

    const hl = list.filter((s) => (s.label || "").toLowerCase() === "chorus").map((h) => row([[time(h.start), "num"], [time(h.end), "num"], [num(h.confidence, 2), "num"], h.provider || ""]));

    return card("Structure", null, line,
      table(["section", "start", "end", "confidence", "provider"], rows),
      sub("Choruses", table(["start", "end", "confidence", "provider"], hl)));
  }

  function lyricsCard(l, sum, dbg) {
    const alts = (dbg && dbg.lyrics_alternatives) || [];
    if (!l) return null;
    const sl = (sum && sum.lyrics) || {};
    const info = kv([
      ["available", l.available], ["language", l.language], ["languages", l.languages],
      ["language probability", num(l.language_probability, 3)], ["confidence", num(l.confidence, 3)],
      ["explicit", l.explicit ?? sl.explicit], ["sentiment", l.sentiment ?? sl.sentiment],
      ["topics", has(l.topics) ? l.topics : sl.topics], ["keywords", has(l.keywords) ? l.keywords : sl.keywords],
      ["source", [l.provider, l.model, l.source].filter(Boolean).join(" · ")],
      ["segments", l.segments && l.segments.length ? l.segments.length : null],
      ["alternatives", alts.length ? alts.map((a) => a.provider).join(", ") : null],
    ]);

    return card("Lyrics", "transcribed, never completed by AI",
      paragraph(l.summary || sl.summary),
      has(l.text) ? el("pre", "lyrics", l.text) : el("p", "empty", "No lyrics transcribed."),
      sub("Translation", paragraph(l.translation || sl.translation)),
      info);
  }

  function score(x) {
    if (typeof x.score !== "number") return "—";
    return num(x.score, 3) + (x.score_type ? " " + words(x.score_type) : "");
  }

  function similarArtists(list, sum) {
    list = list || [];
    const rows = list.map((a) => row([[a.name, "strong"], words(a.method || ""), (a.providers && a.providers.length ? a.providers : [a.provider]).join(", "), [score(a), "num"], [a.reason || "", "why"], ids(a.ids)]));
    return card("Similar artists", "style_inference is an AI opinion, not an acoustic match",
      table(["artist", "method", "provider", "score", "reason", "ids"], rows) || el("p", "empty", "None."));
  }

  function similarTracks(list, sum) {
    list = list || [];
    const rows = list.map((t) => row([[t.artist, "strong"], [t.title, "strong"], words(t.method || ""), (t.providers && t.providers.length ? t.providers : [t.provider]).join(", "), [score(t), "num"], t.verified ? "yes" : "no", [t.reason || "", "why"]]));
    return card("Similar tracks", "verified: found in a catalog",
      table(["artist", "title", "method", "provider", "score", "verified", "reason"], rows) || el("p", "empty", "None."));
  }

  function ids(m) {
    if (!isObj(m)) return "";
    return Object.entries(m).filter(([, v]) => v).map(([k, v]) => k + ":" + v).join(" ");
  }

  function recognitionCard(rec) {
    if (!rec) return null;
    const main = kv([
      ["matched", rec.matched], ["artist", rec.artist], ["title", rec.title], ["album", rec.album],
      ["release date", rec.release_date], ["label", rec.label], ["isrc", rec.isrc], ["upc", rec.upc],
      ["score", score(rec) === "—" ? null : score(rec)], ["offset", rec.offset, "s"], ["provider", rec.provider],
      ["ids", ids(rec.ids) || null], ["links", rec.links ? Object.keys(rec.links).join(", ") : null],
    ]);
    const rows = (rec.matches || []).map((x) => row([[x.provider, "strong"], x.matched ? "yes" : "no", x.artist || "", x.title || "", [score(x), "num"]]));
    return card("Recognition", "released music only", main, sub("Every provider", table(["provider", "matched", "artist", "title", "score"], rows)));
  }

  function technicalCard(t) {
    const l = t.loudness || {}, q = t.quality || {}, s = t.silence || {}, d = t.dynamics || {}, a = t.artwork || {};
    const format = kv([
      ["duration", num(t.duration, 3), "s"], ["size", bytes(t.size)], ["format", t.format], ["codec", t.codec],
      ["bitrate", t.bitrate ? Math.round(t.bitrate / 1000) + "" : null, "kbps"], ["sample rate", t.sample_rate, "Hz"],
      ["bit depth", t.bit_depth, "bit"], ["channels", t.channels], ["layout", t.channel_layout], ["lossless", t.lossless],
      ["sha256", t.sha256], ["source", t.source],
    ], true);
    const loud = kv([
      ["integrated", fixed(l.integrated_lufs, 1), "LUFS"], ["range (LRA)", fixed(l.lra, 1), "LU"],
      ["short-term max", fixed(l.short_term_max_lufs, 1), "LUFS"], ["momentary max", fixed(l.momentary_max_lufs, 1), "LUFS"],
      ["true peak", fixed(l.true_peak_dbtp, 2), "dBTP"], ["sample peak", fixed(l.sample_peak_dbfs, 2), "dBFS"],
      ["rms", fixed(l.rms_dbfs, 2), "dBFS"], ["gating threshold", fixed(l.integrated_threshold, 1), "LUFS"],
      ["crest factor", fixed(d.crest_factor_db, 2), "dB"], ["plr", fixed(d.plr_db, 2), "dB"],
    ], true);
    const qual = kv([
      ["clipping", q.clipping], ["clipped samples", q.clipped_samples], ["dc offset", num(q.dc_offset, 6)],
      ["stereo correlation", num(q.stereo_correlation, 3)], ["noise floor", fixed(q.noise_floor_dbfs, 1), "dBFS"],
      ["silence at start", num(s.start, 2), "s"], ["silence at end", num(s.end, 2), "s"], ["silence total", num(s.total, 2), "s"],
      ["artwork", a.present ? [a.codec, a.width && a.height ? a.width + "×" + a.height : ""].filter(Boolean).join(" ") || "yes" : a.present === false ? "no" : null],
    ], true);

    return card("Technical", "ffmpeg / ffprobe, measured on the original signal",
      add(el("div", "grid2"), sub("File", format), sub("Loudness", loud), sub("Quality", qual)),
      sub("Embedded tags", kvMap(t.metadata)));
  }

  function vectorsCard(emb, fps) {
    const rows = (emb || []).map((e) => row([[e.type, "strong"], e.provider, e.model + (e.version ? " " + e.version : ""), [e.dimensions, "num"], e.normalized === true ? "yes" : e.normalized === false ? "no" : "—", e.aggregation || "", [e.segments || "", "num"]]));
    const frows = (fps || []).map((f) => row([[f.provider, "strong"], f.algorithm + (f.version ? " " + f.version : ""), [time(f.duration), "num"], [(f.fingerprint || "").length + " chars", "num"]]));
    return card("Embeddings and fingerprints", "the vectors are in the json",
      table(["type", "provider", "model", "dims", "normalized", "aggregation", "segments"], rows),
      sub("Fingerprints", table(["provider", "algorithm", "duration", "size"], frows)),
      !rows.length && !frows.length ? el("p", "empty", "None.") : null);
  }

  const ORDER = { complete: 0, partial: 1, failed: 2, timeout: 2, skipped: 3, unavailable: 4, disabled: 5 };

  function providersCard(map, cost, dbg) {
    const dp = (dbg && dbg.providers) || {};
    const names = Object.keys(map).sort((a, b) => (ORDER[map[a].status] ?? 9) - (ORDER[map[b].status] ?? 9) || a.localeCompare(b));
    const rows = names.map((n) => {
      const p = map[n];
      const e = p.error || {};
      const off = p.status !== "complete" && p.status !== "partial";
      const cls = p.status === "complete" ? "ok" : p.status === "partial" ? "warn" : (p.status === "failed" || p.status === "timeout") ? "bad" : "muted";
      const why = [e.code ? words(e.code) : "", e.message && e.message !== e.code ? e.message : "", (p.warnings || []).join("; ")].filter(Boolean).join(" — ");
      return row([
        [n, "strong"],
        el("span", "chip " + cls, p.status),
        (dp[n] && dp[n].kind) || "",
        [p.model || "", ""],
        [p.elapsed_ms ? (p.elapsed_ms / 1000).toFixed(1) + " s" : "", "num"],
        [cost.providers && n in cost.providers ? usd(cost.providers[n]) : "", "num"],
        [why + (p.reused ? (why ? " — " : "") + "reused" : ""), "why"],
      ], off ? "off" : "");
    });
    const ok = names.filter((n) => map[n].status === "complete" || map[n].status === "partial").length;
    return card("Providers", ok + " of " + names.length + " gave results", table(["provider", "status", "kind", "model", "time", "cost", "reason"], rows));
  }

  function usageCard(r) {
    const u = r.usage || {}, c = r.cost || {};
    const info = r.report || {};
    return card("Cost and usage", c.estimated ? "estimated, not billing" : null,
      add(el("div", "grid2"),
        kv([["total", usd(c.total)], ["budget", usd(c.budget)], ["currency", c.currency]]),
        kv([["input tokens", u.input_tokens], ["output tokens", u.output_tokens], ["audio seconds", num(u.audio_seconds, 1)], ["cpu seconds", num(u.cpu_seconds, 1)], ["gpu seconds", num(u.gpu_seconds, 1)]]),
        kv([["model", info.model], ["prompt", info.prompt_version ? info.prompt_version + " · " + (info.prompt_sha256 || "").slice(0, 12) : null], ["schema", info.schema_version], ["language", info.language], ["air", info.app_version]]),
      ));
  }

  function problemsCard(warnings, errors, providers) {
    const w = el("ul", "plain warnings");
    for (const x of warnings || []) w.appendChild(el("li", "", x));
    const e = el("ul", "plain errors");
    for (const x of errors || []) e.appendChild(el("li", "", (x.code ? words(x.code) + ": " : "") + (x.message || "")));
    for (const [n, p] of Object.entries(providers || {})) {
      if (!p || !p.error) continue;
      e.appendChild(el("li", "", n + ": " + (p.error.code ? words(p.error.code) + ": " : "") + (p.error.message || "")));
    }
    return card("Warnings and errors", null, e.childElementCount ? e : null, w.childElementCount ? w : null);
  }

  // the checks -------------------------------------------------------------

  function enqueue(files) {
    for (const f of files) queue.push(f);
    showQueue();
    if (!busy) next();
  }

  function next() {
    if (busy || !queue.length) return;
    upload(queue.shift());
  }

  function upload(file) {
    working(file.name);

    const form = new FormData();
    if (profileSel.value) form.append("profile", profileSel.value);
    form.append("file", file, file.name);

    const xhr = new XMLHttpRequest();
    current = { id: null, name: file.name, xhr };

    xhr.open("POST", "/api/checks");
    xhr.setRequestHeader(HEADER, "1");
    xhr.responseType = "json";

    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) progress((e.loaded / e.total) * UPLOAD, "uploading… " + Math.round((e.loaded / e.total) * 100) + "%");
    };

    xhr.onload = () => {
      const out = xhr.response || {};
      if (xhr.status === 401) {
        busy = false;
        queue.unshift(file);
        showLogin();
        return;
      }
      if (xhr.status !== 200) {
        failed(out.message || ("upload failed: http " + xhr.status));
        return;
      }
      current.id = out.id;
      progress(UPLOAD, "queued…");
      poll(out.id);
    };

    xhr.onerror = () => failed("upload failed: the connection broke");
    xhr.onabort = () => { idle("cancelled"); next(); };

    xhr.send(form);
  }

  const STAGES = {
    queued: "waiting for a free slot…",
    received: "received…",
    downloading: "reading the file…",
    preparing: "probing the audio…",
    technical: "measuring…",
    analyzing: "analyzing…",
    transcribing: "transcribing…",
    aggregating: "writing the summary…",
    embedding: "embedding…",
    publishing: "assembling the report…",
    cancelling: "cancelling…",
  };

  async function poll(id) {
    let check;
    try {
      check = await api("GET", "/api/checks/" + id);
    } catch (e) {
      if (e.message !== "unauthorized") failed(e.message);
      return;
    }

    if (!current || current.id !== id) return;

    if (check.finished) {
      progress(100);
      fill.style.width = "100%";
      setTimeout(() => result(check), 200);
      return;
    }

    const pct = UPLOAD + (check.progress || 0) * (100 - UPLOAD) / 100;
    const count = check.providers_total
      ? (check.providers_complete + check.providers_failed) + " / " + check.providers_total + " providers" + (check.providers_failed ? " (" + check.providers_failed + " failed)" : "")
      : "";
    progress(pct, STAGES[check.stage] || words(check.stage || "") + "…", count);

    setTimeout(() => poll(id), 700);
  }

  function failed(message) {
    idle(message);
    next();
  }

  async function cancel() {
    if (!busy || !current) return;
    if (current.xhr && current.id === null) {
      current.xhr.abort();
      return;
    }
    cancelLink.hidden = true;
    try {
      await api("DELETE", "/api/checks/" + current.id);
    } catch (e) { /* the poll shows the end */ }
  }

  // json and history -------------------------------------------------------

  function reportJSON() {
    return JSON.stringify(current.view.result, null, 2);
  }

  function openJSON() {
    if (!current || !current.view) return;
    panelTitle.textContent = current.name;
    json.hidden = false;
    historyList.hidden = true;
    copyLink.hidden = false;
    downloadLink.hidden = false;
    json.innerHTML = highlight(reportJSON());
    panel.hidden = false;
  }

  async function openHistory() {
    let list;
    try {
      list = await api("GET", "/api/checks");
    } catch (e) {
      return;
    }

    panelTitle.textContent = "checks of the last hour";
    json.hidden = true;
    historyList.hidden = false;
    copyLink.hidden = true;
    downloadLink.hidden = true;
    historyList.textContent = "";

    for (const c of list) {
      const s = c.summary || {};
      const li = el("li");
      const status = el("span", "chip " + (s.status || ""), s.status || (c.finished ? "—" : "running"));
      const head = [s.genre ? words(s.genre) : "", s.bpm ? num(s.bpm, 0) + " bpm" : "", s.key || "", s.lufs != null ? fixed(s.lufs, 1) + " LUFS" : ""].filter(Boolean).join(" · ");
      add(li, add(el("span"), status), el("span", "f", c.name), el("span", "h", head), el("span", "t", new Date(c.created * 1000).toLocaleTimeString()));
      li.addEventListener("click", () => showCheck(c.id));
      historyList.appendChild(li);
    }

    if (!list.length) historyList.appendChild(el("li", "", "nothing yet"));
    panel.hidden = false;
  }

  async function showCheck(id) {
    if (busy) return;
    try {
      const check = await api("GET", "/api/checks/" + id);
      closePanel();
      if (check.finished) result(check);
    } catch (e) { /* gone */ }
  }

  function closePanel() {
    panel.hidden = true;
  }

  // highlight colors a json text; the text is escaped first
  function highlight(text) {
    const escaped = text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    return escaped.replace(/("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)/g,
      (m, str, colon, lit, n) => {
        if (str) return colon ? '<span class="k">' + str + "</span>" + colon : '<span class="s">' + str + "</span>";
        if (lit) return '<span class="b">' + lit + "</span>";
        return '<span class="n">' + n + "</span>";
      });
  }

  function copyJSON() {
    navigator.clipboard.writeText(reportJSON()).then(() => {
      copyLink.textContent = "copied";
      setTimeout(() => { copyLink.textContent = "copy"; }, 1200);
    });
  }

  function downloadJSON() {
    if (!current || !current.view) return;
    const url = URL.createObjectURL(new Blob([reportJSON()], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = (current.name || "track").replace(/\.[^.]+$/, "") + ".air.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  // the password -----------------------------------------------------------

  function showLogin() {
    busy = false;
    login.hidden = false;
    historyLink.hidden = true;
    logoutLink.hidden = true;
    profileBox.hidden = true;
    password.value = "";
    password.focus();
  }

  async function submitLogin(e) {
    e.preventDefault();
    loginError.textContent = "";

    try {
      await api("POST", "/api/login", { password: password.value });
    } catch (err) {
      loginError.textContent = err.message;
      login.classList.remove("shake");
      void login.offsetWidth;
      login.classList.add("shake");
      password.select();
      return;
    }

    await ready();
    opened();
    next();
  }

  // a link with #<id> opens that report
  function opened() {
    const id = location.hash.slice(1);
    if (/^[0-9a-f]{8,64}$/.test(id)) showCheck(id);
  }

  async function ready() {
    login.hidden = true;
    historyLink.hidden = false;
    logoutLink.hidden = !authNeeded;
    idle();

    try {
      const info = await api("GET", "/api/info");
      envEl.textContent = info.env ? info.env + (info.version ? " · " + info.version : "") : "";
      envEl.className = info.env || "";
      profileSel.textContent = "";
      for (const p of info.profiles || []) {
        const o = el("option", "", p);
        o.value = p;
        if (p === info.profile) o.selected = true;
        profileSel.appendChild(o);
      }
      profileBox.hidden = !(info.profiles || []).length;
      providersLine.textContent = (info.providers || []).length ? "enabled: " + info.providers.join(", ") : "";
    } catch (e) { /* the page still works */ }
  }

  // the events -------------------------------------------------------------

  start.addEventListener("click", () => {
    if (!busy && login.hidden) fileInput.click();
  });

  fileInput.addEventListener("change", () => {
    enqueue(Array.from(fileInput.files));
    fileInput.value = "";
  });

  let depth = 0;
  window.addEventListener("dragenter", (e) => {
    if (!login.hidden) return;
    e.preventDefault();
    depth++;
    drop.hidden = false;
  });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("dragleave", () => {
    depth = Math.max(0, depth - 1);
    if (!depth) drop.hidden = true;
  });
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    depth = 0;
    drop.hidden = true;
    if (!login.hidden) return;
    const files = Array.from(e.dataTransfer.files || []);
    if (files.length) enqueue(files);
  });

  home.addEventListener("click", (e) => {
    e.preventDefault();
    if (busy) return;
    history.replaceState(null, "", location.pathname);
    idle();
  });
  cancelLink.addEventListener("click", (e) => { e.preventDefault(); cancel(); });
  historyLink.addEventListener("click", (e) => { e.preventDefault(); openHistory(); });
  closeLink.addEventListener("click", (e) => { e.preventDefault(); closePanel(); });
  copyLink.addEventListener("click", (e) => { e.preventDefault(); copyJSON(); });
  downloadLink.addEventListener("click", (e) => { e.preventDefault(); downloadJSON(); });
  logoutLink.addEventListener("click", async (e) => {
    e.preventDefault();
    await api("POST", "/api/logout").catch(() => {});
    showLogin();
  });
  login.addEventListener("submit", submitLogin);

  // Esc closes the panel, then cancels a running check
  document.addEventListener("keydown", (e) => {
    if (e.key !== "Escape") return;
    if (!panel.hidden) {
      closePanel();
      return;
    }
    cancel();
  });

  // the start: password or the page
  (async function () {
    try {
      const s = await (await fetch("/api/session", { credentials: "same-origin" })).json();
      authNeeded = s.auth;
      if (s.auth && !s.ok) {
        showLogin();
        return;
      }
    } catch (e) { /* offline: the first call tells */ }
    await ready();
    opened();
  })();

})();

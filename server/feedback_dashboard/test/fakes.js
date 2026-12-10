"use strict";
// Small stand-ins for the Google services server.js uses, so it runs under Node (node --test). Only what server.js
// calls is here. Bytes are signed (-128..127), as Apps Script gives them.
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const signed = (buf) => Array.from(buf, (b) => (b > 127 ? b - 256 : b));
const unsigned = (arr) => Buffer.from(arr.map((b) => b & 255));

class FakeRange {
  constructor(sheet, row, col, rows, cols) {
    Object.assign(this, { sheet, row, col, rows, cols });
  }
  getValues() {
    const out = [];
    for (let r = 0; r < this.rows; r++) {
      const src = this.sheet.rows[this.row - 1 + r] || [];
      const line = [];
      for (let c = 0; c < this.cols; c++) line.push(src[this.col - 1 + c] === undefined ? "" : src[this.col - 1 + c]);
      out.push(line);
    }
    return out;
  }
  setValues(values) {
    if (values.length !== this.rows || values.some((v) => v.length !== this.cols)) throw new Error("size mismatch");
    values.forEach((line, r) => {
      const at = this.row - 1 + r;
      while (this.sheet.rows.length <= at) this.sheet.rows.push([]);
      line.forEach((v, c) => (this.sheet.rows[at][this.col - 1 + c] = v));
    });
    return this;
  }
  setNumberFormat(f) {
    for (let r = 0; r < this.rows; r++) this.sheet.formats[this.row + r] = f;
    return this;
  }
}

class FakeSheet {
  constructor(name) {
    this.name = name;
    this.rows = [];
    this.formats = {}; // row number -> number format set on it
  }
  getName() {
    return this.name;
  }
  getLastRow() {
    return this.rows.length;
  }
  getRange(row, col, rows = 1, cols = 1) {
    if (row < 1 || col < 1 || rows < 1 || cols < 1) throw new Error("bad range");
    return new FakeRange(this, row, col, rows, cols);
  }
  appendRow(row) {
    this.rows.push(row.slice());
    return this;
  }
  deleteRow(row) {
    this.rows.splice(row - 1, 1);
  }
  setFrozenRows() {}
}

function makeGoogle({ active = "owner@example.com", effective = "owner@example.com" } = {}) {
  const g = { active, effective, logs: [], items: new Map(), props: new Map(), fetches: [], fetchAnswers: [],
    calls: [], noAccess: false, editorsThrow: false, trashThrows: false, nextId: 1 };
  const newId = (p) => `${p}${g.nextId++}`;
  // the script itself is a Drive file of its owner's (who may differ from whoever runs it)
  g.items.set("script0", { id: "script0", kind: "script", name: "PostTerra feedback", owner: "owner@example.com" });

  const blob = (bytes, mime, name) => ({
    getBytes: () => bytes.slice(),
    getContentType: () => mime,
    getName: () => name,
  });
  const file = (rec) => ({
    getId: () => rec.id,
    getName: () => rec.name,
    getBlob: () => blob(rec.bytes, rec.mime, rec.name),
    setTrashed: (t) => {
      if (g.trashThrows) throw new Error("Only the owner can move this to the bin");
      rec.trashed = !!t;
    },
    makeCopy: (name, folder) => {
      const id = newId("file");
      g.items.set(id, { ...rec, id, name, parent: folder.getId(), trashed: false });
      return file(g.items.get(id));
    },
  });
  const folder = (rec) => ({
    getId: () => rec.id,
    getName: () => rec.name,
    getUrl: () => `https://drive.google.com/drive/folders/${rec.id}`,
    createFolder: (name) => makeFolder(name, rec.id),
    createFile: (b) => {
      const id = newId("file");
      g.items.set(id, { id, kind: "file", name: b.getName(), mime: b.getContentType(), bytes: b.getBytes(),
        parent: rec.id, trashed: false });
      return file(g.items.get(id));
    },
  });
  const makeFolder = (name, parent = "root") => {
    const id = newId("folder");
    g.items.set(id, { id, kind: "folder", name, parent });
    return folder(g.items.get(id));
  };
  const spreadsheet = (rec) => ({
    getId: () => rec.id,
    getUrl: () => `https://docs.google.com/spreadsheets/d/${rec.id}/edit`,
    getSheetByName: (n) => rec.sheets.find((s) => s.name === n) || null,
    insertSheet: (n) => {
      const s = new FakeSheet(n);
      rec.sheets.push(s);
      return s;
    },
    getSheets: () => rec.sheets.slice(),
    deleteSheet: (s) => {
      rec.sheets = rec.sheets.filter((x) => x !== s);
    },
    getEditors: () => {
      if (g.editorsThrow) throw new Error("You need edit access");
      return [];
    },
  });

  g.storageLimit = 15000000000; // a free account's 15 GB
  g.storageUsed = 0;
  g.DriveApp = {
    createFolder: (name) => makeFolder(name),
    getStorageLimit: () => g.storageLimit,
    getStorageUsed: () => g.storageUsed,
    getFolderById: (id) => {
      const rec = g.items.get(id);
      if (!rec || rec.kind !== "folder" || g.noAccess) throw new Error("No item with the given ID could be found");
      return folder(rec);
    },
    getFileById: (id) => {
      const rec = g.items.get(id);
      if (!rec || g.noAccess) throw new Error("No item with the given ID could be found");
      if (rec.kind === "script") {
        if (g.driveUnticked) {
          throw new Error("You do not have permission to call DriveApp.getFileById. Required permissions: " +
            "https://www.googleapis.com/auth/drive");
        }
        return { getId: () => id, getOwner: () => (rec.owner ? { getEmail: () => rec.owner } : null) };
      }
      return rec.kind === "sheet" ? { getId: () => id, moveTo: (f) => (rec.parent = f.getId()) } : file(rec);
    },
  };
  g.SpreadsheetApp = {
    create: (name) => {
      const id = newId("sheet");
      g.items.set(id, { id, kind: "sheet", name, parent: "root", sheets: [new FakeSheet("Sheet1")] });
      return spreadsheet(g.items.get(id));
    },
    openById: (id) => {
      const rec = g.items.get(id);
      if (g.sheetsUnticked) { // the visitor left the Sheets box unticked on Google's permission screen
        throw new Error("You do not have permission to call SpreadsheetApp.openById. Required permissions: " +
          "https://www.googleapis.com/auth/spreadsheets");
      }
      if (!rec || rec.kind !== "sheet" || g.noAccess) throw new Error("You do not have permission to access it");
      return spreadsheet(rec);
    },
    openByUrl: (url) => {
      const m = /\/d\/([A-Za-z0-9_-]+)/.exec(url);
      return g.SpreadsheetApp.openById(m ? m[1] : "");
    },
    flush: () => g.calls.push("flush"),
  };
  // Google's permission screen lets people untick boxes; requireAllScopes then stops the run and asks again
  g.ScriptApp = { getScriptId: () => "script0", AuthMode: { FULL: "FULL" }, getOAuthToken: () => "token",
    getAuthorizationInfo: () => ({ getAuthorizationUrl: () => (g.authUrl === undefined ?
      "https://accounts.google.com/o/oauth2/auth?client_id=fake&scope=sheets" : g.authUrl) }),
    requireAllScopes: (mode) => {
      g.calls.push("requireAllScopes " + mode);
      if (g.scopesMissing) throw new Error("Authorization is required to perform that action.");
    } };
  g.Utilities = {
    base64Decode: (s) => {
      s = String(s);
      if (!/^[A-Za-z0-9+/]*={0,2}$/.test(s) || s.length % 4 !== 0) throw new Error("Could not decode string.");
      return signed(Buffer.from(s, "base64"));
    },
    base64Encode: (bytes) => unsigned(bytes).toString("base64"),
    newBlob: (bytes, mime, name) => blob(bytes, mime, name),
  };
  g.LockService = { getScriptLock: () => ({ waitLock: () => g.calls.push("lock"), tryLock: () => true,
    releaseLock: () => g.calls.push("release") }) };
  g.Session = {
    getActiveUser: () => ({ getEmail: () => g.active }),
    getEffectiveUser: () => ({ getEmail: () => g.effective }),
  };
  g.PropertiesService = {
    getScriptProperties: () => ({
      getProperty: (k) => (g.props.has(k) ? g.props.get(k) : null),
      setProperty(k, v) {
        g.props.set(k, String(v));
        return this;
      },
      deleteProperty(k) {
        g.props.delete(k);
        return this;
      },
    }),
  };
  g.ContentService = {
    MimeType: { JSON: "JSON", TEXT: "TEXT" },
    createTextOutput: (s) => ({
      content: s,
      mime: "TEXT",
      setMimeType(m) {
        this.mime = m;
        return this;
      },
      getContent() {
        return this.content;
      },
    }),
  };
  g.HtmlService = {
    XFrameOptionsMode: { DEFAULT: "DEFAULT", ALLOWALL: "ALLOWALL" },
    createHtmlOutput: (h) => ({
      html: String(h),
      title: "",
      setTitle(t) {
        this.title = t;
        return this;
      },
      addMetaTag() {
        return this;
      },
      getContent() {
        return this.html;
      },
    }),
  };
  g.UrlFetchApp = {
    fetch: (url, opts) => {
      g.fetches.push({ url, opts });
      const a = g.fetchAnswers.length ? g.fetchAnswers.shift() : { code: 200, text: "{}" };
      if (a.throws) throw new Error(a.throws);
      return { getResponseCode: () => a.code, getContentText: () => a.text, getHeaders: () => a.headers || {},
        getAllHeaders: () => a.headers || {} };
    },
  };
  g.Logger = { log: (...a) => g.logs.push(a.join(" ")) };

  // what tests read
  g.sheet = (name) => g.items.get(g.props.get("SHEET_ID")).sheets.find((s) => s.name === name);
  g.files = () => [...g.items.values()].filter((r) => r.kind === "file");
  return g;
}

function loadServer(g, dashboardHtml) {
  const ctx = vm.createContext({
    SpreadsheetApp: g.SpreadsheetApp, DriveApp: g.DriveApp, ScriptApp: g.ScriptApp, Utilities: g.Utilities,
    LockService: g.LockService,
    Session: g.Session, PropertiesService: g.PropertiesService, ContentService: g.ContentService,
    HtmlService: g.HtmlService, UrlFetchApp: g.UrlFetchApp, Logger: g.Logger, console,
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, "..", "server.js"), "utf8"), ctx, { filename: "server.js" });
  if (dashboardHtml !== undefined) vm.runInContext(`var DASHBOARD_HTML = ${JSON.stringify(dashboardHtml)};`, ctx);
  return ctx;
}

const JPEG = (n) => Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.alloc(Math.max(0, n - 4), 7)]);

module.exports = { makeGoogle, loadServer, signed, unsigned, JPEG, FakeSheet };

/**
 * PostTerra feedback: the Google side of Help › Send feedback… in PostTerra SketchMapper.
 *
 * One script, two web-app deployments (docs/feedback-setup.md):
 *   - the receiving address (Execute as: Me, Who has access: Anyone): SketchMapper posts each report here (doPost);
 *   - the dashboard (Execute as: User accessing the web app, Who has access: Anyone with a Google account): the
 *     page (doGet) and its data (ptList, ptPicture, ptMark, ptNote, ptDelete), run with the visitor's own rights.
 * Reports are kept in the Drive folder "PostTerra feedback": the Sheet "PostTerra feedback reports" (tabs Reports
 * and Deleted) and the folder Pictures. Run setup() once before the first deployment.
 */

// ---------------------------------------------------------------------------------------------------------------
// Moving to another Google account later (docs/feedback-setup.md, "Moving to another account"). Leave these empty
// until then. Fill in, save, then pick the function in the Run menu.
var MOVE_TO_RECEIVER = ""; // old account: the NEW receiving address (…/exec), then run moveTo
var MOVE_TO_DASHBOARD = ""; // old account: the NEW dashboard address, shown on the old dashboard
var BRING_OVER_FROM = ""; // new account: the OLD "PostTerra feedback reports" Sheet's link, then run bringOver
// ---------------------------------------------------------------------------------------------------------------

const KINDS = ["Problem", "Idea", "Praise", "Criticism"];
const STATUSES = ["New", "Seen", "Done"];
const MAX_MESSAGE = 4000;
const MAX_CONTACT = 120;
const MAX_DETAILS = 8000;
const MAX_PICTURE = 1500000; // bytes of JPEG, decoded
const DAY_CAP = 500; // reports taken a day, in all
const DAY_PICTURE_BUDGET = 50000000; // bytes of pictures kept a day, in all; past it reports are kept without them
const PAGE_SIZE = 2000; // reports the dashboard loads at a time
const MAX_NOTE = 1000;
const HEADER = ["Received", "Sent", "ID", "Kind", "Rating", "Message", "Contact", "Details", "Picture", "Status",
  "Note", "Changed by", "Changed at"];
const COL = HEADER.reduce((m, h, i) => ((m[h] = i), m), {});
const ID_RE = /^[0-9a-f]{12}$/;
const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/; // the app's own check (feedback.py), so nothing it takes is refused
const NOT_OWNER = "Nothing done: only the owner of this script can run this, from the script editor.";
var BRING_OVER_MS = 270000; // bringOver stops before Google's 6-minute limit; running it again goes on

/** Characters in *s*, counted as the app counts them (an emoji is one, not two). */
function chars_(s) {
  return Array.from(s).length;
}

/** Save the sheet changes, then let the next run in (Google keeps writes back until the run ends otherwise). */
function unlock_(lock) {
  try {
    SpreadsheetApp.flush();
  } finally {
    lock.releaseLock();
  }
}

/** "" for the script's owner (the script editor's Run); otherwise the log line saying why not. Never a stranger on
 * the receiving address (Google gives no e-mail for them) nor anyone on the dashboard, which runs as its visitor.
 * Google's permission screen lets people untick boxes, so first ask again for any left unticked (in the script
 * editor this stops the run and shows that screen). */
function notOwner_() {
  if (typeof ScriptApp.requireAllScopes === "function") ScriptApp.requireAllScopes(ScriptApp.AuthMode.FULL);
  const tick = " Run it again and, on Google's permission screen, tick every box (Select all).";
  const me = String(Session.getEffectiveUser().getEmail() || "");
  if (!allowed_()) return NOT_OWNER + (me ? "" : " Google gave the script no e-mail address." + tick);
  let owner;
  try {
    owner = DriveApp.getFileById(ScriptApp.getScriptId()).getOwner();
  } catch (e) {
    return NOT_OWNER + " The script could not open its own file in Google Drive (" + e.message + ")." + tick;
  }
  if (!owner) {
    return NOT_OWNER + " The script is in a shared drive, where files have no single owner: make it in My Drive " +
      "instead (script.google.com, New project).";
  }
  if (String(owner.getEmail()).toLowerCase() !== me.toLowerCase()) {
    return NOT_OWNER + " Another Google account owns this script: run it signed in to that account.";
  }
  return "";
}

// --------------------------------------------------------------------------------------------- setting up
function setup() {
  const refused = notOwner_();
  if (refused) return Logger.log(refused);
  const props = PropertiesService.getScriptProperties();
  const known = (key, open) => {
    const id = props.getProperty(key);
    if (!id) return null;
    try {
      return open(id);
    } catch (e) {
      return null;
    }
  };
  let folder = known("FOLDER_ID", (id) => DriveApp.getFolderById(id));
  if (!folder) {
    folder = DriveApp.createFolder("PostTerra feedback");
    props.setProperty("FOLDER_ID", folder.getId());
  }
  if (!known("PICTURES_ID", (id) => DriveApp.getFolderById(id))) {
    props.setProperty("PICTURES_ID", folder.createFolder("Pictures").getId());
  }
  let ss = known("SHEET_ID", (id) => SpreadsheetApp.openById(id));
  if (!ss) {
    ss = SpreadsheetApp.create("PostTerra feedback reports");
    DriveApp.getFileById(ss.getId()).moveTo(folder);
    props.setProperty("SHEET_ID", ss.getId());
  }
  ["Reports", "Deleted"].forEach((name) => {
    const sheet = ss.getSheetByName(name) || ss.insertSheet(name);
    if (sheet.getLastRow() === 0) {
      sheet.appendRow(HEADER);
      sheet.setFrozenRows(1);
    }
  });
  const spare = ss.getSheetByName("Sheet1");
  if (spare && spare.getLastRow() === 0 && ss.getSheets().length > 1) ss.deleteSheet(spare);
  Logger.log("Set up. Reports are kept in the Drive folder \"PostTerra feedback\". Next: Deploy › New deployment " +
    "(see docs/feedback-setup.md).");
}

function sheets_() {
  const id = PropertiesService.getScriptProperties().getProperty("SHEET_ID");
  if (!id) throw new Error("NOT_SET_UP");
  const ss = SpreadsheetApp.openById(id);
  return { ss, reports: ss.getSheetByName("Reports"), deleted: ss.getSheetByName("Deleted") };
}

/** The 1-based row holding report *id* in *sheet*, or 0. */
function findRow_(sheet, id) {
  const last = sheet.getLastRow();
  if (last < 2) return 0;
  const ids = sheet.getRange(2, COL.ID + 1, last - 1, 1).getValues();
  for (let i = 0; i < ids.length; i++) if (String(ids[i][0]) === id) return i + 2;
  return 0;
}

// Sheets reads text that starts with = + - @ as a formula, and turns digits or dates into numbers. Rows are written
// as plain text ("@"), and such text gets a leading apostrophe (Sheets keeps it as text and hides the mark).
function cell_(v) {
  return typeof v === "string" && /^[=+\-@]/.test(v) ? "'" + v : v;
}

function uncell_(v) {
  return typeof v === "string" && /^'[=+\-@]/.test(v) ? v.slice(1) : v;
}

/** Write *row* (one value per HEADER column) as plain text at *rowNumber* of *sheet* (0: after the last row). */
function writeRow_(sheet, row, rowNumber) {
  const at = rowNumber || sheet.getLastRow() + 1;
  sheet.getRange(at, 1, 1, HEADER.length).setNumberFormat("@").setValues([row.map(cell_)]);
}

function readRow_(sheet, rowNumber) {
  return sheet.getRange(rowNumber, 1, 1, HEADER.length).getValues()[0].map(uncell_);
}

// --------------------------------------------------------------------------------------------- receiving
function answer_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}

/** {ok: true, report} when *obj* is a report as SketchMapper sends it, else {ok: false, why}. */
function checkReport_(obj) {
  const no = (why) => ({ ok: false, why: why });
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return no("not a report");
  if (obj.v !== 1) return no("unknown report version");
  if (typeof obj.id !== "string" || !ID_RE.test(obj.id)) return no("bad id");
  if (typeof obj.created !== "string" || obj.created.length > 40) return no("bad date");
  if (KINDS.indexOf(obj.kind) < 0) return no("bad kind");
  if (typeof obj.rating !== "number" || !Number.isInteger(obj.rating) || obj.rating < 0 || obj.rating > 5) {
    return no("bad rating");
  }
  if (typeof obj.message !== "string" || !obj.message.trim() || chars_(obj.message) > MAX_MESSAGE) {
    return no("bad message");
  }
  const contact = obj.contact === undefined ? "" : obj.contact;
  if (typeof contact !== "string" || chars_(contact) > MAX_CONTACT || (contact && !EMAIL_RE.test(contact))) {
    return no("bad contact");
  }
  const details = obj.details === undefined ? "" : obj.details;
  if (typeof details !== "string" || chars_(details) > MAX_DETAILS) return no("bad details");
  let picture = null;
  if (obj.picture !== undefined && obj.picture !== "") {
    if (typeof obj.picture !== "string") return no("bad picture");
    try {
      picture = Utilities.base64Decode(obj.picture);
    } catch (e) {
      return no("bad picture");
    }
    if (picture.length > MAX_PICTURE) return no("picture too big");
    if (picture.length < 3 || (picture[0] & 255) !== 0xff || (picture[1] & 255) !== 0xd8 ||
      (picture[2] & 255) !== 0xff) return no("picture is not a JPEG");
  }
  return { ok: true, report: { id: obj.id, created: obj.created, kind: obj.kind, rating: obj.rating,
    message: obj.message, contact: contact, details: details, picture: picture } };
}

/** Store a checked report once: {ok: true, id} (also when it was already stored, or stored and deleted since), or
 * {ok: false, why: "busy"}. Past the day's picture budget the report is kept without its picture. */
function storeReport_(report) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const s = sheets_();
    if (findRow_(s.reports, report.id) || findRow_(s.deleted, report.id)) return { ok: true, id: report.id };
    const props = PropertiesService.getScriptProperties();
    const today = new Date().toISOString().slice(0, 10);
    const sameDay = props.getProperty("DAY") === today;
    const count = sameDay ? Number(props.getProperty("DAY_COUNT") || 0) : 0;
    let pictureBytes = sameDay ? Number(props.getProperty("DAY_PICTURE_BYTES") || 0) : 0;
    if (count >= DAY_CAP) return { ok: false, why: "busy" };
    let pictureId = "", note = "";
    if (report.picture && pictureBytes + report.picture.length > DAY_PICTURE_BUDGET) {
      note = "The picture was not kept: today's picture limit was reached.";
    } else if (report.picture) {
      const pictures = DriveApp.getFolderById(props.getProperty("PICTURES_ID"));
      pictureId = pictures.createFile(Utilities.newBlob(report.picture, "image/jpeg", report.id + ".jpg")).getId();
      pictureBytes += report.picture.length;
    }
    const row = HEADER.map(() => "");
    row[COL.Received] = new Date().toISOString();
    row[COL.Sent] = report.created;
    row[COL.ID] = report.id;
    row[COL.Kind] = report.kind;
    row[COL.Rating] = report.rating;
    row[COL.Message] = report.message;
    row[COL.Contact] = report.contact;
    row[COL.Details] = report.details;
    row[COL.Picture] = pictureId;
    row[COL.Status] = "New";
    row[COL.Note] = note;
    writeRow_(s.reports, row);
    props.setProperty("DAY", today);
    props.setProperty("DAY_COUNT", String(count + 1));
    props.setProperty("DAY_PICTURE_BYTES", String(pictureBytes));
    return { ok: true, id: report.id };
  } finally {
    unlock_(lock);
  }
}

function doPost(e) {
  let obj;
  try {
    obj = JSON.parse((e && e.postData && e.postData.contents) || "");
  } catch (err) {
    return answer_({ ok: false, why: "not a report" });
  }
  const checked = checkReport_(obj);
  if (!checked.ok) return answer_(checked);
  const movedTo = PropertiesService.getScriptProperties().getProperty("MOVED_TO");
  if (movedTo) return answer_(forward_(movedTo, e.postData.contents, checked.report.id));
  try {
    return answer_(storeReport_(checked.report));
  } catch (err) {
    const why = String(err && err.message) === "NOT_SET_UP" ? "not set up yet: run setup" : "busy";
    return answer_({ ok: false, why: why });
  }
}

// --------------------------------------------------------------------------------------------- the dashboard
/** True when Google knows who the visitor is and the script runs as them (or they are the owner). */
function allowed_() {
  const active = String(Session.getActiveUser().getEmail() || "");
  return active !== "" && active === String(Session.getEffectiveUser().getEmail() || "");
}

function doGet(e) {
  if (e && e.parameter && e.parameter.probe) {
    return ContentService.createTextOutput("PostTerra feedback receiver " + ScriptApp.getScriptId());
  }
  if (!allowed_()) {
    // plain text, not a page: a page of this script could call its functions (google.script.run)
    if (!String(Session.getEffectiveUser().getEmail() || "")) {
      // the dashboard runs as its visitor, and Google gave no e-mail address for them (the receiving address runs
      // as the owner, whose address Google always gives): a box was left unticked when they approved the page
      return ContentService.createTextOutput("PostTerra feedback: Google did not give this page your e-mail " +
        "address (a box was left unticked when you approved it), so it cannot check your access. Go to " +
        "https://myaccount.google.com/permissions, remove PostTerra feedback, then open this page again and, on " +
        "Google's permission screen, tick Select all.");
    }
    return ContentService.createTextOutput("PostTerra feedback — nothing here.");
  }
  // the page learns which account opened it: Google may run its calls as another one (several accounts signed in)
  const me = String(Session.getActiveUser().getEmail()).replace(/[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
  return HtmlService.createHtmlOutput(DASHBOARD_HTML.replace("%PT_OPENED_AS%", () => me))
    .setTitle("PostTerra feedback").addMetaTag("viewport", "width=device-width, initial-scale=1");
}

/** The visitor's sheets. Otherwise Error "NO_ACCESS <their address>" (the folder is not shared with the account
 * Google ran this as), "NEEDS_PERMISSION <address to approve again>" (a box was left unticked on Google's
 * permission screen) or "NOT_SET_UP". */
function guard_() {
  const me = String(Session.getActiveUser().getEmail() || "");
  if (!allowed_()) throw new Error("NO_ACCESS " + me);
  try {
    return sheets_();
  } catch (e) {
    const why = String((e && e.message) || e);
    if (why === "NOT_SET_UP") throw new Error("NOT_SET_UP");
    if (/Required permissions|permission to call|Authorization is required/.test(why)) {
      let again = "";
      try {
        again = String(ScriptApp.getAuthorizationInfo(ScriptApp.AuthMode.FULL).getAuthorizationUrl() || "");
      } catch (e2) {
        again = "";
      }
      throw new Error("NEEDS_PERMISSION " + again);
    }
    throw new Error("NO_ACCESS " + me);
  }
}

function report_(values) {
  const v = (h) => values[COL[h]];
  const text = (h) => (v(h) === null || v(h) === undefined ? "" : String(v(h)));
  return { id: text("ID"), received: text("Received"), created: text("Sent"), kind: text("Kind"),
    rating: Number(v("Rating")) || 0, message: text("Message"), contact: text("Contact"), details: text("Details"),
    picture: text("Picture") !== "", status: text("Status") || "New", note: text("Note"),
    changedBy: text("Changed by"), changedAt: text("Changed at") };
}

/** The dashboard's data: the newest PAGE_SIZE reports after *offset* (newest first) and counts over all of them. */
function ptList(offset) {
  const s = guard_();
  const last = s.reports.getLastRow();
  const all = last < 2 ? [] : s.reports.getRange(2, 1, last - 1, HEADER.length).getValues()
    .map((row) => report_(row.map(uncell_)));
  all.sort((a, b) => (a.received < b.received ? 1 : a.received > b.received ? -1 : 0));
  const counts = { Problem: 0, Idea: 0, Praise: 0, Criticism: 0 };
  let newCount = 0, sum = 0, rated = 0;
  all.forEach((r) => {
    if (counts[r.kind] !== undefined) counts[r.kind]++;
    if (r.status === "New") newCount++;
    if (r.rating > 0) (sum += r.rating), rated++;
  });
  let canEdit = true;
  try {
    s.ss.getEditors();
  } catch (e) {
    canEdit = false;
  }
  const start = Math.max(0, Math.floor(Number(offset) || 0));
  return { me: String(Session.getActiveUser().getEmail()), canEdit: canEdit, total: all.length, newCount: newCount,
    counts: counts, average: rated ? Math.round((sum / rated) * 10) / 10 : null,
    reports: all.slice(start, start + PAGE_SIZE), more: start + PAGE_SIZE < all.length,
    moved: PropertiesService.getScriptProperties().getProperty("MOVED_DASHBOARD") || "" };
}

/** The report's picture as a data: address, or "". */
function ptPicture(id) {
  const s = guard_();
  const row = findRow_(s.reports, String(id));
  if (!row) return "";
  const fileId = String(readRow_(s.reports, row)[COL.Picture] || "");
  if (!fileId) return "";
  try {
    return "data:image/jpeg;base64," + Utilities.base64Encode(DriveApp.getFileById(fileId).getBlob().getBytes());
  } catch (e) {
    return "";
  }
}

/** Change report *id* with *change(values)* under the lock, noting who and when; the report as it is now. */
function update_(id, change) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const s = guard_();
    const row = findRow_(s.reports, String(id));
    if (!row) throw new Error("NOT_FOUND");
    const values = readRow_(s.reports, row);
    if (change(values) === false) return report_(values); // nothing to change
    values[COL["Changed by"]] = String(Session.getActiveUser().getEmail());
    values[COL["Changed at"]] = new Date().toISOString();
    writeRow_(s.reports, values, row);
    return report_(values);
  } finally {
    unlock_(lock);
  }
}

/** Mark report *id* New, Seen or Done; with *onlyIf*, only when it is that now (opening a New report marks it Seen,
 * and must never undo a teammate's mark). */
function ptMark(id, status, onlyIf) {
  if (STATUSES.indexOf(status) < 0) throw new Error("bad status");
  return update_(id, (values) => {
    if (onlyIf && String(values[COL.Status] || "New") !== String(onlyIf)) return false;
    values[COL.Status] = status;
  });
}

function ptNote(id, text) {
  const note = Array.from(String(text === undefined || text === null ? "" : text).trim()).slice(0, MAX_NOTE).join("");
  return update_(id, (values) => {
    values[COL.Note] = note;
  });
}

/** Move report *id* to the Deleted tab. Its picture goes to the Drive bin only when the owner deletes. */
function ptDelete(id) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const s = guard_();
    const row = findRow_(s.reports, String(id));
    if (!row) throw new Error("NOT_FOUND");
    const values = readRow_(s.reports, row);
    values[COL["Changed by"]] = String(Session.getActiveUser().getEmail());
    values[COL["Changed at"]] = new Date().toISOString();
    writeRow_(s.deleted, values);
    s.reports.deleteRow(row);
    if (values[COL.Picture]) {
      try {
        DriveApp.getFileById(String(values[COL.Picture])).setTrashed(true);
      } catch (e) {
        // only the file's owner may bin it: an editor's delete leaves the picture in Pictures
      }
    }
    return { ok: true };
  } finally {
    unlock_(lock);
  }
}

// --------------------------------------------------------------------------------------------- moving
const RECEIVER_RE = /^https:\/\/script\.google\.com\/macros\/s\/[A-Za-z0-9_-]+\/exec$/;

/** Pass a report on to the new receiving address: its answer when it took the report or said why not, else busy
 * (the app keeps the report and tries again later). */
function forward_(url, body, id) {
  try {
    const res = UrlFetchApp.fetch(url, { method: "post", contentType: "application/json; charset=utf-8",
      payload: body, followRedirects: true, muteHttpExceptions: true });
    if (res.getResponseCode() === 200) {
      const a = JSON.parse(res.getContentText());
      if (a && a.ok === true && a.id === id) return { ok: true, id: id };
      if (a && a.ok === false && typeof a.why === "string" && a.why) return { ok: false, why: a.why.slice(0, 200) };
    }
  } catch (e) {
    // no answer, or not JSON: the app keeps the report and tries again later
  }
  return { ok: false, why: "busy" };
}

/** Old account: send every report on to MOVE_TO_RECEIVER from now on (and show MOVE_TO_DASHBOARD). */
function moveTo() {
  const refused = notOwner_();
  if (refused) return Logger.log(refused);
  const receiver = String(MOVE_TO_RECEIVER || "").trim();
  const dashboard = String(MOVE_TO_DASHBOARD || "").trim();
  if (!RECEIVER_RE.test(receiver) || (dashboard && !RECEIVER_RE.test(dashboard))) {
    Logger.log("Nothing changed: MOVE_TO_RECEIVER (and MOVE_TO_DASHBOARD, if filled in) must be addresses like " +
      "https://script.google.com/macros/s/…/exec");
    return;
  }
  if (dashboard === receiver) {
    Logger.log("Nothing changed: MOVE_TO_RECEIVER and MOVE_TO_DASHBOARD are the same address. Use the new " +
      "account's Receiving address and its Dashboard address.");
    return;
  }
  let probe = "";
  try {
    const res = UrlFetchApp.fetch(receiver + "?probe=1", { followRedirects: true, muteHttpExceptions: true });
    probe = res.getResponseCode() === 200 ? String(res.getContentText()).trim() : "";
  } catch (e) {
    probe = "";
  }
  const m = /^PostTerra feedback receiver (\S+)$/.exec(probe);
  if (!m) {
    Logger.log("Nothing changed: MOVE_TO_RECEIVER did not answer as a PostTerra feedback receiving address. Use the " +
      "new account's Receiving address (Execute as: Me, Who has access: Anyone), with the latest code deployed.");
    return;
  }
  if (m[1] === ScriptApp.getScriptId()) {
    Logger.log("Nothing changed: MOVE_TO_RECEIVER is this script's own receiving address. Use the new account's.");
    return;
  }
  const props = PropertiesService.getScriptProperties();
  props.setProperty("MOVED_TO", receiver);
  if (dashboard) props.setProperty("MOVED_DASHBOARD", dashboard);
  Logger.log("Moved: reports sent here now go on to " + receiver + ". Run undoMove to stop.");
}

function undoMove() {
  const refused = notOwner_();
  if (refused) return Logger.log(refused);
  PropertiesService.getScriptProperties().deleteProperty("MOVED_TO").deleteProperty("MOVED_DASHBOARD");
  Logger.log("Reports are kept here again.");
}

/** New account: copy the reports (marks, notes, pictures) of the old Sheet BRING_OVER_FROM, skipping ids here. */
function bringOver() {
  const refused = notOwner_();
  if (refused) return Logger.log(refused);
  const started = Date.now();
  const from = String(BRING_OVER_FROM || "").trim();
  if (!from) {
    Logger.log("Nothing done: put the old \"PostTerra feedback reports\" Sheet's link in BRING_OVER_FROM first.");
    return;
  }
  const old = from.indexOf("/d/") >= 0 ? SpreadsheetApp.openByUrl(from) : SpreadsheetApp.openById(from);
  const tab = old.getSheetByName("Reports");
  const last = tab ? tab.getLastRow() : 0;
  if (last < 2) {
    Logger.log("Brought over 0 reports (0 pictures), skipped 0 already here.");
    return;
  }
  const head = tab.getRange(1, 1, 1, HEADER.length).getValues()[0].map(String);
  const rows = tab.getRange(2, 1, last - 1, HEADER.length).getValues();
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  let added = 0, pictures = 0, skipped = 0, unfinished = false;
  try {
    const s = sheets_();
    const folder = DriveApp.getFolderById(PropertiesService.getScriptProperties().getProperty("PICTURES_ID"));
    const here = new Set();
    [s.reports, s.deleted].forEach((sheet) => {
      const n = sheet.getLastRow();
      if (n > 1) sheet.getRange(2, COL.ID + 1, n - 1, 1).getValues().forEach((v) => here.add(String(uncell_(v[0]))));
    });
    for (const raw of rows) {
      if (Date.now() - started > BRING_OVER_MS) {
        unfinished = true;
        break;
      }
      const values = HEADER.map((h) => {
        const i = head.indexOf(h);
        return i < 0 ? "" : uncell_(raw[i]);
      });
      const id = String(values[COL.ID]);
      if (!ID_RE.test(id)) continue;
      if (here.has(id)) {
        skipped++;
        continue;
      }
      if (values[COL.Picture]) {
        try {
          values[COL.Picture] = DriveApp.getFileById(String(values[COL.Picture])).makeCopy(id + ".jpg", folder)
            .getId();
          pictures++;
        } catch (e) {
          values[COL.Picture] = "";
        }
      }
      writeRow_(s.reports, values);
      here.add(id);
      added++;
    }
  } finally {
    unlock_(lock);
  }
  Logger.log("Brought over " + added + " reports (" + pictures + " picture" + (pictures === 1 ? "" : "s") +
    "), skipped " + skipped + " already here." +
    (unfinished ? " Not finished (Google's time limit): run bringOver again to bring the rest." : ""));
}

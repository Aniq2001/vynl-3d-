/**
 * PostTerra feedback: the Google side of Help › Send feedback… in PostTerra SketchMapper.
 *
 * One script, two web-app deployments (docs/feedback-setup.md):
 *   - the receiving address (Execute as: Me, Who has access: Anyone): SketchMapper posts each report here (doPost);
 *   - the dashboard (Execute as: User accessing the web app, Who has access: Anyone with a Google account): the
 *     page (doGet) and its data (ptList, ptPicture, ptMark, ptNote, ptDelete), run with the visitor's own rights.
 * Reports are kept in the Drive folder "PostTerra feedback": the Sheet "PostTerra feedback reports" (tabs Reports
 * and Deleted) and the folders Pictures and Videos. Run setup() once before the first deployment, and again after
 * pasting a newer version of this file (it only adds what is missing).
 *
 * Reports come as v1 (at most one picture, as the first app versions send) or v2 (up to 5 pictures, and what its one
 * video is). A v2 report's video then comes in pieces ({v: 2, part_of, video, index, parts, data}), passed straight
 * into one Google Drive upload in parts ("resumable upload"); a piece answer is {ok: true, id, index}.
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
const DAY_PICTURE_BUDGET = 100000000; // bytes of pictures kept a day, in all; past it reports are kept without them
const MAX_PICTURES = 5; // pictures in one report
const MAX_VIDEO = 25000000; // bytes of one video
const MAX_VIDEO_NAME = 200;
const PIECE = 4194304; // a video comes in pieces of this many bytes (the last is smaller)
const DAY_VIDEO_BUDGET = 300000000; // bytes of videos taken a day, in all; past it reports are kept without them
const MIN_FREE = 1000000000; // with less free in Google Drive, reports are kept without pictures or videos
const VIDEO_TYPES = { "video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm",
  "video/x-matroska": ".mkv", "video/x-msvideo": ".avi", "video/x-ms-wmv": ".wmv" };
const UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable";
const NO_VIDEO = "no video wanted: ";
const PAGE_SIZE = 2000; // reports the dashboard loads at a time
const MAX_NOTE = 1000;
const HEADER = ["Received", "Sent", "ID", "Kind", "Rating", "Message", "Contact", "Details", "Picture", "Status",
  "Note", "Changed by", "Changed at", "More pictures", "Video"];
// "Picture": the first picture's Drive file; "More pictures": the others', comma-separated. "Video": "" (none),
// "Arriving <taken> of <parts>", "Did not arrive", or the video's Drive file once complete.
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
  if (!known("VIDEOS_ID", (id) => DriveApp.getFolderById(id))) {
    props.setProperty("VIDEOS_ID", folder.createFolder("Videos").getId());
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
    } else { // made by an earlier version: the columns added since go at the end
      const head = sheet.getRange(1, 1, 1, HEADER.length).getValues()[0].map(String);
      if (head[0] === HEADER[0] && head.some((h, i) => h !== HEADER[i])) {
        sheet.getRange(1, 1, 1, HEADER.length).setValues([HEADER]);
      }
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
/** A picture sent as base64: its bytes, or a string saying what is wrong with it. */
function picture_(text) {
  if (typeof text !== "string") return "bad picture";
  let bytes;
  try {
    bytes = Utilities.base64Decode(text);
  } catch (e) {
    return "bad picture";
  }
  if (bytes.length > MAX_PICTURE) return "picture too big";
  if (bytes.length < 3 || (bytes[0] & 255) !== 0xff || (bytes[1] & 255) !== 0xd8 || (bytes[2] & 255) !== 0xff) {
    return "picture is not a JPEG";
  }
  return bytes;
}

/** What a v2 report says about its video: the video, or a string saying what is wrong. */
function video_(v) {
  if (!v || typeof v !== "object" || Array.isArray(v)) return "bad video";
  if (typeof v.id !== "string" || !ID_RE.test(v.id)) return "bad video id";
  if (typeof v.name !== "string" || !v.name || chars_(v.name) > MAX_VIDEO_NAME) return "bad video name";
  if (typeof v.bytes !== "number" || !Number.isInteger(v.bytes) || v.bytes < 1 || v.bytes > MAX_VIDEO) {
    return "bad video size";
  }
  if (v.parts !== Math.ceil(v.bytes / PIECE)) return "bad video parts";
  if (!Object.prototype.hasOwnProperty.call(VIDEO_TYPES, v.type)) return "bad video type";
  return { id: v.id, name: v.name, bytes: v.bytes, parts: v.parts, type: v.type };
}

function checkReport_(obj) {
  const no = (why) => ({ ok: false, why: why });
  if (!obj || typeof obj !== "object" || Array.isArray(obj)) return no("not a report");
  if (obj.v !== 1 && obj.v !== 2) return no("unknown report version");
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
  const pictures = [];
  let video = null;
  if (obj.v === 1) {
    if (obj.picture !== undefined && obj.picture !== "") {
      const p = picture_(obj.picture);
      if (typeof p === "string") return no(p);
      pictures.push(p);
    }
  } else {
    if (obj.picture !== undefined) return no("bad picture");
    if (!Array.isArray(obj.pictures) || obj.pictures.length > MAX_PICTURES) return no("bad pictures");
    for (const text of obj.pictures) {
      const p = picture_(text);
      if (typeof p === "string") return no(p);
      pictures.push(p);
    }
    if (obj.video !== undefined && obj.video !== null) {
      video = video_(obj.video);
      if (typeof video === "string") return no(video);
    }
  }
  return { ok: true, report: { id: obj.id, created: obj.created, kind: obj.kind, rating: obj.rating,
    message: obj.message, contact: contact, details: details, pictures: pictures, video: video } };
}

/** A piece of a video, or the app saying it gave the video up: the checked piece, or {ok: false, why}. */
function checkPiece_(obj) {
  const no = (why) => ({ ok: false, why: why });
  if (typeof obj.part_of !== "string" || !ID_RE.test(obj.part_of)) return no("bad report id");
  if (typeof obj.video !== "string" || !ID_RE.test(obj.video)) return no("bad video id");
  if (obj.dropped === true) return { ok: true, piece: { part_of: obj.part_of, video: obj.video, dropped: true } };
  if (typeof obj.index !== "number" || !Number.isInteger(obj.index) || obj.index < 0) return no("bad piece index");
  if (typeof obj.parts !== "number" || !Number.isInteger(obj.parts) || obj.parts < 1 ||
    obj.parts > Math.ceil(MAX_VIDEO / PIECE) || obj.index >= obj.parts) return no("bad piece count");
  if (typeof obj.data !== "string" || !obj.data) return no("bad piece");
  return { ok: true, piece: { part_of: obj.part_of, video: obj.video, index: obj.index, parts: obj.parts,
    data: obj.data } };
}

/** Is there room in the owner's Google Drive for pictures and videos (MIN_FREE free, or no limit)? */
function room_() {
  try {
    const limit = Number(DriveApp.getStorageLimit());
    return !(limit > 0) || limit - Number(DriveApp.getStorageUsed()) >= MIN_FREE;
  } catch (e) {
    return true;
  }
}

/** The Videos folder's id (made when a script set up by an earlier version gets its first video). */
function videosId_(props) {
  let id = props.getProperty("VIDEOS_ID");
  if (id) return id;
  id = DriveApp.getFolderById(props.getProperty("FOLDER_ID")).createFolder("Videos").getId();
  props.setProperty("VIDEOS_ID", id);
  return id;
}

/** A header of *res* by name in any case, or "". */
function header_(res, name) {
  const all = (res.getAllHeaders && res.getAllHeaders()) || res.getHeaders() || {};
  const key = Object.keys(all).find((k) => k.toLowerCase() === name.toLowerCase());
  const v = key === undefined ? "" : all[key];
  return Array.isArray(v) ? String(v[0] || "") : String(v || "");
}

/** Start one Google Drive upload in parts for *video* of report *id*: its session address, or "" when Google said
 * no (the app keeps the report and tries again later). */
function startUpload_(id, video, folderId) {
  try {
    const res = UrlFetchApp.fetch(UPLOAD_URL, { method: "post", contentType: "application/json; charset=UTF-8",
      headers: { Authorization: "Bearer " + ScriptApp.getOAuthToken(), "X-Upload-Content-Type": video.type,
        "X-Upload-Content-Length": String(video.bytes) },
      payload: JSON.stringify({ name: id + VIDEO_TYPES[video.type], parents: [folderId] }),
      muteHttpExceptions: true });
    return res.getResponseCode() === 200 ? header_(res, "Location") : "";
  } catch (e) {
    return "";
  }
}

/** Store a checked report once: {ok: true, id} (also when it was already stored, or stored and deleted since), or
 * {ok: false, why: "busy"}. Past the day's picture or video budget, or with Google Drive nearly full, the report is
 * kept without them (a note says so). A video is only started here: its pieces come next (storePiece_). */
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
    let videoBytes = sameDay ? Number(props.getProperty("DAY_VIDEO_BYTES") || 0) : 0;
    if (count >= DAY_CAP) return { ok: false, why: "busy" };
    const notes = [];
    const room = room_();
    if (!room && (report.pictures.length || report.video)) {
      notes.push("Pictures and videos were not kept: Google Drive has less than 1 GB free.");
    }
    let videoCell = "", upload = null;
    if (room && report.video) { // first, so a refusal from Google leaves nothing half kept
      if (videoBytes + report.video.bytes > DAY_VIDEO_BUDGET) {
        notes.push("The video was not kept: today's video limit was reached.");
      } else {
        const session = startUpload_(report.id, report.video, videosId_(props));
        if (!session) return { ok: false, why: "busy" };
        upload = { video: report.video.id, parts: report.video.parts, bytes: report.video.bytes,
          type: report.video.type, session: session, taken: 0 };
        videoBytes += report.video.bytes;
        videoCell = "Arriving 0 of " + report.video.parts;
      }
    }
    const pictureIds = [];
    if (room && report.pictures.length) {
      const folder = DriveApp.getFolderById(props.getProperty("PICTURES_ID"));
      let skipped = 0;
      report.pictures.forEach((p, i) => {
        if (pictureBytes + p.length > DAY_PICTURE_BUDGET) {
          skipped++;
          return;
        }
        const name = report.id + (i ? "-" + (i + 1) : "") + ".jpg";
        pictureIds.push(folder.createFile(Utilities.newBlob(p, "image/jpeg", name)).getId());
        pictureBytes += p.length;
      });
      if (skipped) {
        notes.push((report.pictures.length === 1 ? "The picture was" : skipped + " of the pictures were") +
          " not kept: today's picture limit was reached.");
      }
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
    row[COL.Picture] = pictureIds[0] || "";
    row[COL["More pictures"]] = pictureIds.slice(1).join(",");
    row[COL.Video] = videoCell;
    row[COL.Status] = "New";
    row[COL.Note] = notes.join(" ");
    writeRow_(s.reports, row);
    if (upload) props.setProperty("VIDEO_" + report.id, JSON.stringify(upload));
    props.setProperty("DAY", today);
    props.setProperty("DAY_COUNT", String(count + 1));
    props.setProperty("DAY_PICTURE_BYTES", String(pictureBytes));
    props.setProperty("DAY_VIDEO_BYTES", String(videoBytes));
    return { ok: true, id: report.id };
  } finally {
    unlock_(lock);
  }
}

/** Set report *id*'s Video cell (when its row is still there). */
function setVideoCell_(s, id, text) {
  const row = findRow_(s.reports, id);
  if (row) s.reports.getRange(row, COL.Video + 1, 1, 1).setNumberFormat("@").setValues([[text]]);
}

/** One piece of a video into its Drive upload, in order: {ok: true, id, index} once taken (also a piece taken
 * before), {ok: false, why: "busy"} to send it again later (out of order, or Google busy), or "no video wanted: …"
 * (the app then drops the video). The app's {dropped: true} marks the video as never arriving. */
function storePiece_(piece) {
  const id = piece.part_of;
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const s = sheets_();
    const props = PropertiesService.getScriptProperties();
    const key = "VIDEO_" + id;
    const raw = props.getProperty(key);
    const up = raw ? JSON.parse(raw) : null;
    if (piece.dropped) {
      if (up || findRow_(s.reports, id)) {
        const row = findRow_(s.reports, id);
        const cell = row ? String(readRow_(s.reports, row)[COL.Video] || "") : "";
        if (up || /^Arriving /.test(cell)) setVideoCell_(s, id, "Did not arrive");
      }
      props.deleteProperty(key);
      return { ok: true, id: id };
    }
    if (!up || up.video !== piece.video || up.parts !== piece.parts) {
      const row = findRow_(s.reports, id);
      const cell = row ? String(readRow_(s.reports, row)[COL.Video] || "") : "";
      if (row && cell && !/^(Arriving |Did not arrive)/.test(cell) && piece.index === piece.parts - 1) {
        return { ok: true, id: id, index: piece.index }; // the last piece again: its answer was lost
      }
      const why = findRow_(s.deleted, id) ? "the report was deleted" : !row ? "no such report" :
        "this report keeps no video";
      return { ok: false, why: NO_VIDEO + why };
    }
    if (piece.index < up.taken) return { ok: true, id: id, index: piece.index };
    if (piece.index > up.taken) return { ok: false, why: "busy" };
    let bytes;
    try {
      bytes = Utilities.base64Decode(piece.data);
    } catch (e) {
      return { ok: false, why: "bad piece" };
    }
    const start = piece.index * PIECE;
    const size = piece.index < up.parts - 1 ? PIECE : up.bytes - start;
    if (bytes.length !== size) return { ok: false, why: "bad piece" };
    let res;
    try {
      res = UrlFetchApp.fetch(up.session, { method: "put", contentType: up.type,
        headers: { Authorization: "Bearer " + ScriptApp.getOAuthToken(),
          "Content-Range": "bytes " + start + "-" + (start + size - 1) + "/" + up.bytes },
        payload: bytes, followRedirects: false, muteHttpExceptions: true });
    } catch (e) {
      return { ok: false, why: "busy" };
    }
    const code = res.getResponseCode();
    if (code === 308 && piece.index < up.parts - 1) {
      up.taken = piece.index + 1;
      props.setProperty(key, JSON.stringify(up));
      setVideoCell_(s, id, "Arriving " + up.taken + " of " + up.parts);
      return { ok: true, id: id, index: piece.index };
    }
    if ((code === 200 || code === 201) && piece.index === up.parts - 1) {
      let file = "";
      try {
        file = String(JSON.parse(res.getContentText()).id || "");
      } catch (e) {
        file = "";
      }
      if (!file) return { ok: false, why: "busy" };
      setVideoCell_(s, id, file);
      props.deleteProperty(key);
      return { ok: true, id: id, index: piece.index };
    }
    if (code === 404 || code === 410) { // Google forgot the upload (they last about a week): it cannot go on
      setVideoCell_(s, id, "Did not arrive");
      props.deleteProperty(key);
      return { ok: false, why: NO_VIDEO + "the upload expired" };
    }
    return { ok: false, why: "busy" };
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
  const isPiece = obj && typeof obj === "object" && obj.v === 2 && obj.part_of !== undefined;
  const checked = isPiece ? checkPiece_(obj) : checkReport_(obj);
  if (!checked.ok) return answer_(checked);
  const id = isPiece ? checked.piece.part_of : checked.report.id;
  const movedTo = PropertiesService.getScriptProperties().getProperty("MOVED_TO");
  if (movedTo) return answer_(forward_(movedTo, e.postData.contents, id));
  try {
    return answer_(isPiece ? storePiece_(checked.piece) : storeReport_(checked.report));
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
    picture: text("Picture") !== "", pictures: pictureIds_(values).length, video: videoState_(text("Video")),
    videoUrl: videoState_(text("Video")) === "ready" && /^[A-Za-z0-9_-]+$/.test(text("Video")) ?
      "https://drive.google.com/file/d/" + text("Video") + "/view" : "",
    status: text("Status") || "New", note: text("Note"),
    changedBy: text("Changed by"), changedAt: text("Changed at") };
}

/** Every picture's Drive file id of a report row, the first first. */
function pictureIds_(values) {
  const first = String(values[COL.Picture] || "");
  const more = String(values[COL["More pictures"]] || "").split(",").filter(Boolean);
  return (first ? [first] : []).concat(more);
}

/** The Video cell as the dashboard shows it: "" (none), "arriving <t> of <p>", "missing" or "ready". */
function videoState_(cell) {
  if (!cell) return "";
  const m = /^Arriving (\d+) of (\d+)$/.exec(cell);
  if (m) return "arriving " + m[1] + " of " + m[2];
  return cell === "Did not arrive" ? "missing" : "ready";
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

/** The report's picture number *index* (0, the first, by default) as a data: address, or "". */
function ptPicture(id, index) {
  const s = guard_();
  const row = findRow_(s.reports, String(id));
  if (!row) return "";
  const fileId = pictureIds_(readRow_(s.reports, row))[Math.max(0, Math.floor(Number(index) || 0))] || "";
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
    const files = pictureIds_(values);
    const video = String(values[COL.Video] || "");
    if (video && videoState_(video) === "ready") files.push(video);
    files.forEach((fileId) => {
      try {
        DriveApp.getFileById(fileId).setTrashed(true);
      } catch (e) {
        // only the file's owner may bin it: an editor's delete leaves it in Pictures or Videos
      }
    });
    try {
      PropertiesService.getScriptProperties().deleteProperty("VIDEO_" + String(id)); // pieces still coming: no more
    } catch (e) {
      // an editor may not change the script's properties: the pieces then go on into the bin's report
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
      if (a && a.ok === true && a.id === id) {
        return typeof a.index === "number" ? { ok: true, id: id, index: a.index } : { ok: true, id: id };
      }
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

/** New account: copy the reports (marks, notes, pictures, complete videos) of the old Sheet BRING_OVER_FROM,
 * skipping ids here. A video still arriving there is marked as not arrived. */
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
  let added = 0, pictures = 0, videos = 0, skipped = 0, unfinished = false;
  try {
    const s = sheets_();
    const props = PropertiesService.getScriptProperties();
    const folder = DriveApp.getFolderById(props.getProperty("PICTURES_ID"));
    const videoFolder = DriveApp.getFolderById(videosId_(props));
    const copy = (fileId, name, into) => {
      try {
        const f = DriveApp.getFileById(String(fileId));
        return f.makeCopy(name || f.getName(), into).getId();
      } catch (e) {
        return "";
      }
    };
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
      const copied = pictureIds_(values).map((fileId, i) => copy(fileId, id + (i ? "-" + (i + 1) : "") + ".jpg",
        folder)).filter(Boolean);
      pictures += copied.length;
      values[COL.Picture] = copied[0] || "";
      values[COL["More pictures"]] = copied.slice(1).join(",");
      const video = String(values[COL.Video] || "");
      if (videoState_(video) === "ready") {
        values[COL.Video] = copy(video, "", videoFolder) || "Did not arrive"; // its own name: .mp4, .mov…
        if (values[COL.Video] !== "Did not arrive") videos++;
      } else if (videoState_(video).indexOf("arriving") === 0) {
        values[COL.Video] = "Did not arrive"; // its pieces go to the old account's upload, which is not moved
      }
      writeRow_(s.reports, values);
      here.add(id);
      added++;
    }
  } finally {
    unlock_(lock);
  }
  Logger.log("Brought over " + added + " reports (" + pictures + " picture" + (pictures === 1 ? "" : "s") +
    (videos ? ", " + videos + " video" + (videos === 1 ? "" : "s") : "") + "), skipped " + skipped + " already here." +
    (unfinished ? " Not finished (Google's time limit): run bringOver again to bring the rest." : ""));
}

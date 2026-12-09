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
const PAGE_SIZE = 2000; // reports the dashboard loads at a time
const MAX_NOTE = 1000;
const HEADER = ["Received", "Sent", "ID", "Kind", "Rating", "Message", "Contact", "Details", "Picture", "Status",
  "Note", "Changed by", "Changed at"];
const COL = HEADER.reduce((m, h, i) => ((m[h] = i), m), {});
const ID_RE = /^[0-9a-f]{12}$/;
const EMAIL_RE = /^[^@\s]+@[^@\s]+\.[^@\s]+$/; // the app's own check (feedback.py), so nothing it takes is refused

// --------------------------------------------------------------------------------------------- setting up
function setup() {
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
  for (let i = 0; i < ids.length; i++) if (ids[i][0] === id) return i + 2;
  return 0;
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
  if (typeof obj.message !== "string" || !obj.message.trim() || obj.message.length > MAX_MESSAGE) {
    return no("bad message");
  }
  const contact = obj.contact === undefined ? "" : obj.contact;
  if (typeof contact !== "string" || contact.length > MAX_CONTACT || (contact && !EMAIL_RE.test(contact))) {
    return no("bad contact");
  }
  const details = obj.details === undefined ? "" : obj.details;
  if (typeof details !== "string" || details.length > MAX_DETAILS) return no("bad details");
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

/** Store a checked report once: {ok: true, id} (also when it was already stored), or {ok: false, why: "busy"}. */
function storeReport_(report) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const s = sheets_();
    if (findRow_(s.reports, report.id)) return { ok: true, id: report.id };
    const props = PropertiesService.getScriptProperties();
    const today = new Date().toISOString().slice(0, 10);
    const count = props.getProperty("DAY") === today ? Number(props.getProperty("DAY_COUNT") || 0) : 0;
    if (count >= DAY_CAP) return { ok: false, why: "busy" };
    let pictureId = "";
    if (report.picture) {
      const pictures = DriveApp.getFolderById(props.getProperty("PICTURES_ID"));
      pictureId = pictures.createFile(Utilities.newBlob(report.picture, "image/jpeg", report.id + ".jpg")).getId();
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
    s.reports.appendRow(row);
    props.setProperty("DAY", today);
    props.setProperty("DAY_COUNT", String(count + 1));
    return { ok: true, id: report.id };
  } finally {
    lock.releaseLock();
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
  if (!allowed_()) {
    return HtmlService.createHtmlOutput("<!DOCTYPE html><p style=\"font:15px sans-serif\">PostTerra feedback — " +
      "nothing here.</p>").setTitle("PostTerra feedback");
  }
  return HtmlService.createHtmlOutput(DASHBOARD_HTML).setTitle("PostTerra feedback")
    .addMetaTag("viewport", "width=device-width, initial-scale=1");
}

"use strict";
// The PostTerra feedback dashboard page. Its data comes from server.js through google.script.run (ptList,
// ptPicture, ptMark, ptNote, ptDelete). Every piece of report text goes on the page as text (textContent), never as
// page code. PT holds the pure helpers (tested under Node); boot() runs the page.

var PT = (function () {
  var MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  var EMAIL = /^[A-Za-z0-9._+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$/; // no %: %0A or %3F would reach the mail program

  function pad(n) {
    return (n < 10 ? "0" : "") + n;
  }

  function stars(n) {
    n = Math.max(0, Math.min(5, Math.round(Number(n) || 0)));
    return n ? "★".repeat(n) + "☆".repeat(5 - n) : "—";
  }

  function firstLine(text, n) {
    n = n || 80;
    var lines = String(text || "").split("\n");
    var line = "";
    for (var i = 0; i < lines.length && !line; i++) line = lines[i].trim();
    return line.length > n ? line.slice(0, n - 1) + "…" : line;
  }

  function parse(iso) {
    var d = new Date(iso);
    return isNaN(d.getTime()) ? null : d;
  }

  /** "9 Dec 14:02" in the viewer's time zone. */
  function when(iso) {
    var d = parse(iso);
    return d ? d.getDate() + " " + MONTHS[d.getMonth()] + " " + pad(d.getHours()) + ":" + pad(d.getMinutes())
      : String(iso || "");
  }

  /** "9 Dec 2026 14:02". */
  function whenLong(iso) {
    var d = parse(iso);
    return d ? d.getDate() + " " + MONTHS[d.getMonth()] + " " + d.getFullYear() + " " + pad(d.getHours()) + ":" +
      pad(d.getMinutes()) : String(iso || "");
  }

  /** The app version a report's details name ("" when it was not added). */
  function version(details) {
    var m = /^App version: *(.+)$/m.exec(String(details || ""));
    return m ? m[1].trim() : "";
  }

  /** Does report *r* pass the filters {kind, status, q}? *q* is looked for in the message, contact, details, note. */
  function matches(r, f) {
    if (f.kind && r.kind !== f.kind) return false;
    if (f.status && r.status !== f.status) return false;
    var q = String(f.q || "").trim().toLowerCase();
    if (!q) return true;
    return [r.message, r.contact, r.details, r.note].join("\n").toLowerCase().indexOf(q) >= 0;
  }

  /** A Write back link for a plain e-mail address, else "" (nothing else ever becomes a link). */
  function mailto(contact) {
    contact = String(contact || "");
    return EMAIL.test(contact) ? "mailto:" + contact + "?subject=Your%20SketchMapper%20feedback" : "";
  }

  /** What the page says about a video not (yet) here: "arriving 3 of 7" → "Video arriving (3 of 7 pieces)". */
  function videoText(state) {
    var m = /^arriving (\d+) of (\d+)$/.exec(String(state || ""));
    if (m) return "Video arriving (" + m[1] + " of " + m[2] + " pieces)";
    return state === "missing" ? "The video did not arrive" : "";
  }

  /** A Google Drive file's page address, else "" (nothing else ever becomes a link). */
  function driveLink(url) {
    url = String(url || "");
    return /^https:\/\/drive\.google\.com\/file\/d\/[A-Za-z0-9_-]+\/view$/.test(url) ? url : "";
  }

  return { stars: stars, firstLine: firstLine, when: when, whenLong: whenLong, version: version, matches: matches,
    mailto: mailto, videoText: videoText, driveLink: driveLink };
})();

function boot() {
  var PLURAL = { Problem: "Problems", Idea: "Ideas", Praise: "Praise", Criticism: "Criticism" };
  var state = { data: null, reports: [], filter: { kind: "", status: "", q: "" }, openId: "", loading: false };
  var pictures = {}; // "<report id>/<n>" -> that picture's data: address, fetched once
  var fetching = {}; // "<report id>/<n>" -> true while that picture is on the way
  var $ = function (id) {
    return document.getElementById(id);
  };

  /** A new element: props {text, class, on<event>, other attributes}; children are elements or plain text. */
  function el(tag, props, children) {
    var n = document.createElement(tag);
    Object.keys(props || {}).forEach(function (k) {
      var v = props[k];
      if (k === "text") n.textContent = v;
      else if (k === "class") n.className = v;
      else if (k.slice(0, 2) === "on") n.addEventListener(k.slice(2), v);
      else n.setAttribute(k, v);
    });
    (children || []).forEach(function (c) {
      if (c) n.appendChild(typeof c === "string" ? document.createTextNode(c) : c);
    });
    return n;
  }

  function call(name, args, ok, fail) {
    var r = google.script.run.withSuccessHandler(ok).withFailureHandler(fail || failed);
    r[name].apply(r, args);
  }

  function why(e) {
    return String((e && e.message) || e || "unknown trouble");
  }

  var toastTimer = 0;
  function toast(text) {
    var t = $("toast");
    t.textContent = text;
    t.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () {
      t.hidden = true;
    }, 4000);
  }

  function failed(e) {
    if (trouble(e)) return;
    toast("That did not work (" + why(e) + "). Try again.");
  }

  /** The address of the account that opened the page (the script's doGet puts it in), or "". */
  function openedAs() {
    var a = document.body.getAttribute("data-opened-as") || "";
    return /^[^@\s%]+@[^@\s]+$/.test(a) ? a : "";
  }

  /** The page in place of the reports: a heading and its lines (text, or ready elements). */
  function notice(title, lines) {
    ["moved", "stats", "filters", "layout"].forEach(function (id) {
      $(id).hidden = true;
    });
    $("summary").textContent = "";
    $("notice").replaceChildren.apply($("notice"), [el("h2", { text: title })].concat(lines.map(function (x) {
      return typeof x === "string" ? el("p", { text: x }) : x;
    })));
    $("notice").hidden = false;
  }

  /** Shows why the dashboard cannot work for this visitor and gives true, or false for passing trouble. The script
   * says which: NO_ACCESS <the account it ran as>, NEEDS_PERMISSION <address to approve again>, NOT_SET_UP. */
  function trouble(e) {
    var w = why(e), m, opened = openedAs();
    if ((m = /NO_ACCESS ?(\S*)/.exec(w))) {
      var ranAs = m[1];
      if (opened && ranAs && opened.toLowerCase() !== ranAs.toLowerCase()) {
        notice("Signed in to more than one Google account", [
          "This page opened as " + opened + ", but Google ran it as " + ranAs + ", which has no access.",
          "Open the link in a private (Incognito) window and sign in only with the account the PostTerra " +
            "feedback folder is shared with."]);
      } else {
        notice("No access", [
          ranAs ? "You're signed in as " + ranAs + ", and the PostTerra feedback folder is not shared with this " +
            "account." : "The PostTerra feedback folder is not shared with this account.",
          "Ask the owner to share the Drive folder named PostTerra feedback with " + (ranAs || "you") + ". Sharing " +
            "the script of the same name is not enough: it must be the folder.",
          "Or open this page signed in with the account they shared it with. Signed in to several Google " +
            "accounts? Use a private (Incognito) window."]);
      }
      return true;
    }
    if ((m = /NEEDS_PERMISSION ?(\S*)/.exec(w))) {
      var again = /^https:\/\/(accounts|script)\.google\.com\//.test(m[1]) ? m[1] : ""; // never any other link
      notice("Google needs your permission", [
        "When you approved this page, a box was left unticked, so it cannot read the reports.",
        again ? el("p", {}, [el("a", { href: again, target: "_blank", rel: "noopener", class: "btn primary",
          text: "Give permission" })]) : null,
        again ? "On Google's screen tick Select all and click Continue, then reload this page." : null,
        "Or go to myaccount.google.com/permissions, remove PostTerra feedback, then open this page again and, " +
          "on Google's permission screen, tick Select all."].filter(Boolean));
      return true;
    }
    if (/NOT_SET_UP/.test(w)) {
      notice("Not set up yet", ["The owner has not run setup in the script yet (docs/feedback-setup.md, step 2)."]);
      return true;
    }
    return false;
  }

  function current() {
    for (var i = 0; i < state.reports.length; i++) if (state.reports[i].id === state.openId) return state.reports[i];
    return null;
  }

  // ------------------------------------------------------------------------------------------ loading
  function load() {
    if (state.loading) return;
    state.loading = true;
    if (!state.data) $("summary").textContent = "Loading…";
    call("ptList", [0], function (d) {
      state.loading = false;
      state.data = d;
      state.reports = d.reports;
      if (!current()) closeReport();
      render();
    }, function (e) {
      state.loading = false;
      if (trouble(e)) return;
      $("summary").textContent = "Could not load the reports (" + why(e) + "). ↻ tries again.";
    });
  }

  function loadMore() {
    $("more").disabled = true;
    call("ptList", [state.reports.length], function (d) {
      var have = {};
      state.reports.forEach(function (r) {
        have[r.id] = true;
      });
      state.reports = state.reports.concat(d.reports.filter(function (r) {
        return !have[r.id];
      }));
      state.data.more = d.more;
      $("more").disabled = false;
      render();
    }, function (e) {
      $("more").disabled = false;
      failed(e);
    });
  }

  // ------------------------------------------------------------------------------------------ drawing
  function render() {
    renderSummary();
    renderList();
    renderDetail();
  }

  function renderSummary() {
    var d = state.data;
    $("summary").textContent = d.newCount + " new · " + d.total + " in all";
    var stats = Object.keys(PLURAL).map(function (k) {
      return el("span", { class: "stat" }, [el("b", { class: "k-" + k, text: String(d.counts[k] || 0) }),
        PLURAL[k]]);
    });
    stats.push(el("span", { class: "stat" }, d.average === null ? ["No ratings yet"]
      : [el("span", { class: "stars", text: "★" }), " ", el("b", { text: d.average.toFixed(1) }), "average"]));
    $("stats").replaceChildren.apply($("stats"), stats);
    var moved = $("moved");
    if (/^https:\/\//.test(d.moved || "")) {
      moved.replaceChildren("This dashboard has moved. ", el("a", { href: d.moved, target: "_top",
        text: "Open the new dashboard" }));
      moved.hidden = false;
    } else {
      moved.hidden = true;
    }
  }

  function row(r) {
    var ver = PT.version(r.details);
    return el("button", { type: "button", class: "row" + (r.id === state.openId ? " open" : ""),
      "data-id": r.id, onclick: function () {
        openReport(r.id);
      } }, [
      r.status === "New" ? el("span", { class: "dot", title: "New" }) : el("span"),
      el("span", { class: "kind k-" + r.kind, text: r.kind }),
      el("span", { class: "stars c-stars", text: PT.stars(r.rating),
        "aria-label": r.rating ? r.rating + " of 5" : "no rating" }),
      el("span", { class: "muted", text: PT.when(r.received) }),
      el("span", { class: "muted c-ver", text: ver ? "v" + ver : "—" }),
      el("span", { class: "text", text: PT.firstLine(r.message) }),
      el("span", { class: "media" }, [
        r.picture ? el("span", { title: (r.pictures || 1) > 1 ? r.pictures + " pictures" : "Has a picture",
          text: "📷" + ((r.pictures || 1) > 1 ? r.pictures : "") }) : null,
        r.video ? el("span", { title: "Has a video", text: "🎬" }) : null]),
    ]);
  }

  function renderList() {
    var shown = state.reports.filter(function (r) {
      return PT.matches(r, state.filter);
    });
    var list = $("list");
    if (!shown.length) {
      list.replaceChildren(el("div", { class: "empty", text: state.reports.length ? "No reports match."
        : "No reports yet. They appear here as soon as someone presses Send." }));
    } else {
      list.replaceChildren.apply(list, shown.map(row));
    }
    $("more").hidden = !state.data.more;
  }

  function renderDetail() {
    var box = $("detail");
    var r = current();
    if (!r) {
      box.replaceChildren(el("p", { class: "muted", text: "Pick a report to read it." }));
      return;
    }
    var canEdit = state.data.canEdit;
    var parts = [
      el("button", { type: "button", class: "btn back", text: "← All reports", onclick: closeReport }),
      el("h2", {}, [el("span", { class: "k-" + r.kind, text: r.kind }), " · ",
        el("span", { class: "stars", text: PT.stars(r.rating) }), " · " + PT.whenLong(r.received)]),
      el("p", { class: "message", text: r.message }),
    ];
    var count = r.picture ? Math.max(1, Number(r.pictures) || 1) : 0;
    var shot = function (src, n) {
      return el("button", { type: "button", class: "shot", title: "Click for full size", onclick: function () {
        showPicture(src);
      } }, [el("img", { src: src, alt: "Picture " + (n + 1) + " sent with the report" })]);
    };
    var shots = el("div", { class: count > 1 ? "shots" : "" }); // several: a row of thumbnails
    if (count) parts.push(shots);
    for (var n = 0; n < count; n++) {
      (function (key, n) {
        if (pictures[key]) {
          shots.appendChild(shot(pictures[key], n));
          return;
        }
        shots.appendChild(el("div", { class: "muted small", "data-picture": key, text: "Loading the picture…" }));
        if (fetching[key]) return;
        fetching[key] = true;
        var arrived = function (src) {
          fetching[key] = false;
          // the detail may have been drawn again since: find this picture's holder now
          var holder = $("detail").querySelector('[data-picture="' + key + '"]');
          if (!/^data:image\/jpeg;base64,/.test(src || "")) {
            if (holder) holder.textContent = "The picture could not be loaded.";
            return;
          }
          pictures[key] = src;
          if (holder) holder.replaceWith(shot(src, n));
        };
        call("ptPicture", [r.id, n], arrived, function () {
          arrived("");
        });
      })(r.id + "/" + n, n);
    }
    var videoLink = PT.driveLink(r.videoUrl);
    if (r.video === "ready" && videoLink) {
      parts.push(el("p", { class: "video" }, [el("a", { class: "btn", href: videoLink, target: "_blank",
        rel: "noopener", text: "Open the video in Google Drive" })]));
    } else if (PT.videoText(r.video)) {
      parts.push(el("p", { class: "muted small", text: PT.videoText(r.video) }));
    }
    parts.push(r.details ? el("pre", { class: "facts", text: r.details })
      : el("p", { class: "muted small", text: "No details added." }));
    if (r.contact) {
      var link = PT.mailto(r.contact);
      parts.push(el("div", { class: "line" }, [el("span", { class: "label", text: "Contact" }),
        el("span", { text: r.contact }),
        link ? el("a", { class: "btn primary", href: link, target: "_top", text: "Write back" }) : null]));
    }
    if (canEdit) {
      parts.push(el("div", { class: "line" }, [el("span", { class: "label", text: "Mark" }),
        el("div", { class: "seg", role: "group", "aria-label": "Mark" }, ["New", "Seen", "Done"].map(function (s) {
          return el("button", { type: "button", "aria-pressed": String(r.status === s), text: s,
            onclick: function () {
              mark(r, s);
            } });
        }))]));
      // drawn again while someone types (a mark coming back, a refresh): their text and place stay
      var old = box.querySelector("textarea");
      if (old) old.setAttribute("data-gone", "1"); // leaving the page, the old box saves nothing
      var typing = old && old.getAttribute("data-id") === r.id &&
        (document.activeElement === old || old.value !== old.getAttribute("data-from"));
      var note = el("textarea", { "aria-label": "Note for the team", placeholder: "A note for the team (only the " +
        "team sees it)", maxlength: "1000", "data-id": r.id, "data-from": r.note });
      note.value = typing ? old.value : r.note;
      note.addEventListener("blur", function () {
        if (!note.getAttribute("data-gone") && note.value.trim() !== r.note) saveNote(r, note.value);
      });
      if (typing && document.activeElement === old) {
        var at = [old.selectionStart, old.selectionEnd];
        setTimeout(function () {
          note.focus();
          note.setSelectionRange(at[0], at[1]);
        }, 0);
      }
      parts.push(el("div", { class: "line" }, [el("span", { class: "label", text: "Note" }), note]));
    } else {
      parts.push(el("div", { class: "line" }, [el("span", { class: "label", text: "Status" }),
        el("span", { text: r.status })]));
      if (r.note) parts.push(el("div", { class: "line" }, [el("span", { class: "label", text: "Note" }),
        el("span", { class: "message", text: r.note })]));
    }
    if (r.changedBy) {
      parts.push(el("p", { class: "muted small", text: "Changed by " + r.changedBy + " on " +
        PT.whenLong(r.changedAt) }));
    }
    var foot = el("div", { class: "line" }, [el("span", { class: "muted small", text: "Report " + r.id +
      " · written " + PT.whenLong(r.created) + " on their PC" })]);
    if (canEdit) foot.appendChild(deleteButton(r));
    parts.push(foot);
    box.replaceChildren.apply(box, parts);
  }

  function deleteButton(r) {
    var holder = el("span", { style: "margin-left:auto" });
    var ask = el("button", { type: "button", class: "btn danger", text: "Delete", onclick: function () {
      holder.replaceChildren("Delete this report? ",
        el("button", { type: "button", class: "btn danger", text: "Yes, delete", onclick: function () {
          remove(r);
        } }), " ",
        el("button", { type: "button", class: "btn", text: "Keep", onclick: function () {
          holder.replaceChildren(ask);
        } }));
    } });
    holder.appendChild(ask);
    return holder;
  }

  function showPicture(src) {
    var o = $("overlay");
    o.replaceChildren(el("img", { src: src, alt: "Picture of the user's SketchMapper window, full size" }));
    o.hidden = false;
  }

  // ------------------------------------------------------------------------------------------ actions
  function openReport(id) {
    state.openId = id;
    document.body.classList.add("reading");
    renderList();
    renderDetail();
    var r = current();
    if (r && r.status === "New" && state.data.canEdit) mark(r, "Seen", "New"); // never undoes a teammate's mark
    if (window.innerWidth <= 760) window.scrollTo(0, 0);
  }

  function closeReport() {
    state.openId = "";
    document.body.classList.remove("reading");
    if (state.data) {
      renderList();
      renderDetail();
    }
  }

  function changed(after) {
    for (var i = 0; i < state.reports.length; i++) {
      var before = state.reports[i];
      if (before.id !== after.id) continue;
      if (before.status === "New" && after.status !== "New") state.data.newCount--;
      if (before.status !== "New" && after.status === "New") state.data.newCount++;
      state.reports[i] = after;
    }
    render();
  }

  function mark(r, status, onlyIf) {
    if (r.status === status) return;
    call("ptMark", onlyIf ? [r.id, status, onlyIf] : [r.id, status], changed);
  }

  function saveNote(r, text) {
    call("ptNote", [r.id, text], function (after) {
      changed(after);
      toast("Note saved");
    });
  }

  function remove(r) {
    call("ptDelete", [r.id], function () {
      state.reports = state.reports.filter(function (x) {
        return x.id !== r.id;
      });
      state.data.total--;
      if (state.data.counts[r.kind]) state.data.counts[r.kind]--;
      if (r.status === "New") state.data.newCount--;
      closeReport();
      render();
      toast("Deleted. It is kept on the Deleted tab of the Sheet if you need it back.");
    });
  }

  // ------------------------------------------------------------------------------------------ wiring
  $("refresh").addEventListener("click", load);
  $("more").addEventListener("click", loadMore);
  $("kind").addEventListener("change", function () {
    state.filter.kind = $("kind").value;
    renderList();
  });
  $("search").addEventListener("input", function () {
    state.filter.q = $("search").value;
    renderList();
  });
  Array.prototype.forEach.call($("status").querySelectorAll("button"), function (b) {
    b.addEventListener("click", function () {
      state.filter.status = b.getAttribute("data-status");
      Array.prototype.forEach.call($("status").querySelectorAll("button"), function (x) {
        x.setAttribute("aria-pressed", String(x === b));
      });
      renderList();
    });
  });
  $("overlay").addEventListener("click", function () {
    $("overlay").hidden = true;
  });
  document.addEventListener("keydown", function (e) {
    if (e.key === "Escape") $("overlay").hidden = true;
  });
  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "visible" && state.data) load();
  });
  load();
}

if (typeof module !== "undefined") module.exports = PT;
else boot();

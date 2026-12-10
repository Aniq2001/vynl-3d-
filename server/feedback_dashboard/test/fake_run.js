// A stand-in for google.script.run over window.FAKE_DATA ({reports, canEdit, noAccess, moved, pictures}), so the
// dashboard page can be shown and checked without Google (tests/test_feedback_dashboard.py, pictures).
(function () {
  "use strict";
  const data = window.FAKE_DATA || {};
  const reports = (data.reports || []).map((r) => Object.assign({}, r));
  const find = (id) => {
    const r = reports.find((x) => x.id === id);
    if (!r) throw new Error("NOT_FOUND");
    return r;
  };
  const touch = (r) => {
    r.changedBy = "owner@example.com";
    r.changedAt = new Date().toISOString();
    return Object.assign({}, r);
  };
  const API = {
    ptList(offset) {
      if (data.noAccess) throw new Error("NO_ACCESS " + (data.me || ""));
      if (data.needsPermission !== undefined) throw new Error("NEEDS_PERMISSION " + data.needsPermission);
      if (data.notSetUp) throw new Error("NOT_SET_UP");
      const all = reports.slice().sort((a, b) => (a.received < b.received ? 1 : -1));
      const counts = { Problem: 0, Idea: 0, Praise: 0, Criticism: 0 };
      let newCount = 0, sum = 0, rated = 0;
      all.forEach((r) => {
        counts[r.kind]++;
        if (r.status === "New") newCount++;
        if (r.rating > 0) (sum += r.rating), rated++;
      });
      const start = offset || 0, size = data.pageSize || 2000;
      return { me: "owner@example.com", canEdit: data.canEdit !== false, total: all.length, newCount, counts,
        average: rated ? Math.round((sum / rated) * 10) / 10 : null,
        reports: all.slice(start, start + size).map((r) => Object.assign({}, r)),
        more: start + size < all.length, moved: data.moved || "" };
    },
    ptPicture: (id, index) => { // pictures: {id: data address} or {id: [data addresses]}
      const p = (data.pictures || {})[id];
      return (Array.isArray(p) ? p[index || 0] : index ? "" : p) || "";
    },
    ptMark(id, status, onlyIf) {
      const r = find(id);
      if (onlyIf && r.status !== onlyIf) return Object.assign({}, r);
      r.status = status;
      return touch(r);
    },
    ptNote(id, text) {
      const r = find(id);
      r.note = String(text).trim().slice(0, 1000);
      return touch(r);
    },
    ptDelete(id) {
      reports.splice(reports.indexOf(find(id)), 1);
      return { ok: true };
    },
  };
  function runner(ok, fail) {
    const r = {
      withSuccessHandler: (f) => runner(f, fail),
      withFailureHandler: (f) => runner(ok, f),
    };
    Object.keys(API).forEach((name) => {
      r[name] = function () {
        const args = arguments;
        const root = document.documentElement; // every call, for the checks: name[args] | name[args] ...
        const seen = root.getAttribute("data-calls");
        root.setAttribute("data-calls", (seen ? seen + " | " : "") + name + JSON.stringify(Array.from(args)));
        setTimeout(() => {
          let out;
          try {
            out = API[name].apply(null, args);
          } catch (e) {
            if (fail) fail(e);
            return;
          }
          if (ok) ok(out);
        }, data.delay || 0);
      };
    });
    return r;
  }
  window.google = { script: { run: runner(null, null) } };
})();

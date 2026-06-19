// HalluDetect — VS Code extension
//
// Sends the active Python document to the HalluDetect backend and renders the
// findings as inline diagnostics (squigglies). It never executes the file; the
// backend performs execution-free static checking against PyPI + live library
// introspection.
//
// Note: this talks to the same /analyze endpoint the dashboard uses, so the
// backend (uvicorn backend.app:app) must be running.

const vscode = require("vscode");
const http = require("http");
const https = require("https");
const { URL } = require("url");

let diagnostics;
let debounceTimer = null;

const SEVERITY_MAP = {
  high: vscode.DiagnosticSeverity.Error,
  medium: vscode.DiagnosticSeverity.Warning,
  low: vscode.DiagnosticSeverity.Information,
  info: vscode.DiagnosticSeverity.Hint,
};

function cfg() {
  const c = vscode.workspace.getConfiguration("halludetect");
  return {
    backendUrl: c.get("backendUrl", "http://localhost:8000").replace(/\/+$/, ""),
    queryPyPI: c.get("queryPyPI", true),
    runOn: c.get("runOn", "save"),
    debounceMs: c.get("debounceMs", 700),
  };
}

// minimal POST helper (no external deps)
function postJSON(endpoint, payload) {
  return new Promise((resolve, reject) => {
    let u;
    try { u = new URL(endpoint); } catch (e) { return reject(e); }
    const body = JSON.stringify(payload);
    const lib = u.protocol === "https:" ? https : http;
    const req = lib.request(
      {
        hostname: u.hostname,
        port: u.port || (u.protocol === "https:" ? 443 : 80),
        path: u.pathname,
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": Buffer.byteLength(body),
        },
        timeout: 8000,
      },
      (res) => {
        let data = "";
        res.on("data", (d) => (data += d));
        res.on("end", () => {
          if (res.statusCode && res.statusCode >= 200 && res.statusCode < 300) {
            try { resolve(JSON.parse(data)); } catch (e) { reject(e); }
          } else {
            reject(new Error("backend returned " + res.statusCode));
          }
        });
      }
    );
    req.on("timeout", () => req.destroy(new Error("timeout")));
    req.on("error", reject);
    req.write(body);
    req.end();
  });
}

function toRange(doc, f) {
  // engine lines/cols are 1-based for line, 0-based for col; VS Code is 0-based.
  const line = Math.max(0, (f.line || 1) - 1);
  let startCol = f.col || 0;
  let endLine = Math.max(0, (f.end_line || f.line || 1) - 1);
  let endCol = f.end_col && f.end_col > startCol ? f.end_col : startCol + 1;
  // clamp to the actual line length so the squiggly always lands somewhere
  try {
    const textLine = doc.lineAt(line);
    if (startCol >= textLine.text.length) {
      startCol = textLine.firstNonWhitespaceCharacterIndex;
      endCol = textLine.text.length || startCol + 1;
      endLine = line;
    }
  } catch (_) {}
  return new vscode.Range(line, startCol, endLine, endCol);
}

function render(doc, result) {
  const items = [];
  for (const f of result.findings || []) {
    if (f.category === "unverified") continue; // never alarm on unverified
    const range = toRange(doc, f);
    let msg = f.message;
    if (f.suggestions && f.suggestions.length) {
      msg += "  (did you mean: " + f.suggestions.join(", ") + "?)";
    }
    if (f.evidence) msg += "\n" + f.evidence;
    const diag = new vscode.Diagnostic(
      range,
      msg,
      SEVERITY_MAP[f.severity] || vscode.DiagnosticSeverity.Warning
    );
    diag.source = "HalluDetect";
    diag.code = f.category;
    items.push(diag);
  }
  diagnostics.set(doc.uri, items);
  return items.length;
}

async function analyze(doc, opts) {
  opts = opts || {};
  if (!doc || doc.languageId !== "python") return;
  const c = cfg();
  try {
    const result = await postJSON(c.backendUrl + "/analyze", {
      code: doc.getText(),
      language: "python",
      allow_network: c.queryPyPI,
    });
    const n = render(doc, result);
    if (opts.notify) {
      vscode.window.setStatusBarMessage(
        n ? `HalluDetect: ${n} issue(s)` : "HalluDetect: clean",
        4000
      );
    }
  } catch (err) {
    if (opts.notify) {
      vscode.window.showWarningMessage(
        "HalluDetect can't reach the analyzer at " +
          c.backendUrl +
          ". Start it with: uvicorn backend.app:app --port 8000"
      );
    }
  }
}

function scheduleAnalyze(doc) {
  const c = cfg();
  if (c.runOn !== "type") return;
  if (debounceTimer) clearTimeout(debounceTimer);
  debounceTimer = setTimeout(() => analyze(doc), c.debounceMs);
}

function activate(context) {
  diagnostics = vscode.languages.createDiagnosticCollection("halludetect");
  context.subscriptions.push(diagnostics);

  context.subscriptions.push(
    vscode.commands.registerCommand("halludetect.analyzeNow", () => {
      const ed = vscode.window.activeTextEditor;
      if (ed) analyze(ed.document, { notify: true });
    })
  );

  context.subscriptions.push(
    vscode.workspace.onDidSaveTextDocument((doc) => {
      if (cfg().runOn === "save") analyze(doc);
    })
  );

  context.subscriptions.push(
    vscode.workspace.onDidChangeTextDocument((e) => scheduleAnalyze(e.document))
  );

  context.subscriptions.push(
    vscode.workspace.onDidCloseTextDocument((doc) => diagnostics.delete(doc.uri))
  );

  // check whatever is already open
  if (vscode.window.activeTextEditor) {
    analyze(vscode.window.activeTextEditor.document);
  }
}

function deactivate() {
  if (diagnostics) diagnostics.dispose();
}

module.exports = { activate, deactivate };

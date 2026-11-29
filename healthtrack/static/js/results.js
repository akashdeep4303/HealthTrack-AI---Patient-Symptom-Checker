(function () {
  const root = document.querySelector("#results-root");
  const savedList = document.querySelector("#saved-list");
  const savedCount = document.querySelector("#saved-count");

  init();

  async function init() {
    const params = new URLSearchParams(window.location.search);
    const id = params.get("id");
    try {
      if (id) {
        const response = await fetch("/api/results/" + encodeURIComponent(id));
        const body = await response.json().catch(function () { return {}; });
        if (!response.ok) {
          renderMessage(body.detail || "That saved result could not be opened.");
        } else {
          renderOutcome(body.result, { savedAt: body.saved_at });
        }
      } else {
        const stored = readSession();
        if (stored) renderOutcome(stored, { canSave: true });
        else renderMessage("Check symptoms first, or open a saved result below.");
      }
    } catch (error) {
      renderMessage("Results could not be loaded. Is the server still running?");
    }
    await renderSavedList();
  }

  function readSession() {
    try {
      return JSON.parse(sessionStorage.getItem("healthtrack.lastResult") || "null");
    } catch (error) {
      return null;
    }
  }

  function renderMessage(message) {
    root.replaceChildren(
      h("h1", { text: "Results" }),
      h("p", { className: "lede", text: message }),
      h("a", { className: "button button-secondary", href: "/" }, "Check symptoms")
    );
  }

  function renderOutcome(result, options) {
    options = options || {};
    const heading = result.status === "ok" ? "Possible conditions" : "No prediction";
    root.classList.toggle("is-match", result.status === "ok");
    root.classList.toggle("is-refusal", result.status !== "ok");
    const blocks = [
      h("h1", { text: heading }),
      h("p", { className: "lede", text: result.message || "" }),
      h("p", { className: "symptom-line", text: "You entered: " + (result.submitted_symptoms || []).join(", ") }),
    ];

    if ((result.recognized_symptoms || []).length) {
      blocks.push(h("p", {
        className: "symptom-line",
        text: "Matched to the demo vocabulary: " + result.recognized_symptoms.join(", "),
      }));
    }
    const unused = result.unrecognized_symptoms || [];
    if (unused.length) {
      const unusedText = unused.length === 1
        ? unused[0] + " is not in the demo vocabulary, so the model ignored it."
        : unused.join(", ") + " are not in the demo vocabulary, so the model ignored them.";
      blocks.push(h("div", { className: "callout callout-warn" },
        h("strong", { text: "Some symptoms were not used" }),
        h("p", { text: unusedText })
      ));
    }
    (result.safety_notes || []).forEach(function (note) {
      blocks.push(h("div", { className: "callout callout-alert" }, h("p", { text: note })));
    });
    (result.predictions || []).forEach(function (item) {
      const percent = Math.round(Number(item.confidence) * 1000) / 10;
      const fill = h("span", { className: "meter-fill" });
      fill.style.width = Math.max(0, Math.min(100, percent)) + "%";
      blocks.push(h("article", { className: "score-card" },
        h("div", { className: "score-row" },
          h("h2", { text: item.condition }),
          h("span", { className: "confidence", text: percent.toFixed(1) + "%" })
        ),
        h("div", { className: "meter", role: "img", "aria-label": percent.toFixed(1) + " percent" }, fill),
        h("p", { className: "note", text: item.note || "" })
      ));
    });

    if (options.savedAt) {
      blocks.push(h("p", { className: "hint", text: "Saved " + formatWhen(options.savedAt) }));
    }
    if (options.canSave) {
      const saveButton = h("button", { type: "button", className: "button button-primary", text: "Save results" });
      const saveNote = h("p", { className: "hint", hidden: true });
      saveButton.addEventListener("click", function () {
        saveButton.disabled = true;
        fetch("/api/results", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(result),
        })
          .then(function (response) {
            return response.json().then(function (body) {
              return { ok: response.ok, body: body };
            });
          })
          .then(function (saved) {
            if (!saved.ok) {
              saveButton.disabled = false;
              saveNote.hidden = false;
              saveNote.textContent = saved.body.detail || "The result could not be saved.";
              return;
            }
            saveButton.textContent = "Saved";
            saveNote.hidden = false;
            saveNote.textContent = "Stored on this computer as " + saved.body.id;
            return renderSavedList();
          })
          .catch(function () {
            saveButton.disabled = false;
            saveNote.hidden = false;
            saveNote.textContent = "The result could not be saved.";
          });
      });
      blocks.push(h("div", { className: "actions" }, saveButton,
        h("a", { className: "button button-ghost", href: "/" }, "Check different symptoms")
      ));
      blocks.push(saveNote);
    } else {
      blocks.push(h("p", {}, h("a", { href: "/" }, "Check different symptoms")));
    }

    if (result.disclaimer) {
      blocks.push(h("aside", { className: "disclaimer", role: "note" },
        h("strong", { text: "Not a diagnosis." }),
        h("p", { text: result.disclaimer })
      ));
    }
    root.replaceChildren.apply(root, blocks);
  }

  async function renderSavedList() {
    try {
      const response = await fetch("/api/results");
      const body = await response.json();
      const items = body.results || [];
      if (savedCount) savedCount.textContent = String(items.length);
      if (!items.length) {
        savedList.replaceChildren(h("p", { className: "hint", text: "No results saved yet." }));
        return;
      }
      savedList.replaceChildren.apply(savedList, items.map(function (item) {
        return h("a", { className: "saved-item", href: "/results?id=" + encodeURIComponent(item.id) },
          h("strong", { text: item.summary || "Saved result" }),
          h("span", { className: "hint", text: formatWhen(item.saved_at) })
        );
      }));
    } catch (error) {
      savedList.replaceChildren(h("p", { className: "form-error", text: "Saved results could not be loaded." }));
    }
  }

  function formatWhen(iso) {
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return iso || "";
    return date.toLocaleString();
  }
})();

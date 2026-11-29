(function () {
  const form = document.querySelector("#symptom-form");
  const input = document.querySelector("#symptom-input");
  const chips = document.querySelector("#chips");
  const error = document.querySelector("#form-error");
  const submit = document.querySelector("#submit-check");
  const datalist = document.querySelector("#symptom-list");
  const summary = document.querySelector("#model-summary");
  const selected = [];

  const examples = {
    "example-clear": ["itchy eyes", "sneezing", "runny nose", "watery eyes"],
    "example-vague": ["headache"],
    "example-weak": ["cough", "fatigue"],
  };

  fetch("/api/symptoms")
    .then(function (response) { return response.json(); })
    .then(function (body) {
      (body.symptoms || []).forEach(function (symptom) {
        datalist.appendChild(h("option", { value: symptom }));
      });
    })
    .catch(function () {
      summary.textContent = "Symptom suggestions could not be loaded. You can still type symptoms.";
    });

  fetch("/api/model")
    .then(function (response) { return response.json(); })
    .then(function (model) {
      const accuracy = Math.round(Number(model.test_accuracy) * 1000) / 10;
      summary.textContent =
        model.samples + " cases · " + accuracy + "% accuracy";
    })
    .catch(function () {
      summary.textContent = "Model details are unavailable.";
    });

  document.querySelector("#add-symptom").addEventListener("click", function () {
    addFromInput();
  });

  input.addEventListener("keydown", function (event) {
    if (event.key === "Enter" || event.key === ",") {
      event.preventDefault();
      addFromInput();
    }
  });

  Object.keys(examples).forEach(function (id) {
    document.querySelector("#" + id).addEventListener("click", function () {
      selected.splice(0, selected.length);
      examples[id].forEach(addSymptom);
      hideError();
      input.focus();
    });
  });

  form.addEventListener("submit", function (event) {
    event.preventDefault();
    if (!selected.length) {
      showError("Add at least one symptom.");
      input.focus();
      return;
    }
    hideError();
    submit.disabled = true;
    const label = submit.querySelector("span");
    if (label) label.textContent = "Checking…";
    else submit.textContent = "Checking…";
    fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ symptoms: selected.slice() }),
    })
      .then(function (response) {
        return response.json().then(function (body) {
          return { ok: response.ok, body: body };
        });
      })
      .then(function (result) {
        if (!result.ok) {
          showError(result.body.detail || "The symptom check could not be completed.");
          return;
        }
        sessionStorage.setItem("healthtrack.lastResult", JSON.stringify(result.body));
        window.location.assign("/results");
      })
      .catch(function () {
        showError("The symptom check could not be completed. Is the server still running?");
      })
      .finally(function () {
        submit.disabled = false;
        const label = submit.querySelector("span");
        if (label) label.textContent = "Check symptoms";
        else submit.textContent = "Check symptoms";
      });
  });

  function addFromInput() {
    input.value.split(",").forEach(function (part) {
      addSymptom(part);
    });
    input.value = "";
    hideError();
  }

  function addSymptom(value) {
    const label = value.trim();
    if (!label) return;
    if (label.length > 80) {
      showError("Each symptom must be 80 characters or fewer.");
      return;
    }
    const key = label.toLowerCase();
    if (selected.some(function (item) { return item.toLowerCase() === key; })) return;
    if (selected.length >= 20) {
      showError("Enter at most 20 symptoms.");
      return;
    }
    selected.push(label);
    renderChips();
  }

  function renderChips() {
    chips.replaceChildren();
    if (!selected.length) {
      chips.appendChild(h("p", { className: "chips-empty", id: "chips-empty", text: "No symptoms added yet." }));
      return;
    }
    selected.forEach(function (label, index) {
      chips.appendChild(h("span", { className: "chip" },
        h("span", { text: label }),
        h("button", {
          type: "button",
          text: "×",
          "aria-label": "Remove " + label,
          onClick: function () {
            selected.splice(index, 1);
            renderChips();
          },
        })
      ));
    });
  }

  function showError(message) {
    error.hidden = false;
    error.textContent = message;
  }

  function hideError() {
    error.hidden = true;
    error.textContent = "";
  }
})();

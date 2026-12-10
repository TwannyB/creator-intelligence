// Studio forms: optional confirmation (paid call) and a busy state that blocks double submits.
(function () {
  document.querySelectorAll("form[data-busy-form]").forEach(function (form) {
    form.addEventListener("submit", function (e) {
      if (form.dataset.confirm && !window.confirm(form.dataset.confirm)) {
        e.preventDefault();
        return;
      }
      if (form.dataset.submitted) {          // second click while the first request is running
        e.preventDefault();
        return;
      }
      form.dataset.submitted = "1";
      var btn = form.querySelector("button[type=submit]");
      if (btn) {
        btn.disabled = true;
        if (btn.dataset.busyText) btn.textContent = btn.dataset.busyText;
      }
    });
  });
  // "Model details & limitations ↓" link on the score card: open the collapsed section it points to.
  document.querySelectorAll("a[href='#model-details']").forEach(function (a) {
    a.addEventListener("click", function () {
      var d = document.getElementById("model-details");
      if (d) d.open = true;
    });
  });
})();

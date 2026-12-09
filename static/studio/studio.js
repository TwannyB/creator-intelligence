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
})();

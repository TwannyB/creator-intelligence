// Reveal the case's real outcome only on an explicit click (the outcome is not in the page HTML).
(function () {
  var btn = document.getElementById("reveal-btn");
  var box = document.getElementById("reveal-result");
  if (!btn || !box) return;
  btn.addEventListener("click", function () {
    btn.disabled = true;
    btn.textContent = "Revealing…";
    fetch(btn.dataset.endpoint, { method: "POST", headers: { "Accept": "application/json" } })
      .then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
      .then(function (o) {
        var orders = o.orders === 1 ? "1 order" : o.orders + " orders";
        box.className = "reveal-result " + (o.made_sale ? "outcome-sold" : "outcome-nosale");
        box.innerHTML = "";
        var head = document.createElement("div");
        head.className = "reveal-headline";
        head.textContent = o.made_sale ? "This video sold" : "This video made no sale";
        var sub = document.createElement("div");
        sub.className = "reveal-sub";
        sub.textContent = orders + " (actual result, after posting)";
        box.appendChild(head);
        box.appendChild(sub);
        box.hidden = false;
        btn.hidden = true;
        var kind = document.getElementById("reveal-kind");
        if (kind) { kind.textContent = "Revealed"; kind.className = "kind kind-revealed"; }
        document.getElementById("reveal-note").textContent =
          "Compare with the ranking above: it is a weak signal, so misses are expected.";
      })
      .catch(function () {
        btn.disabled = false;
        btn.textContent = "Reveal what actually happened";
      });
  });
})();

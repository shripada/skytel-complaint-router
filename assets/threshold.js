// Shared confidence-threshold slider: drag it to see what a person would have to check, and which mistakes get through.
//   <div class="threshold"><script type="application/json">{"start": 60, "right": {"98": 104, "99": 162}, "wrong": {"99": 2}}</script></div>
// "right" and "wrong" count the correct and incorrect answers at each confidence, in whole % (rounded down).
// Put a table of a few settings near it, so the page still works on paper.
(function () {
  function countBelow(counts, threshold) {
    return Object.entries(counts).reduce((sum, [confidence, count]) => sum + (Number(confidence) < threshold ? count : 0), 0);
  }

  function build(container) {
    const { start, right, wrong } = JSON.parse(container.querySelector('script[type="application/json"]').textContent);
    const allWrong = countBelow(wrong, 101);
    const total = countBelow(right, 101) + allWrong;

    const label = document.createElement("label");
    const title = document.createElement("span");
    const slider = document.createElement("input");
    Object.assign(slider, { type: "range", min: 40, max: 99, step: 1, value: start });
    label.append(title, slider);

    const results = document.createElement("div");
    results.className = "threshold-results";
    results.setAttribute("aria-live", "polite");
    const [checkedValue, caughtValue, missedValue] = ["checked by a person", "mistakes caught", "mistakes sent on"].map((name) => {
      const tile = document.createElement("div");
      const value = document.createElement("strong");
      tile.append(value, name);
      results.appendChild(tile);
      return value;
    });
    container.append(label, results);

    function update() {
      const threshold = Number(slider.value);
      const caught = countBelow(wrong, threshold);
      title.textContent = `Ask a person to check anything below ${threshold}%`;
      checkedValue.textContent = `${caught + countBelow(right, threshold)} of ${total}`;
      caughtValue.textContent = `${caught} of ${allWrong}`;
      missedValue.textContent = `${allWrong - caught} of ${allWrong}`;
    }
    slider.addEventListener("input", update);
    update();
  }
  document.querySelectorAll(".threshold").forEach(build);
})();

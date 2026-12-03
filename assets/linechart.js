// Shared line chart with a legend, a crosshair tooltip and keyboard support (left/right arrows).
//   <figure class="linechart"><script type="application/json">
//     {"title": "...", "x": ["1", "2"], "xLabel": "Pass", "yMax": 2, "yTicks": [0, 1, 2], "decimals": 3,
//      "series": [{"name": "...", "color": "#8a3b12", "values": [1.1, 0.2]}]}
//   </script></figure>
// Put a table of the same numbers near the chart, so nothing depends on hovering.
(function () {
  const NS = "http://www.w3.org/2000/svg";
  function el(parent, tag, attributes, text) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (text !== undefined) node.textContent = text;
    parent.appendChild(node);
    return node;
  }
  function html(parent, tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    if (text !== undefined) node.textContent = text;
    parent.appendChild(node);
    return node;
  }

  function build(figure) {
    const spec = JSON.parse(figure.querySelector('script[type="application/json"]').textContent);
    const width = 640, height = 280, left = 44, right = 20, top = 14, bottom = 44;
    const xAt = (i) => left + 20 + (i * (width - left - right - 40)) / (spec.x.length - 1);
    const yAt = (value) => height - bottom - (value / spec.yMax) * (height - top - bottom);

    html(figure, "figcaption", "chart-title", spec.title);
    const legend = html(figure, "div", "chart-legend");
    spec.series.forEach((series) => {
      const item = html(legend, "span", "chart-key");
      html(item, "i", "").style.background = series.color;
      item.append(series.name);
    });

    const plot = html(figure, "div", "chart-plot");
    const svg = el(plot, "svg", { viewBox: `0 0 ${width} ${height}`, tabindex: 0, role: "img", "aria-label": spec.title });
    spec.yTicks.forEach((tick) => {
      el(svg, "line", { x1: left, x2: width - right, y1: yAt(tick), y2: yAt(tick), class: "grid" });
      el(svg, "text", { x: left - 8, y: yAt(tick) + 4, "text-anchor": "end" }, tick);
    });
    spec.x.forEach((label, i) => el(svg, "text", { x: xAt(i), y: height - bottom + 18, "text-anchor": "middle" }, label));
    el(svg, "text", { x: (left + width - right) / 2, y: height - 6, "text-anchor": "middle" }, spec.xLabel);
    const crosshair = el(svg, "line", { y1: top, y2: height - bottom, class: "crosshair", visibility: "hidden" });
    spec.series.forEach((series) => {
      const points = series.values.map((value, i) => `${xAt(i)},${yAt(value)}`).join(" ");
      el(svg, "polyline", { points, fill: "none", stroke: series.color, "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" });
      series.values.forEach((value, i) =>
        el(svg, "circle", { cx: xAt(i), cy: yAt(value), r: 4.5, fill: series.color, stroke: "#fffdf8", "stroke-width": 2 }));
    });

    const tip = html(plot, "div", "chart-tip");
    let current = 0;
    function show(i) {
      current = Math.max(0, Math.min(spec.x.length - 1, i));
      crosshair.setAttribute("x1", xAt(current));
      crosshair.setAttribute("x2", xAt(current));
      crosshair.setAttribute("visibility", "visible");
      tip.textContent = "";
      html(tip, "div", "chart-tip-x", `${spec.xLabel} ${spec.x[current]}`);
      spec.series.forEach((series) => {
        const row = html(tip, "div", "chart-key");
        html(row, "i", "").style.background = series.color;
        html(row, "strong", "", series.values[current].toFixed(spec.decimals));
        row.append(` ${series.name}`);
      });
      const onRight = current >= spec.x.length / 2;
      tip.style.left = onRight ? "auto" : `${(100 * (xAt(current) + 12)) / width}%`;
      tip.style.right = onRight ? `${100 - (100 * (xAt(current) - 12)) / width}%` : "auto";
      tip.style.display = "block";
    }
    function hide() {
      tip.style.display = "none";
      crosshair.setAttribute("visibility", "hidden");
    }
    svg.addEventListener("pointermove", (event) => {
      const box = svg.getBoundingClientRect();
      const x = ((event.clientX - box.left) / box.width) * width;
      show(Math.round((x - xAt(0)) / (xAt(1) - xAt(0))));
    });
    svg.addEventListener("pointerleave", hide);
    svg.addEventListener("focus", () => show(current));
    svg.addEventListener("blur", hide);
    svg.addEventListener("keydown", (event) => {
      if (event.key === "ArrowRight") show(current + 1);
      else if (event.key === "ArrowLeft") show(current - 1);
      else return;
      event.preventDefault();
    });
  }
  document.querySelectorAll("figure.linechart").forEach(build);
})();

/* Draws every chart of the page. The chart definitions (data + layout) are written by
   src/build_site.py into window.CHARTS; this file only hands them to Plotly. */
(function () {
  var config = { displayModeBar: false, responsive: true, scrollZoom: false };
  function draw() {
    var specs = window.CHARTS || {};
    document.querySelectorAll("[data-chart]").forEach(function (el) {
      var spec = specs[el.getAttribute("data-chart")];
      if (!spec || !window.Plotly) { return; }
      var layout = spec.layout;
      // narrow screens: a chart may carry a "compact" variant of some layout keys (margins, labels)
      if (spec.compact && el.clientWidth < 600) { layout = Object.assign({}, layout, spec.compact); }
      Plotly.newPlot(el, spec.data, layout, config);
    });
  }
  if (document.readyState === "loading") { document.addEventListener("DOMContentLoaded", draw); } else { draw(); }
})();

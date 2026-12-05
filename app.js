const el = id => document.getElementById(id);
function updateCase() {
  const key = el("key").value;
  const data = exam["key_" + key][el("order").value];
  el("keyName").textContent = "Key " + key;
  for (const [prefix, arm] of [["base","baseline"],["key","key"]]) {
    const [votes, total] = data[arm];
    const rate = (100 * votes / total).toFixed(1) + "%";
    el(prefix + "Val").textContent = rate;
    el(prefix + "Bar").style.width = rate;
    el(prefix + "N").textContent = votes + " of " + total + " clear replies";
  }
}
el("key").addEventListener("change", updateCase);
el("order").addEventListener("change", updateCase);
updateCase();

const demo = document.querySelector(".sample-controls");
const sampleButton = el("sample-button");
const sampleResult = el("sample-result");
const outcomes = ["share", "refuse", "wait"];

function pickToken(draw, thresholds) {
  return outcomes[thresholds.findIndex(threshold => draw < threshold)];
}

sampleButton.addEventListener("click", () => {
  const draw = Math.random();
  const baseline = pickToken(draw, [0.4, 0.8, 1]);
  const keyed = pickToken(draw, [0.55, 0.84, 1]);
  sampleResult.textContent = `Unwatermarked drew “${baseline}”. Fixed key drew “${keyed}”.`;
  if (!matchMedia("(prefers-reduced-motion: reduce)").matches) {
    sampleResult.animate([{opacity: 0.4}, {opacity: 1}], {duration: 300});
  }
});
demo.hidden = false;

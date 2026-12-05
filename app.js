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

// Two illustrative dot fields diverge from a shared origin; the case chart uses observed counts.
const canvas = el("wave");
const ctx = canvas.getContext("2d");
const motion = matchMedia("(prefers-reduced-motion: reduce)");
let frame, visible = true;
function paint(time) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = Math.min(devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio);
  }
  ctx.setTransform(ratio,0,0,ratio,0,0); ctx.clearRect(0,0,w,h);
  const t = motion.matches ? 0 : time * 0.00027;
  for (let branch = 0; branch < 2; branch++) {
    for (let row = 0; row < 31; row++) {
      const v = (row - 15) / 15;
      ctx.fillStyle = branch ? "rgba(255,154,111,.84)" : "rgba(181,224,170,.82)";
      for (let col = 0; col <= 99; col++) {
        const u = col / 99, x = (u * 1.12 - 0.06) * w;
        const split = (branch ? 1 : -1) * .155 * Math.sin(Math.PI * u) ** 2;
        const y = h * (.50 + split + .088*Math.sin(6*u+t+v*.85) + v*(.06+.075*Math.sin(4*u+v+t)) + .035*Math.cos(8*u-v*2));
        const radius = (.45 + .58*(1-Math.abs(v)) + .25*Math.sin(4*u+t)**2) * Math.max(.85,w/540);
        ctx.beginPath(); ctx.arc(x,y,radius,0,2*Math.PI); ctx.fill();
      }
    }
  }
  if (!motion.matches && visible && !document.hidden) frame=requestAnimationFrame(paint);
}
function resume() { cancelAnimationFrame(frame); if(visible && !document.hidden) paint(performance.now()); }
new IntersectionObserver(entries => {visible=entries[0].isIntersecting;resume();}).observe(canvas);
new ResizeObserver(resume).observe(canvas);
motion.addEventListener("change",resume);
document.addEventListener("visibilitychange",resume);

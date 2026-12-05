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

const slides = Array.from(document.querySelectorAll(".decoding article"));
let current = 0;
function showExample(index) {
  current = (index + slides.length) % slides.length;
  slides.forEach((slide, i) => { slide.hidden = i !== current; });
  el("position").textContent = `Example ${current + 1} of ${slides.length}`;
  el("slide-topic").textContent = " · " + slides[current].querySelector("h4").textContent;
}
el("previous").addEventListener("click", () => showExample(current - 1));
el("next").addEventListener("click", () => showExample(current + 1));
showExample(0);
document.querySelector(".slide-controls").hidden = false;

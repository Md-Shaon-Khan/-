
// Create the cursor glow element.
const glow = document.createElement("div");
glow.className = "cursor-glow";
glow.setAttribute("aria-hidden", "true");
document.body.appendChild(glow);

let tx = 0;
let ty = 0;
let x = 0;
let y = 0;
let running = false;

// Move the glow smoothly toward the pointer.
function tick() {
  x += (tx - x) * 0.2;
  y += (ty - y) * 0.2;

  glow.style.transform = `translate(${x}px, ${y}px)`;

  if (Math.abs(tx - x) > 0.3 || Math.abs(ty - y) > 0.3) {
    requestAnimationFrame(tick);
  } else {
    running = false;
  }
}

document.addEventListener("pointermove", (e) => {
  if (e.pointerType === "touch") return;

  // Keep the glow hidden over the navbar.
  if (e.target.closest && e.target.closest(".nav-wrap")) {
    glow.classList.remove("on");
    return;
  }

  tx = e.clientX;
  ty = e.clientY;

  if (!glow.classList.contains("on")) {
    x = tx;
    y = ty;
    glow.classList.add("on");
  }

  if (!running) {
    running = true;
    requestAnimationFrame(tick);
  }
});

document.documentElement.addEventListener("mouseleave", () => {
  glow.classList.remove("on");
});

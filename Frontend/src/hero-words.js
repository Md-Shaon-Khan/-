
// Split the hero headline into animated words.
function splitHeadline(h1) {
  if (h1.dataset.split) return;

  h1.dataset.split = "1";
  h1.setAttribute(
    "aria-label",
    h1.textContent.replace(/\s+/g, " ").trim()
  );

  let i = 0;
  const frag = document.createDocumentFragment();

  const walk = (node, gradient) => {
    node.childNodes.forEach((child) => {
      if (child.nodeType === Node.TEXT_NODE) {
        child.textContent.split(/(\s+)/).forEach((part) => {
          if (!part) return;

          if (/^\s+$/.test(part)) {
            frag.appendChild(document.createTextNode(" "));
          } else {
            const w = document.createElement("span");

            w.className = "w" + (gradient ? " grad" : "");
            w.style.setProperty("--i", i++);
            w.setAttribute("aria-hidden", "true");
            w.textContent = part;

            frag.appendChild(w);
          }
        });
      } else if (child.nodeType === Node.ELEMENT_NODE) {
        // Preserve gradient styling on nested words.
        walk(child, gradient || child.classList.contains("grad"));
      }
    });
  };

  walk(h1, false);
  h1.textContent = "";
  h1.appendChild(frag);
}

// Find and process hero headlines.
function scan() {
  document.querySelectorAll(".hero h1").forEach(splitHeadline);
}

new MutationObserver(scan).observe(document.documentElement, {
  childList: true,
  subtree: true,
});

scan();

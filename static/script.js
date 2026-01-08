// Loading Screen
window.addEventListener('load', () => {
  setTimeout(() => {
    document.getElementById('loadingScreen').classList.add('hidden');
  }, 800);
});

const menuItems = document.querySelectorAll('.menu-item');
const contentSections = document.querySelectorAll('.content-section');
const menuGrid = document.getElementById('menuGrid');
const mainHeader = document.getElementById('mainHeader');
const mainFooter = document.getElementById('mainFooter');

let isTransitioning = false;
let liveImg;

document.addEventListener("DOMContentLoaded", () => {
  liveImg = document.getElementById("liveFeed");
});

// MENU CLICK
menuItems.forEach(item => {
  item.addEventListener('click', () => {
    if (isTransitioning) return;

    stopLiveDetection();   // 🔴 CRITICAL for ESP32
    showSection(item.dataset.section);
  });
});


function showSection(id) {
  isTransitioning = true;

  menuGrid.style.display = 'none';
  mainHeader.style.display = 'none';
  mainFooter.style.display = 'none';

  contentSections.forEach(sec => sec.classList.remove('active'));
  const section = document.getElementById(id);
  section.classList.add('active');

  isTransitioning = false;
}

// BACK BUTTON
function backToMenu() {
  if (isTransitioning) return;
  isTransitioning = true;

  document.querySelector('.content-section.active')?.classList.remove('active');

  menuGrid.style.display = 'grid';
  mainHeader.style.display = 'block';
  mainFooter.style.display = 'block';

  stopLiveDetection();

  isTransitioning = false;
}
// START LIVE DETECTION
document.getElementById("startLive").addEventListener("click", () => {
  if (!liveImg) return;

  const source = document.getElementById("cameraSelect").value;

if (source === "esp32") {
  liveImg.src = `/live?source=esp32&t=${Date.now()}`;

  } else {
    liveImg.src = `/live?source=webcam&t=${Date.now()}`;
  }

  liveImg.style.display = "block";
  document.getElementById("startLive").style.display = "none";
  document.getElementById("stopLive").style.display = "inline-block";
});

// STOP LIVE DETECTION
document.getElementById("stopLive").addEventListener("click", stopLiveDetection);

function stopLiveDetection() {
  if (!liveImg) return;

  // 🔴 force disconnect MJPEG
  liveImg.src = "";
  liveImg.style.display = "none";

  document.getElementById("startLive").style.display = "inline-block";
  document.getElementById("stopLive").style.display = "none";
}


// Properly allow form submission
document.querySelectorAll('form').forEach(form => {
  form.addEventListener('submit', e => {
    e.stopPropagation();
  });
});

// Keep upload-photo section open after submission
window.addEventListener("DOMContentLoaded", () => {
  const outputImage = document.body.getAttribute("data-output-image");
  if (outputImage) showSection("upload-photo");
});

const drop = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
const preview = document.getElementById('preview');
const result = document.getElementById('result');
const captionText = document.getElementById('captionText');
const audioEl = document.getElementById('audio');
const loading = document.getElementById('loading');

// Backend Base URL
const API_BASE = "http://127.0.0.1:5000";

drop.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', e => handleFiles(e.target.files));

function preventDefaults(e) { e.preventDefault(); e.stopPropagation(); }
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(ev => drop.addEventListener(ev, preventDefaults, false));
drop.addEventListener('drop', e => handleFiles(e.dataTransfer.files));

function handleFiles(files) {
    if (!files || !files[0]) return;
    const file = files[0];
    const reader = new FileReader();
    reader.onload = e => {
        preview.src = e.target.result;
        result.hidden = false;
        audioEl.hidden = true;
        captionText.textContent = 'Generating...';
    }
    reader.readAsDataURL(file);
    upload(file);
}

async function upload(file) {
    loading.hidden = false;
    const fd = new FormData();
    fd.append('image', file);
    
    try {
        // Updated to use full URL
        const res = await fetch(`${API_BASE}/api/upload`, { method: 'POST', body: fd });
        const data = await res.json();
        loading.hidden = true;

        if (res.ok) {
            captionText.textContent = data.caption || "—";
            if (data.audio_file) {
                // Critical fix: Combine Base URL with audio path
                audioEl.src = `${API_BASE}${data.audio_file}`;
                audioEl.hidden = false;
                audioEl.load(); // Refresh the player
                audioEl.play(); // Auto-play the voice
            }
        } else {
            captionText.textContent = data.error || "Server error";
        }
    } catch (err) {
        loading.hidden = true;
        captionText.textContent = "Connection error: " + err.message;
    }
}
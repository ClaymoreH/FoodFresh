let stream = null;

const video = document.getElementById('video');
const canvas = document.getElementById('canvas');
const cameraModal = document.getElementById('cameraModal');
const fileInput = document.getElementById('fileInput');
const loading = document.getElementById('loading');
const resultSection = document.getElementById('resultSection');

fileInput.addEventListener('change', async (e) => {
    if (e.target.files[0]) analisarArquivo(e.target.files[0]);
});

async function analisarArquivo(file) {
    loading.hidden = false;
    resultSection.hidden = true;

    const formData = new FormData();
    formData.append('file', file);

    const res = await fetch('/analisar', { method: 'POST', body: formData });
    mostrarResultado(await res.json());
}

async function abrirCamera() {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    cameraModal.style.display = 'flex';
}

function fecharCamera() {
    if (stream) stream.getTracks().forEach(t => t.stop());
    cameraModal.style.display = 'none';
}

function capturarFoto() {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    fecharCamera();
    analisarCamera(canvas.toDataURL('image/jpeg', 0.9));
}

async function analisarCamera(image) {
    loading.hidden = false;
    resultSection.hidden = true;

    const res = await fetch('/analisar-camera', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image })
    });

    mostrarResultado(await res.json());
}
function mostrarResultado(r) {
    loading.hidden = true;
    resultSection.hidden = false;

    document.getElementById('resultImage').src = r.imagem_url;

    const badge = document.getElementById('statusBadge');
    const icon = document.getElementById('statusIcon');
    const text = document.getElementById('statusText');

    // Reset de classes
    badge.classList.remove('badge-fresh', 'badge-rotten');

    if (r.classe === 'fresh') {
        badge.classList.add('badge-fresh');
        icon.textContent = '';
        text.textContent = 'Fresco';
    } else {
        badge.classList.add('badge-rotten');
        icon.textContent = '';
        text.textContent = 'Estragado';
    }

    const fresco = Math.round(r.prob_fresco);
    document.getElementById('barFresh').style.width = fresco + '%';
    document.getElementById('barRotten').style.width = (100 - fresco) + '%';

    document.getElementById('confidenceValue').textContent =
        Math.round(r.confianca);

    document.getElementById('funnyText').textContent = r.frase;
}


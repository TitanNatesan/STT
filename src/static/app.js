/**
 * Multi-Model STT Frontend Application
 * Handles WebSocket communication, audio capture, and Chart.js visualization
 */

// State
let socket = null;
let audioContext = null;
let processor = null;
let stream = null;
let chart = null;
let modelTranscripts = {};
let sensitivity = 30;

// DOM Elements
const startBtn = document.getElementById('startBtn');
const stopBtn = document.getElementById('stopBtn');
const statusDiv = document.getElementById('status');
const statusDot = document.getElementById('statusDot');
const sensitivitySlider = document.getElementById('sensitivitySlider');
const sensitivityValue = document.getElementById('sensitivityValue');
const audioLevelBar = document.getElementById('audioLevel');
const modelsContainer = document.getElementById('modelsContainer');
const cpuValue = document.getElementById('cpuValue');
const latencyCards = document.getElementById('latencyCards');
const enhanceToggle = document.getElementById('enhanceToggle');
const calibrateBtn = document.getElementById('calibrateBtn');
const calibStatus = document.getElementById('calibStatus');
const modelSelect = document.getElementById('modelSelect'); // New

// Initialize Chart
function initChart() {
    const ctx = document.getElementById('latencyChart').getContext('2d');
    chart = new Chart(ctx, {
        type: 'line',
        data: {
            labels: [],
            datasets: []
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: { duration: 0 },
            scales: {
                x: { display: false },
                y: {
                    beginAtZero: true,
                    title: { display: true, text: 'Latency (ms)', color: '#4b5563' },
                    grid: { color: 'rgba(0,0,0,0.05)' },
                    ticks: { color: '#6b7280' }
                }
            },
            plugins: {
                legend: { labels: { color: '#374151' } }
            }
        }
    });
}

// Fetch model info and create UI
async function initModels() {
    try {
        const response = await fetch('/api/models');
        const data = await response.json();

        modelsContainer.innerHTML = '';
        latencyCards.innerHTML = '';
        chart.data.datasets = [];

        // Reset dropdown (keep "All" option)
        modelSelect.innerHTML = '<option value="all">Compare All (Parallel)</option>';

        data.models.forEach((model) => {
            // Add to dropdown
            const option = document.createElement('option');
            option.value = model.id;
            option.textContent = model.display_name;
            modelSelect.appendChild(option);

            // Create model card
            const card = document.createElement('div');
            card.className = 'card rounded-xl p-6 transition-all border border-gray-200';
            card.id = `model-card-${model.id}`;
            card.innerHTML = `
                <div class="flex justify-between items-center mb-4 pb-4 border-b border-gray-200">
                    <div class="flex items-center gap-2 font-semibold text-gray-900">
                        <div class="w-3 h-3 rounded-full" style="background: ${model.color}"></div>
                        ${model.display_name}
                    </div>
                    <div class="text-sm text-gray-600">
                        <span id="latency-${model.id}" class="text-gray-900 font-semibold">0</span>ms
                    </div>
                </div>
                <div id="output-${model.id}" class="min-h-[150px] max-h-[250px] overflow-y-auto p-4 bg-gray-50 rounded-lg text-base leading-relaxed text-gray-800 border border-gray-200"></div>
            `;
            modelsContainer.appendChild(card);

            modelTranscripts[model.id] = { final: '', partial: '' };

            // Create latency stat card
            const statCard = document.createElement('div');
            statCard.className = 'bg-gray-50 rounded-lg p-4 text-center min-w-[120px] border border-gray-200';
            statCard.id = `stat-card-${model.id}`;
            statCard.innerHTML = `
                <div class="text-xs font-medium text-gray-600 mb-1">${model.display_name}</div>
                <div id="avg-latency-${model.id}" class="text-2xl font-bold" style="color: ${model.color}">${0}ms</div>
            `;
            latencyCards.appendChild(statCard);

            // Add chart dataset
            chart.data.datasets.push({
                label: model.display_name,
                data: [],
                borderColor: model.color,
                backgroundColor: model.color + '33',
                tension: 0.3,
                fill: true,
                pointRadius: 0
            });
        });

        chart.update();
    } catch (error) {
        console.error('Failed to fetch models:', error);
    }
}

// Start recording
async function startRecording() {
    startBtn.disabled = true;
    stopBtn.disabled = false;
    updateStatus('Connecting...', 'connecting');

    Object.keys(modelTranscripts).forEach(id => {
        modelTranscripts[id] = { final: '', partial: '' };
        const output = document.getElementById(`output-${id}`);
        if (output) output.innerHTML = '';
    });

    socket = new WebSocket(`ws://${window.location.host}/ws`);

    socket.onopen = async () => {
        updateStatus('Connected', 'connected');
        sendConfig(); // Send initial config
        await initAudio();
    };

    socket.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.type === 'calibration_status') {
            if (data.status === 'recording') {
                calibStatus.textContent = "Silence...";
            } else if (data.status === 'complete') {
                calibStatus.textContent = "Active ✔";
                calibStatus.classList.remove("text-yellow-300", "animate-pulse");
                calibStatus.classList.add("text-green-400");
                calibrateBtn.disabled = false;
                setTimeout(() => {
                    calibStatus.textContent = "Room Noise";
                    calibStatus.classList.remove("text-green-400");
                }, 3000);
            }
            return;
        }

        handleResults(data);
    };

    socket.onclose = () => {
        updateStatus('Disconnected', 'disconnected');
        stopRecordingCleanup();
    };

    socket.onerror = (error) => {
        console.error('WebSocket error:', error);
        updateStatus('Error', 'error');
    };
}

function stopRecording() {
    if (socket) socket.close();
    stopRecordingCleanup();
}

function stopRecordingCleanup() {
    startBtn.disabled = false;
    stopBtn.disabled = true;

    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        stream = null;
    }

    if (audioContext && audioContext.state !== 'closed') {
        audioContext.close();
        audioContext = null;
    }
    processor = null;
}

async function initAudio() {
    try {
        audioContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: 16000 });
        stream = await navigator.mediaDevices.getUserMedia({
            audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
        });

        const source = audioContext.createMediaStreamSource(stream);
        processor = audioContext.createScriptProcessor(4096, 1, 1);

        source.connect(processor);
        processor.connect(audioContext.destination);

        processor.onaudioprocess = (e) => {
            if (socket && socket.readyState === WebSocket.OPEN) {
                const inputData = e.inputBuffer.getChannelData(0);
                const buffer = new ArrayBuffer(inputData.length * 2);
                const view = new DataView(buffer);

                for (let i = 0; i < inputData.length; i++) {
                    let s = Math.max(-1, Math.min(1, inputData[i]));
                    s = s < 0 ? s * 0x8000 : s * 0x7FFF;
                    view.setInt16(i * 2, s, true);
                }
                socket.send(buffer);
            }
        };
    } catch (error) {
        console.error('Audio init error:', error);
        updateStatus('Microphone error', 'error');
    }
}

function handleResults(data) {
    if (data.audio_level !== undefined) {
        audioLevelBar.style.width = `${data.audio_level * 100}%`;
    }

    if (data.cpu_percent !== undefined) {
        cpuValue.textContent = `${data.cpu_percent.toFixed(1)}%`;
    }

    if (data.models) {
        data.models.forEach(model => {
            const transcript = modelTranscripts[model.id];
            if (!transcript) return;

            if (model.result_type === 'final' && model.text) {
                transcript.final += model.text + ' ';
                transcript.partial = '';
            } else if (model.result_type === 'partial') {
                transcript.partial = model.text;
            }

            const output = document.getElementById(`output-${model.id}`);
            if (output) {
                output.innerHTML = `<span class="text-gray-900 font-medium">${transcript.final}</span><span class="text-gray-500 italic">${transcript.partial}</span>`;
                output.scrollTop = output.scrollHeight;
            }

            const latencyEl = document.getElementById(`latency-${model.id}`);
            if (latencyEl) latencyEl.textContent = model.stats.latency_ms;

            const avgLatencyEl = document.getElementById(`avg-latency-${model.id}`);
            if (avgLatencyEl) avgLatencyEl.textContent = `${model.stats.avg_latency_ms}ms`;

            const datasetIndex = chart.data.datasets.findIndex(ds => ds.label === model.stats.display_name);
            if (datasetIndex !== -1) {
                chart.data.datasets[datasetIndex].data = model.stats.latency_history;
            }
        });

        if (data.models.length > 0 && data.models[0].stats.latency_history) {
            chart.data.labels = data.models[0].stats.latency_history.map((_, i) => i);
        }
        chart.update('none');
    }
}

function updateStatus(text, state) {
    statusDiv.textContent = text;
    statusDot.className = 'w-3 h-3 rounded-full status-dot';
    if (state === 'connected') {
        statusDot.classList.add('bg-green-500', 'connected', 'shadow-lg', 'shadow-green-500/50');
    } else if (state === 'error') {
        statusDot.classList.add('bg-red-500');
    } else if (state === 'connecting') {
        statusDot.classList.add('bg-yellow-500');
    } else {
        statusDot.classList.add('bg-gray-400');
    }
}

// Event listeners
startBtn.addEventListener('click', startRecording);
stopBtn.addEventListener('click', stopRecording);

function sendConfig() {
    if (socket && socket.readyState === WebSocket.OPEN) {
        socket.send(JSON.stringify({
            type: 'config',
            sensitivity: sensitivity / 100,
            enhance: enhanceToggle.checked,
            active_model: modelSelect.value
        }));
    }
}

function updateUIForSelection() {
    const selected = modelSelect.value;
    const cards = modelsContainer.children;
    const stats = latencyCards.children;

    for (let card of cards) {
        const modelId = card.id.replace('model-card-', '');
        if (selected === 'all' || modelId === selected) {
            card.style.opacity = '1';
            card.style.display = 'block';
        } else {
            card.style.opacity = '0.3';
            card.style.display = 'none'; // Optional: hide completely
        }
    }

    // Also update chart visibility if possible (simplified here)
}

sensitivitySlider.addEventListener('input', (e) => {
    sensitivity = parseInt(e.target.value);
    sensitivityValue.textContent = `${sensitivity}%`;
    sendConfig();
});

enhanceToggle.addEventListener('change', () => {
    sendConfig();
});

modelSelect.addEventListener('change', () => {
    sendConfig();
    updateUIForSelection();
});

calibrateBtn.addEventListener('click', () => {
    if (!socket || socket.readyState !== WebSocket.OPEN) return;

    if (startBtn.disabled) { // If recording
        socket.send(JSON.stringify({ type: 'start_calibration' }));
        calibrateBtn.disabled = true;
        calibStatus.textContent = "Listening...";
        calibStatus.classList.add("text-yellow-300", "animate-pulse");
    } else {
        alert("Please start recording first to calibrate.");
    }
});

document.addEventListener('DOMContentLoaded', () => {
    initChart();
    initModels();
});

/**
 * STT Studio - Frontend Controller
 * Clean, maintainable JavaScript for the speech recognition dashboard
 */

// ============================================
// State
// ============================================
let socket = null;
let audioContext = null;
let processor = null;
let mediaStream = null;
let chart = null;
let transcripts = {};
let activeEngines = new Set();

// ============================================
// DOM Elements
// ============================================
const elements = {
    startBtn: document.getElementById('startBtn'),
    stopBtn: document.getElementById('stopBtn'),
    statusDot: document.getElementById('statusDot'),
    statusText: document.getElementById('statusText'),
    engineList: document.getElementById('engineList'),
    selectAllBtn: document.getElementById('selectAllBtn'),
    selectNoneBtn: document.getElementById('selectNoneBtn'),
    visualizer: document.getElementById('visualizer'),
    sensitivitySlider: document.getElementById('sensitivitySlider'),
    sensitivityValue: document.getElementById('sensitivityValue'),
    enhanceToggle: document.getElementById('enhanceToggle'),
    calibrateBtn: document.getElementById('calibrateBtn'),
    cpuUsage: document.getElementById('cpuUsage'),
    modelsContainer: document.getElementById('modelsContainer'),
    latencyStats: document.getElementById('latencyStats'),
    clearAllBtn: document.getElementById('clearAllBtn')
};

// ============================================
// Initialization
// ============================================
document.addEventListener('DOMContentLoaded', () => {
    initVisualizer();
    initChart();
    loadEngines();
    bindEvents();
});

function initVisualizer() {
    for (let i = 0; i < 24; i++) {
        const bar = document.createElement('div');
        bar.className = 'audio-bar';
        elements.visualizer.appendChild(bar);
    }
}

function initChart() {
    const ctx = document.getElementById('latencyChart').getContext('2d');
    chart = new Chart(ctx, {
        type: 'line',
        data: { labels: [], datasets: [] },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            scales: {
                x: { display: false },
                y: {
                    beginAtZero: true,
                    grid: { color: 'rgba(255,255,255,0.05)' },
                    ticks: { color: '#64748b', font: { size: 10 } }
                }
            },
            plugins: {
                legend: {
                    position: 'top',
                    align: 'end',
                    labels: {
                        color: '#94a3b8',
                        font: { size: 10 },
                        usePointStyle: true,
                        boxWidth: 6
                    }
                }
            }
        }
    });
}

function bindEvents() {
    elements.startBtn.onclick = startSession;
    elements.stopBtn.onclick = stopSession;
    elements.selectAllBtn.onclick = () => toggleAllEngines(true);
    elements.selectNoneBtn.onclick = () => toggleAllEngines(false);
    elements.clearAllBtn.onclick = clearAllTranscripts;

    elements.sensitivitySlider.oninput = (e) => {
        elements.sensitivityValue.textContent = parseFloat(e.target.value).toFixed(2);
        sendConfig();
    };

    elements.enhanceToggle.onclick = () => {
        elements.enhanceToggle.classList.toggle('active');
        sendConfig();
    };

    elements.calibrateBtn.onclick = () => {
        if (socket?.readyState === WebSocket.OPEN) {
            socket.send(JSON.stringify({ type: 'start_calibration' }));
        }
    };
}

// ============================================
// Engine Management
// ============================================
async function loadEngines() {
    try {
        const res = await fetch('/api/all-models');
        const data = await res.json();
        renderEngineList(data.models);
        renderEngineCards(data.models);
        setupChart(data.models);
    } catch (err) {
        console.error('Failed to load engines:', err);
    }
}

function renderEngineList(models) {
    elements.engineList.innerHTML = '';

    models.forEach(model => {
        // Show ready and available engines (not_downloaded goes to cards only)
        const canSelect = model.status === 'ready' || model.status === 'available';
        if (!canSelect) return;

        const isLoaded = model.status === 'ready';
        const isSelected = activeEngines.has(model.id);

        const item = document.createElement('div');
        item.className = 'engine-item' + (isSelected ? ' active' : '');
        item.dataset.engineId = model.id;
        item.dataset.status = model.status;

        // Status indicator with tooltip
        let statusBadge = '';
        if (isLoaded) {
            statusBadge = '<span class="engine-status ready" title="Loaded in memory">●</span>';
        } else {
            statusBadge = '<span class="engine-status available" title="Available (will load on selection)">○</span>';
        }

        item.innerHTML = `
            <div class="checkbox"></div>
            <span class="engine-name">${model.display_name}</span>
            <span class="engine-status-container">${statusBadge}</span>
        `;

        item.onclick = () => toggleEngine(model.id, item);
        elements.engineList.appendChild(item);
    });
}

async function toggleEngine(id, item) {
    const wasActive = activeEngines.has(id);
    const currentStatus = item.dataset.status;

    if (wasActive) {
        // Deselect and unload
        activeEngines.delete(id);
        item.classList.remove('active');

        // Unload the engine if it was loaded
        if (currentStatus === 'ready') {
            item.querySelector('.engine-status-container').innerHTML =
                '<span class="engine-status loading">⟳</span>';

            try {
                await fetch('/api/unload-engine', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ engine_id: id })
                });

                // Refresh to update status
                await loadEngines();
            } catch (err) {
                console.error('Failed to unload engine:', err);
            }
        }
    } else {
        // Select and load if not already loaded
        activeEngines.add(id);
        item.classList.add('active');

        // Load the engine if it's not already loaded
        if (currentStatus === 'available') {
            item.querySelector('.engine-status-container').innerHTML =
                '<span class="engine-status loading">⟳</span>';

            try {
                const res = await fetch('/api/load-engines', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ engines: [id] })
                });
                const result = await res.json();

                if (result.success) {
                    // Refresh to update status
                    await loadEngines();
                } else {
                    console.error('Failed to load engine:', result);
                    activeEngines.delete(id);
                    item.classList.remove('active');
                }
            } catch (err) {
                console.error('Failed to load engine:', err);
                activeEngines.delete(id);
                item.classList.remove('active');
            }
        }
    }

    updateCardVisibility();
}

function toggleAllEngines(select) {
    document.querySelectorAll('.engine-item').forEach(item => {
        const id = item.dataset.engineId;
        if (select) {
            activeEngines.add(id);
            item.classList.add('active');
        } else {
            activeEngines.delete(id);
            item.classList.remove('active');
        }
    });
    updateCardVisibility();
    sendConfig();
}

function updateCardVisibility() {
    document.querySelectorAll('.engine-card').forEach(card => {
        const id = card.dataset.engineId;
        if (id) {
            card.style.display = activeEngines.has(id) ? 'flex' : 'none';
        }
    });
}

function renderEngineCards(models) {
    elements.modelsContainer.innerHTML = '';
    elements.latencyStats.innerHTML = '';

    models.forEach(model => {
        const isReady = model.status === 'ready';

        const card = document.createElement('div');
        card.className = 'engine-card';
        card.dataset.engineId = model.id;

        if (isReady) {
            // Determine processing type
            const isRealtime = model.id.includes('vosk') || model.id.includes('google');
            const processingBadge = isRealtime
                ? '<span class="badge badge-realtime" title="Word-by-word updates">Real-time</span>'
                : '<span class="badge badge-batch" title="2-3 second chunks">Near Real-time</span>';

            card.innerHTML = `
                <div class="card-header">
                    <div class="card-title">
                        <div class="card-dot" style="background: ${model.color}"></div>
                        ${model.display_name}
                    </div>
                    <div class="header-actions">
                        <button class="btn-icon-sm" onclick="clearTranscript('${model.id}')" title="Clear transcript">
                            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">
                                <polyline points="3 6 5 6 21 6"></polyline>
                                <path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"></path>
                            </svg>
                        </button>
                        ${processingBadge}
                        <span class="badge badge-live">Live</span>
                    </div>
                </div>
                <div class="transcription-body" id="output-${model.id}"></div>
            `;
            transcripts[model.id] = { final: '', partial: '' };

            // Latency stat card
            const stat = document.createElement('div');
            stat.className = 'latency-stat-card';
            stat.id = `stat-${model.id}`;
            stat.innerHTML = `
                <div class="latency-value" style="color: ${model.color}" id="latency-${model.id}">0ms</div>
                <div class="latency-label">${model.display_name.split(' ')[0]}</div>
            `;
            elements.latencyStats.appendChild(stat);
        } else {
            card.innerHTML = `
                <div class="card-header">
                    <div class="card-title" style="opacity: 0.5">${model.display_name}</div>
                    <span class="badge badge-pending">Pending</span>
                </div>
                <div class="transcription-body" style="display: flex; align-items: center; justify-content: center; flex-direction: column; gap: 1rem;">
                    <p class="text-muted">Model not downloaded</p>
                    <button class="btn btn-outline" onclick="downloadModel('${model.id}')">Download</button>
                    <span class="text-muted" id="dl-status-${model.id}" style="font-size: 0.7rem;"></span>
                </div>
            `;
        }

        elements.modelsContainer.appendChild(card);
    });
}

function setupChart(models) {
    chart.data.datasets = [];

    models.forEach(model => {
        if (model.status === 'ready') {
            chart.data.datasets.push({
                label: model.display_name,
                data: [],
                borderColor: model.color,
                backgroundColor: model.color + '20',
                tension: 0.4,
                fill: true,
                pointRadius: 0,
                borderWidth: 2
            });
        }
    });

    chart.update();
}

async function downloadModel(id) {
    const statusEl = document.getElementById(`dl-status-${id}`);
    statusEl.textContent = 'Downloading...';

    try {
        const res = await fetch(`/api/download-model/${id}`, { method: 'POST' });
        const result = await res.json();

        if (result.success) {
            statusEl.textContent = 'Success! Reloading...';
            setTimeout(loadEngines, 1000);
        } else {
            statusEl.textContent = 'Error: ' + result.message;
        }
    } catch (err) {
        statusEl.textContent = 'Network error';
    }
}

function clearTranscript(id) {
    if (transcripts[id]) {
        transcripts[id] = { final: '', partial: '' };
        const el = document.getElementById(`output-${id}`);
        if (el) el.innerHTML = '';
    }
}

function clearAllTranscripts() {
    Object.keys(transcripts).forEach(id => clearTranscript(id));
}

// Make functions globally accessible for inline onclick handlers
window.clearTranscript = clearTranscript;
window.clearAllTranscripts = clearAllTranscripts;

// ============================================
// Session Management
// ============================================
async function startSession() {
    elements.startBtn.disabled = true;
    elements.stopBtn.disabled = false;
    elements.calibrateBtn.disabled = false;

    // Get selected engines
    const selectedEngines = Array.from(activeEngines);

    if (selectedEngines.length === 0) {
        updateStatus('No engines selected', 'offline');
        elements.startBtn.disabled = false;
        elements.stopBtn.disabled = true;
        return;
    }

    updateStatus('Checking engines...', 'connecting');

    // Ensure selected engines are loaded
    try {
        const res = await fetch('/api/all-models');
        const data = await res.json();

        const loadedEngines = data.models
            .filter(m => m.status === 'ready')
            .map(m => m.id);

        const needsLoading = selectedEngines.filter(id => !loadedEngines.includes(id));

        if (needsLoading.length > 0) {
            updateStatus(`Loading ${needsLoading.length} engine(s)...`, 'connecting');

            const loadRes = await fetch('/api/load-engines', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ engines: needsLoading })
            });
            const loadResult = await loadRes.json();

            if (!loadResult.success) {
                updateStatus('Failed to load engines', 'offline');
                elements.startBtn.disabled = false;
                elements.stopBtn.disabled = true;
                return;
            }

            // Refresh engine list
            await loadEngines();
        }

    } catch (err) {
        console.error('Failed to check engines:', err);
        updateStatus('Engine check error', 'offline');
        elements.startBtn.disabled = false;
        elements.stopBtn.disabled = true;
        return;
    }

    updateStatus('Connecting...', 'connecting');

    // Clear transcripts
    Object.keys(transcripts).forEach(id => {
        transcripts[id] = { final: '', partial: '' };
        const el = document.getElementById(`output-${id}`);
        if (el) el.innerHTML = '';
    });

    socket = new WebSocket(`ws://${window.location.host}/ws`);

    socket.onopen = () => {
        updateStatus('Online', 'online');
        sendConfig();
        initAudio();
    };

    socket.onmessage = (e) => {
        const data = JSON.parse(e.data);
        handleMessage(data);
    };

    socket.onclose = () => {
        updateStatus('Offline', 'offline');
        cleanup();
    };

    socket.onerror = () => {
        updateStatus('Error', 'offline');
        cleanup();
    };
}

function stopSession() {
    if (socket) {
        socket.close();
    }
}

function cleanup() {
    elements.startBtn.disabled = false;
    elements.stopBtn.disabled = true;
    elements.calibrateBtn.disabled = true;

    if (mediaStream) {
        mediaStream.getTracks().forEach(t => t.stop());
        mediaStream = null;
    }

    if (audioContext) {
        audioContext.close();
        audioContext = null;
    }

    // Reset visualizer
    Array.from(elements.visualizer.children).forEach(bar => {
        bar.style.height = '3px';
    });
}

function updateStatus(text, state) {
    elements.statusText.textContent = text;
    elements.statusDot.className = 'status-dot ' + state;
}

// ============================================
// Audio Processing
// ============================================
async function initAudio() {
    try {
        audioContext = new AudioContext({ sampleRate: 16000 });
        mediaStream = await navigator.mediaDevices.getUserMedia({
            audio: { echoCancellation: true, noiseSuppression: true }
        });

        const source = audioContext.createMediaStreamSource(mediaStream);
        processor = audioContext.createScriptProcessor(4096, 1, 1);

        source.connect(processor);
        processor.connect(audioContext.destination);

        processor.onaudioprocess = (e) => {
            if (socket?.readyState === WebSocket.OPEN) {
                const input = e.inputBuffer.getChannelData(0);
                const buffer = new Int16Array(input.length);

                for (let i = 0; i < input.length; i++) {
                    buffer[i] = Math.max(-1, Math.min(1, input[i])) * 0x7FFF;
                }

                socket.send(buffer);
            }
        };
    } catch (err) {
        console.error('Audio init failed:', err);
        updateStatus('Mic Error', 'offline');
    }
}

// ============================================
// Message Handling
// ============================================
function handleMessage(data) {
    // Audio level visualization
    if (data.audio_level !== undefined) {
        updateVisualizer(data.audio_level);
    }

    // CPU usage
    if (data.cpu_percent !== undefined) {
        elements.cpuUsage.textContent = data.cpu_percent.toFixed(0) + '%';
    }

    // Transcription results
    if (data.models) {
        data.models.forEach(m => {
            const t = transcripts[m.id];
            if (!t) return;

            if (m.result_type === 'final') {
                t.final += m.text + ' ';
                t.partial = '';
            } else {
                t.partial = m.text;
            }

            const el = document.getElementById(`output-${m.id}`);
            if (el) {
                el.innerHTML = `<span class="final-text">${t.final}</span><span class="partial-text">${t.partial}</span>`;
                el.scrollTop = el.scrollHeight;
            }

            // Update latency
            const latencyEl = document.getElementById(`latency-${m.id}`);
            if (latencyEl) {
                latencyEl.textContent = m.stats.avg_latency_ms + 'ms';
            }

            // Update chart
            const dsIdx = chart.data.datasets.findIndex(d => d.label === m.stats.display_name);
            if (dsIdx !== -1) {
                chart.data.datasets[dsIdx].data = m.stats.latency_history;
            }
        });

        if (data.models.length > 0) {
            chart.data.labels = data.models[0].stats.latency_history.map((_, i) => i);
            chart.update('none');
        }
    }
}

function updateVisualizer(level) {
    const bars = elements.visualizer.children;
    const scaledLevel = level * 100;

    for (let i = 0; i < bars.length; i++) {
        const center = bars.length / 2;
        const dist = Math.abs(i - center) / center;
        const factor = 1 - dist * dist;
        const randomness = 0.7 + Math.random() * 0.6;
        const height = Math.max(3, Math.min(50, scaledLevel * factor * randomness * 1.2));

        bars[i].style.height = height + 'px';
    }
}

// ============================================
// Configuration
// ============================================
function sendConfig() {
    if (socket?.readyState !== WebSocket.OPEN) return;

    const engines = Array.from(activeEngines);

    socket.send(JSON.stringify({
        type: 'config',
        sensitivity: parseFloat(elements.sensitivitySlider.value),
        enhance: elements.enhanceToggle.classList.contains('active'),
        active_model: engines.length === document.querySelectorAll('.engine-item').length ? 'all' : engines
    }));
}

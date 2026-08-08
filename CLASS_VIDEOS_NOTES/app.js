// State
let videos = [];
let currentVideoId = null;

// DOM Elements
const playlistEl = document.getElementById('playlist');
const iframeContainer = document.getElementById('iframe-container');
const currentTitleEl = document.getElementById('current-title');
const btnToggleWatched = document.getElementById('btn-toggle-watched');
const inputTime = document.getElementById('time-input');
const inputProgress = document.getElementById('progress-input');
const btnSaveProgress = document.getElementById('btn-save-progress');
const watchedCountEl = document.getElementById('watched-count');
const totalCountEl = document.getElementById('total-count');

// Initialize
function init() {
    // Usar la variable global videosData proveniente de data.js
    if (typeof videosData !== 'undefined') {
        // Clonamos para no mutar la fuente original
        videos = JSON.parse(JSON.stringify(videosData)); 
    } else {
        alert("Error: No se encontró el archivo data.js o está vacío.");
        videos = [];
    }
    
    mergeWithLocalStorage();
    renderPlaylist();
    updateStats();
    setupEventListeners();
}

function mergeWithLocalStorage() {
    const savedData = JSON.parse(localStorage.getItem('playlist_data') || '{}');
    
    videos = videos.map(video => {
        if (savedData[video.id]) {
            return { ...video, ...savedData[video.id] };
        }
        return video;
    });
}

function saveDataToLocalStorage() {
    const dataToSave = {};
    videos.forEach(v => {
        dataToSave[v.id] = {
            watched: v.watched || false,
            notes: v.notes || '',
            savedTimeInSeconds: v.savedTimeInSeconds || null,
            timeDisplay: v.timeDisplay || ''
        };
    });
    localStorage.setItem('playlist_data', JSON.stringify(dataToSave));
}

// Convert "01:01" or "61" to 61
function parseTimeInputToSeconds(timeStr) {
    if (!timeStr) return null;
    timeStr = timeStr.trim();
    if (timeStr.includes(':')) {
        const parts = timeStr.split(':');
        if (parts.length === 2) {
            const mins = parseInt(parts[0], 10) || 0;
            const secs = parseInt(parts[1], 10) || 0;
            return (mins * 60) + secs;
        } else if (parts.length === 3) {
            const hrs = parseInt(parts[0], 10) || 0;
            const mins = parseInt(parts[1], 10) || 0;
            const secs = parseInt(parts[2], 10) || 0;
            return (hrs * 3600) + (mins * 60) + secs;
        }
    }
    const asInt = parseInt(timeStr, 10);
    return isNaN(asInt) ? null : asInt;
}

function renderPlaylist() {
    playlistEl.innerHTML = '';
    videos.forEach(video => {
        const el = document.createElement('div');
        el.className = `playlist-item ${video.watched ? 'is-watched' : ''} ${video.id === currentVideoId ? 'active' : ''}`;
        el.dataset.id = video.id;
        
        let notesIndicator = '';
        if (video.notes || video.timeDisplay) {
            notesIndicator = `<i class="ri-sticky-note-line" title="Guardado: ${video.timeDisplay || ''} ${video.notes || ''}"></i>`;
        }

        el.innerHTML = `
            <div class="item-title">${video.title}</div>
            <div class="item-meta">
                <span>${notesIndicator}</span>
                <span class="badge-watched"><i class="ri-check-line"></i> Visto</span>
            </div>
        `;
        
        el.addEventListener('click', () => selectVideo(video.id));
        playlistEl.appendChild(el);
    });
}

function selectVideo(id) {
    currentVideoId = id;
    const video = videos.find(v => v.id === id);
    
    if (!video) return;

    // Update UI
    renderPlaylist();
    currentTitleEl.textContent = video.title;
    
    // Inject iframe with start time if exists
    let finalUrl = video.url;
    if (video.savedTimeInSeconds) {
        try {
            const urlObj = new URL(finalUrl);
            urlObj.searchParams.set('nav', JSON.stringify({ playbackOptions: { startTimeInSeconds: video.savedTimeInSeconds } }));
            finalUrl = urlObj.toString();
        } catch (e) {
            console.error("Error modificando URL del iframe:", e);
        }
    }
    
    iframeContainer.innerHTML = `<iframe src="${finalUrl}" width="1280" height="720" frameborder="0" scrolling="no" allowfullscreen title="${video.title}" style="border:none; position: absolute; top: 0; left: 0; right: 0; bottom: 0; height: 100%; max-width: 100%;"></iframe>`;
    
    // Enable controls
    btnToggleWatched.disabled = false;
    inputTime.disabled = false;
    inputProgress.disabled = false;
    btnSaveProgress.disabled = false;
    
    // Set control values
    inputTime.value = video.timeDisplay || '';
    inputProgress.value = video.notes || '';
    updateWatchedButtonState(video.watched);
}

function updateWatchedButtonState(isWatched) {
    if (isWatched) {
        btnToggleWatched.innerHTML = `<i class="ri-check-double-line"></i> Visto`;
        btnToggleWatched.classList.add('success');
    } else {
        btnToggleWatched.innerHTML = `<i class="ri-check-line"></i> Marcar como visto`;
        btnToggleWatched.classList.remove('success');
    }
}

function setupEventListeners() {
    btnToggleWatched.addEventListener('click', () => {
        if (!currentVideoId) return;
        const video = videos.find(v => v.id === currentVideoId);
        video.watched = !video.watched;
        
        saveDataToLocalStorage();
        updateWatchedButtonState(video.watched);
        renderPlaylist();
        updateStats();
    });

    btnSaveProgress.addEventListener('click', () => {
        if (!currentVideoId) return;
        const video = videos.find(v => v.id === currentVideoId);
        
        video.timeDisplay = inputTime.value;
        video.savedTimeInSeconds = parseTimeInputToSeconds(inputTime.value);
        video.notes = inputProgress.value;
        
        saveDataToLocalStorage();
        renderPlaylist();
        
        // Visual feedback
        const originalText = btnSaveProgress.textContent;
        btnSaveProgress.textContent = "¡Guardado!";
        btnSaveProgress.classList.add('success');
        setTimeout(() => {
            btnSaveProgress.textContent = originalText;
            btnSaveProgress.classList.remove('success');
        }, 2000);
    });
}

function updateStats() {
    const watched = videos.filter(v => v.watched).length;
    watchedCountEl.textContent = watched;
    totalCountEl.textContent = videos.length;
}

// Start
document.addEventListener('DOMContentLoaded', init);

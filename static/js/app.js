/**
 * app.js -- Frontend logic for AI Music Generation
 * Handles: generation control, audio playback, piano roll visualization,
 *          particle background, animated waveform
 */

// =========================================================================
// Initialization
// =========================================================================

document.addEventListener('DOMContentLoaded', () => {
    initParticles();
    initWaveform();
    initStyleCards();
    initSliders();
    initGenerateButton();
    initTrackPlayback();
});


// =========================================================================
// Particle Background
// =========================================================================

function initParticles() {
    const canvas = document.getElementById('particles-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    let particles = [];
    const PARTICLE_COUNT = 60;
    const COLORS = ['#818cf8', '#c084fc', '#f472b6', '#60a5fa', '#34d399'];

    function resize() {
        canvas.width = window.innerWidth;
        canvas.height = window.innerHeight;
    }
    resize();
    window.addEventListener('resize', resize);

    // Create particles
    for (let i = 0; i < PARTICLE_COUNT; i++) {
        particles.push({
            x: Math.random() * canvas.width,
            y: Math.random() * canvas.height,
            size: Math.random() * 2 + 0.5,
            speedX: (Math.random() - 0.5) * 0.3,
            speedY: (Math.random() - 0.5) * 0.3,
            color: COLORS[Math.floor(Math.random() * COLORS.length)],
            opacity: Math.random() * 0.5 + 0.1,
        });
    }

    function animate() {
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        particles.forEach(p => {
            p.x += p.speedX;
            p.y += p.speedY;

            // Wrap around
            if (p.x < 0) p.x = canvas.width;
            if (p.x > canvas.width) p.x = 0;
            if (p.y < 0) p.y = canvas.height;
            if (p.y > canvas.height) p.y = 0;

            ctx.beginPath();
            ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
            ctx.fillStyle = p.color;
            ctx.globalAlpha = p.opacity;
            ctx.fill();
        });

        // Draw connections
        ctx.globalAlpha = 0.05;
        ctx.strokeStyle = '#818cf8';
        ctx.lineWidth = 0.5;
        for (let i = 0; i < particles.length; i++) {
            for (let j = i + 1; j < particles.length; j++) {
                const dx = particles[i].x - particles[j].x;
                const dy = particles[i].y - particles[j].y;
                const dist = Math.sqrt(dx * dx + dy * dy);
                if (dist < 150) {
                    ctx.beginPath();
                    ctx.moveTo(particles[i].x, particles[i].y);
                    ctx.lineTo(particles[j].x, particles[j].y);
                    ctx.stroke();
                }
            }
        }

        ctx.globalAlpha = 1;
        requestAnimationFrame(animate);
    }

    animate();
}


// =========================================================================
// Hero Waveform Animation
// =========================================================================

function initWaveform() {
    const canvas = document.getElementById('waveform-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    const width = canvas.width;
    const height = canvas.height;
    let time = 0;

    function draw() {
        ctx.clearRect(0, 0, width, height);

        // Draw multiple layered waves
        const waves = [
            { amp: 25, freq: 0.015, speed: 0.02, color: 'rgba(129, 140, 248, 0.4)', width: 2 },
            { amp: 18, freq: 0.025, speed: 0.03, color: 'rgba(192, 132, 252, 0.3)', width: 1.5 },
            { amp: 12, freq: 0.04, speed: 0.015, color: 'rgba(244, 114, 182, 0.2)', width: 1 },
        ];

        waves.forEach(wave => {
            ctx.beginPath();
            ctx.strokeStyle = wave.color;
            ctx.lineWidth = wave.width;

            for (let x = 0; x < width; x++) {
                const y = height / 2 +
                    Math.sin(x * wave.freq + time * wave.speed) * wave.amp +
                    Math.sin(x * wave.freq * 2.5 + time * wave.speed * 1.3) * (wave.amp * 0.3);
                if (x === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.stroke();
        });

        // Draw bar-style visualization in center
        const barCount = 40;
        const barWidth = 4;
        const barGap = (width * 0.6) / barCount;
        const startX = width * 0.2;

        for (let i = 0; i < barCount; i++) {
            const barHeight = Math.abs(Math.sin(i * 0.3 + time * 0.04)) * 35 + 5;
            const x = startX + i * barGap;

            const gradient = ctx.createLinearGradient(x, height/2 - barHeight, x, height/2 + barHeight);
            gradient.addColorStop(0, 'rgba(129, 140, 248, 0.6)');
            gradient.addColorStop(0.5, 'rgba(192, 132, 252, 0.4)');
            gradient.addColorStop(1, 'rgba(129, 140, 248, 0.1)');

            ctx.fillStyle = gradient;
            ctx.fillRect(x, height/2 - barHeight/2, barWidth, barHeight);
        }

        time++;
        requestAnimationFrame(draw);
    }

    draw();
}


// =========================================================================
// Style Card Selection
// =========================================================================

function initStyleCards() {
    const cards = document.querySelectorAll('.style-card');
    const tempSlider = document.getElementById('temperature');
    const tempValue = document.getElementById('temp-value');
    const notesSlider = document.getElementById('num-notes');
    const notesValue = document.getElementById('notes-value');

    cards.forEach(card => {
        card.addEventListener('click', () => {
            // Remove active from all
            cards.forEach(c => c.classList.remove('active'));
            card.classList.add('active');

            // Update sliders to match preset
            const temp = parseFloat(card.dataset.temp);
            const notes = parseInt(card.dataset.notes);

            if (tempSlider) {
                tempSlider.value = temp;
                tempValue.textContent = temp.toFixed(2);
            }
            if (notesSlider) {
                notesSlider.value = notes;
                notesValue.textContent = notes;
            }
        });
    });
}


// =========================================================================
// Slider Controls
// =========================================================================

function initSliders() {
    const tempSlider = document.getElementById('temperature');
    const tempValue = document.getElementById('temp-value');
    const notesSlider = document.getElementById('num-notes');
    const notesValue = document.getElementById('notes-value');

    if (tempSlider && tempValue) {
        tempSlider.addEventListener('input', () => {
            tempValue.textContent = parseFloat(tempSlider.value).toFixed(2);
        });
    }

    if (notesSlider && notesValue) {
        notesSlider.addEventListener('input', () => {
            notesValue.textContent = parseInt(notesSlider.value);
        });
    }
}


// =========================================================================
// Music Generation
// =========================================================================

function initGenerateButton() {
    const btn = document.getElementById('generate-btn');
    if (!btn) return;

    btn.addEventListener('click', async () => {
        if (btn.disabled) return;

        const temperature = parseFloat(document.getElementById('temperature').value);
        const numNotes = parseInt(document.getElementById('num-notes').value);

        btn.disabled = true;
        btn.querySelector('.btn-text').textContent = 'Generating...';

        const progressContainer = document.getElementById('progress-container');
        const progressText = document.getElementById('progress-text');
        progressContainer.classList.remove('hidden');

        try {
            // Start generation
            const response = await fetch('/api/generate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ temperature, num_notes: numNotes }),
            });

            if (!response.ok) {
                const data = await response.json();
                throw new Error(data.error || 'Generation failed');
            }

            // Poll for status
            let status = { running: true };
            while (status.running) {
                await sleep(1000);
                const statusRes = await fetch('/api/status');
                status = await statusRes.json();
                progressText.textContent = status.progress || 'Processing...';
            }

            if (status.error) {
                throw new Error(status.error);
            }

            // Success! Show player and refresh tracks
            if (status.result) {
                showPlayer(status.result);
                refreshTracks();
            }

            progressText.textContent = 'Composition complete!';
            setTimeout(() => progressContainer.classList.add('hidden'), 3000);

        } catch (err) {
            progressText.textContent = 'Error: ' + err.message;
            progressText.style.color = '#f87171';
        } finally {
            btn.disabled = false;
            btn.querySelector('.btn-text').textContent = 'Generate Music';
        }
    });
}


// =========================================================================
// Audio Player
// =========================================================================

let playheadAnimFrame = null;

async function showPlayer(result) {
    const section = document.getElementById('player-section');
    const audio = document.getElementById('midi-player');
    const trackName = document.getElementById('player-track-name');
    const meta = document.getElementById('player-meta');
    const downloadMidi = document.getElementById('download-midi-btn');
    const downloadWav = document.getElementById('download-wav-btn');

    section.style.display = 'block';

    const playUrl = `/api/play/${result.filename}`;

    if (audio) {
        audio.src = playUrl;
    }
    
    trackName.textContent = result.filename;
    meta.textContent = 'Loading visualization...';

    if (downloadMidi) {
        downloadMidi.href = `/api/download/${result.filename}`;
    }

    if (downloadWav && result.wav_path) {
        downloadWav.style.display = 'inline-flex';
        downloadWav.href = `/api/download/${result.filename.replace('.mid', '.wav')}`;
    }

    section.scrollIntoView({ behavior: 'smooth', block: 'center' });
    
    // Unhide container immediately
    const container = document.getElementById('piano-roll-container');
    const placeholder = document.getElementById('piano-roll-placeholder');
    if (placeholder) placeholder.style.display = 'none';
    if (container) container.style.display = 'block';

    try {
        // Wait for midi-player to parse the sequence
        const onPlayerLoad = () => {
            if (audio.noteSequence) {
                drawPianoRoll(audio.noteSequence);
                meta.textContent = 'Ready to play';
            } else {
                meta.textContent = 'Ready to play (no viz data)';
            }
            audio.removeEventListener('load', onPlayerLoad);
        };
        audio.addEventListener('load', onPlayerLoad);

        // Fallback if it's already loaded or fails to trigger load
        setTimeout(() => {
            if (audio.noteSequence && document.getElementById('piano-roll-canvas').width === 1200) {
                drawPianoRoll(audio.noteSequence);
                meta.textContent = 'Ready to play';
            }
        }, 1000);
        
    } catch (e) {
        console.error("Failed to setup visualization", e);
        meta.textContent = 'Ready to play (viz disabled)';
    }
}


function initTrackPlayback() {
    document.querySelectorAll('.play-track-btn').forEach(btn => {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const trackItem = btn.closest('.track-item');
            const midiUrl = trackItem.dataset.midi;
            const wavUrl = trackItem.dataset.wav;
            const name = trackItem.dataset.name;

            showPlayer({
                filename: name,
                wav_path: wavUrl || null,
            });
        });
    });

    // Also make entire track item clickable
    document.querySelectorAll('.track-item').forEach(item => {
        item.addEventListener('click', () => {
            const name = item.dataset.name;
            const wavUrl = item.dataset.wav;

            showPlayer({
                filename: name,
                wav_path: wavUrl || null,
            });
        });
    });
}


// =========================================================================
// Piano Roll Visualization
// =========================================================================

function drawPianoRoll(midiData) {
    const canvas = document.getElementById('piano-roll-canvas');
    if (!canvas || !midiData || !midiData.notes) return;

    if (playheadAnimFrame) {
        cancelAnimationFrame(playheadAnimFrame);
    }

    const ctx = canvas.getContext('2d');
    const notes = midiData.notes;
    
    // Calculate bounds once
    const maxTime = Math.max(...notes.map(n => n.endTime)) || midiData.totalTime || 1;
    const minPitch = Math.min(...notes.map(n => n.pitch)) - 2;
    const maxPitch = Math.max(...notes.map(n => n.pitch)) + 2;
    const pitchRange = maxPitch - minPitch || 1;

    function render() {
        const width = canvas.width;
        const height = canvas.height;
        ctx.clearRect(0, 0, width, height);

        const player = document.getElementById('midi-player');
        let currentTime = 0;
        if (player && player.duration > 0) {
             currentTime = player.currentTime;
        }

        notes.forEach((note) => {
            const x = (note.startTime / maxTime) * width;
            const w = Math.max(2, ((note.endTime - note.startTime) / maxTime) * width);
            const y = height - ((note.pitch - minPitch) / pitchRange) * (height - 20) - 10;
            const h = Math.max(3, (height - 20) / pitchRange);

            const isActive = currentTime >= note.startTime && currentTime <= note.endTime;
            const isPast = currentTime > note.endTime;

            if (isActive) {
                // Bright, glowing active note (Pink)
                ctx.fillStyle = '#f472b6';
                ctx.shadowColor = '#f472b6';
                ctx.shadowBlur = 12;
                ctx.globalAlpha = 1.0;
            } else if (isPast) {
                // Dimmed past note
                ctx.fillStyle = '#4b4f63';
                ctx.shadowBlur = 0;
                ctx.globalAlpha = 0.5;
            } else {
                // Future note - sleek indigo
                ctx.fillStyle = '#818cf8'; 
                ctx.shadowBlur = 0;
                ctx.globalAlpha = 0.7;
            }

            ctx.beginPath();
            ctx.roundRect(x, y - h/2, w, h, 2);
            ctx.fill();
            
            // Inner core for active notes
            if (isActive) {
                ctx.fillStyle = '#ffffff';
                ctx.shadowBlur = 0;
                ctx.globalAlpha = 0.9;
                ctx.beginPath();
                ctx.roundRect(x + 1, y - (h/2) + 1, Math.max(1, w - 2), Math.max(1, h - 2), 1);
                ctx.fill();
            }
        });

        // Reset shadow
        ctx.shadowBlur = 0;
        ctx.globalAlpha = 1.0;

        // Draw a very subtle, high-tech current time indicator
        if (player && player.duration > 0) {
             const progressX = (currentTime / maxTime) * width;
             
             // Sleek subtle line instead of a jarring white block
             ctx.strokeStyle = 'rgba(244, 114, 182, 0.6)';
             ctx.lineWidth = 1.5;
             ctx.beginPath();
             ctx.moveTo(progressX, 0);
             ctx.lineTo(progressX, height);
             ctx.stroke();
             
             // Soft gradient overlay on past notes
             ctx.fillStyle = 'rgba(18, 19, 28, 0.4)';
             ctx.fillRect(0, 0, progressX, height);
        }

        playheadAnimFrame = requestAnimationFrame(render);
    }
    
    render();
}


// =========================================================================
// Track List Refresh
// =========================================================================

async function refreshTracks() {
    try {
        const res = await fetch('/api/tracks');
        const tracks = await res.json();

        const trackList = document.getElementById('tracks-list');
        const trackCount = document.getElementById('track-count');

        if (trackList && tracks.length > 0) {
            trackCount.textContent = tracks.length;

            trackList.innerHTML = tracks.map(track => `
                <div class="track-item" data-midi="${track.midi_url}" data-wav="${track.wav_url || ''}" data-name="${track.name}">
                    <div class="track-icon">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                            <circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="1.5"/>
                            <polygon points="10,8 16,12 10,16" fill="currentColor"/>
                        </svg>
                    </div>
                    <div class="track-info">
                        <span class="track-name">${track.name}</span>
                        <span class="track-meta">${track.duration} | ${track.notes} notes | ${track.size_kb} KB</span>
                    </div>
                    <div class="track-date">${track.created}</div>
                    <div class="track-actions">
                        <button class="btn btn-xs btn-ghost play-track-btn" title="Play">
                            <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
                                <polygon points="4,2 14,8 4,14" fill="currentColor"/>
                            </svg>
                        </button>
                        <a href="${track.download_url}" class="btn btn-xs btn-ghost" title="Download" download>
                            <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
                                <path d="M8 2v8M4 7l4 4 4-4M2 13h12" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
                            </svg>
                        </a>
                    </div>
                </div>
            `).join('');

            // Re-bind event listeners
            initTrackPlayback();
        }

        // Draw piano roll for latest track
        drawPianoRoll(null);

    } catch (err) {
        console.error('Failed to refresh tracks:', err);
    }
}


// =========================================================================
// Utilities
// =========================================================================

function sleep(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

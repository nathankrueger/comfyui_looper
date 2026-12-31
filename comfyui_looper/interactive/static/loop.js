// The page shown while a run is active: view and scrub images, pause, reroll, change settings, export.
//
// "Image N" is what the user sees and is made by iteration N-1. Image 0 is the starting image,
// which only exists if the run was given one.

const POLL_MS = 1500;

let viewIndex = 0;          // image on screen
let latestIndex = 0;        // newest image that exists
let minIndex = 0;           // 0 or 1, see above
let totalImages = 0;
let following = true;       // show new images as they arrive
let loopStatus = '';
let scenes = [];            // [{start, length, title, goal}]
let loadingIndex = null;
let settings = null;        // settings of the image on screen
let morph = null;           // {step, length} if it is on the way from one scene to the next
let overrides = { frames: {}, scenes: {} };     // iteration the change was made at -> field names
let events = [];            // what has happened in this run, oldest first
let generation = 0;         // changes when images are remade, so stale thumbnails are not reused
let marks = [];             // [{image, kind, text}], the small marks under the timeline
let playing = null;         // set during playback, to a new object each time
let watcher = null;         // the supervisor: what it is doing, its options and its scores. Null if there is none.

const sceneAt = image => scenes.findLastIndex(s => image >= s.start);

// ---------------------------------------------------------------- Status

function formatDuration(secs) {
    const h = Math.floor(secs / 3600), m = Math.floor(secs % 3600 / 60), s = Math.floor(secs % 60);
    return h ? `${h}h ${m}m` : m ? `${m}m ${s}s` : `${s}s`;
}

function describeProgress(status, progress) {
    const parts = [`${latestIndex} of ${totalImages} images`];
    if (status === 'running' && progress.avg_secs != null) {
        const end = new Date(Date.now() + progress.eta_secs * 1000);
        parts.push(`${progress.avg_secs}s each`, `${formatDuration(progress.eta_secs)} left`,
            `done at ${end.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })}`);
    } else if (status !== 'paused' && progress.elapsed_secs != null) {
        parts.push(`took ${formatDuration(progress.elapsed_secs)}`);
    }
    return parts.join(' \u00b7 ');
}

async function poll() {
    let data, progress;
    try {
        let sceneData;
        [data, progress, sceneData] = await Promise.all([api('/api/status'), api('/api/progress'), api('/api/scenes')]);
        scenes = sceneData.scenes;
    } catch (e) {
        showNotice('Lost contact with the looper. Trying again.', false);
        return;
    }
    loopStatus = data.status;
    totalImages = data.total_iterations;
    minIndex = data.has_input_image ? 0 : 1;
    if (data.latest_image_index < latestIndex) generation++;
    latestIndex = data.latest_image_index;

    $('status').className = 'status ' + loopStatus;
    $('status-text').textContent = loopStatus[0].toUpperCase() + loopStatus.slice(1);
    $('json-name').textContent = data.json_name || '';
    $('stats').textContent = describeProgress(loopStatus, progress);
    document.title = `${latestIndex}/${totalImages} ${loopStatus} \u2013 Looper`;
    showNotice(data.error || data.warning, !!data.error || loopStatus === 'paused');
    watcher = data.supervisor || null;
    drawWatcher();

    if (viewIndex > latestIndex) following = true;     // a reroll deleted the image on screen
    if (following && viewIndex !== latestIndex) show(latestIndex);
    else if ($('image-wrapper').hidden && latestIndex >= minIndex) show(viewIndex || latestIndex);
    else refresh();
    if (data.event_count !== events.length) await loadHistory();
}

function showNotice(text, isError) {
    $('notice').hidden = !text;
    $('notice').className = 'notice' + (isError ? ' error' : '');
    $('notice').textContent = text || '';
}

// ---------------------------------------------------------------- Picture

function show(image) {
    playing = null;
    viewIndex = Math.max(minIndex, Math.min(image, latestIndex));
    following = viewIndex === latestIndex;
    loadImage();
    loadSettings();
    refresh();
}

function loadImage(force = false) {
    const index = viewIndex;
    if (!force && loadingIndex === index) return;       // already on its way over a slow connection
    if (index < minIndex || index > latestIndex) return;
    loadingIndex = index;
    const img = $('main-image');
    img.onload = () => {
        loadingIndex = null;
        $('image-wrapper').hidden = false;
        $('no-image').hidden = true;
        takeAccentFrom(img);
    };
    img.onerror = () => { loadingIndex = null; $('image-wrapper').hidden = true; $('no-image').hidden = false; };
    img.alt = `Image ${index}`;
    img.src = `/api/image/${index}?quality=${$('quality-select').value}&t=${Date.now()}`;
}

// Use the picture's most common vivid hue for the accent color.
const sampler = el('canvas', { width: 24, height: 24 }).getContext('2d', { willReadFrequently: true });
function takeAccentFrom(img) {
    sampler.drawImage(img, 0, 0, 24, 24);
    const pixels = sampler.getImageData(0, 0, 24, 24).data;
    const bins = new Array(24).fill(0);
    for (let i = 0; i < pixels.length; i += 4) {
        const [r, g, b] = [pixels[i] / 255, pixels[i + 1] / 255, pixels[i + 2] / 255];
        // OKLab, so the hue means the same thing here as in the CSS oklch() that uses it
        const lin = [r, g, b].map(c => c > 0.04045 ? ((c + 0.055) / 1.055) ** 2.4 : c / 12.92);
        const l = Math.cbrt(0.4122 * lin[0] + 0.5363 * lin[1] + 0.0515 * lin[2]);
        const m = Math.cbrt(0.2119 * lin[0] + 0.6807 * lin[1] + 0.1074 * lin[2]);
        const s = Math.cbrt(0.0883 * lin[0] + 0.2817 * lin[1] + 0.6300 * lin[2]);
        const a = 1.9780 * l - 2.4286 * m + 0.4506 * s, bb = 0.0259 * l + 0.7828 * m - 0.8087 * s;
        bins[Math.floor((Math.atan2(bb, a) / (2 * Math.PI) + 1) % 1 * 24)] += Math.hypot(a, bb);
    }
    const best = bins.indexOf(Math.max(...bins));
    if (bins[best] > 2) document.documentElement.style.setProperty('--hue', best * 15 + 7.5);
}

// ---------------------------------------------------------------- Everything that follows the position

function refresh() {
    const input = $('frame-input');
    if (document.activeElement !== input) input.value = viewIndex;
    $('frame-total').textContent = latestIndex;

    const index = sceneAt(viewIndex), scene = scenes[index];
    $('scene-pos').replaceChildren(...(scene ? [
        `Scene ${index + 1}: `, el('b', { title: scene.title }, scene.title || 'untitled'),
        ` \u00b7 ${viewIndex - scene.start + 1} of ${scene.length}`,
    ] : viewIndex === 0 && latestIndex > 0 ? ['Starting image'] : []));

    $('btn-back').disabled = viewIndex <= minIndex;
    $('btn-forward').disabled = viewIndex >= latestIndex;
    $('btn-scene-back').disabled = previousScene() == null;
    $('btn-scene-forward').disabled = nextScene() == null;
    $('btn-sync').disabled = following;
    $('btn-play').disabled = latestIndex <= minIndex;
    $('btn-play').textContent = playing ? '\u25a0 Playing' : '\u25b6\ufe0e Play';

    const paused = loopStatus === 'paused', stopped = loopStatus === 'stopped';
    $('btn-restart').disabled = viewIndex < 1 || stopped;
    $('btn-resume').hidden = !paused;
    $('btn-pause').hidden = paused;
    $('btn-pause').disabled = loopStatus !== 'running';
    $('override-frame-label').textContent = viewIndex;
    for (const id of ['btn-override-apply', 'btn-override-reroll']) $(id).disabled = viewIndex < 1 || stopped;

    drawTimeline();
}

const previousScene = () => scenes.findLast(s => s.start < viewIndex && s.start >= minIndex)?.start;
const nextScene = () => scenes.find(s => s.start > viewIndex && s.start <= latestIndex)?.start;

// ---------------------------------------------------------------- Timeline

const percent = image => `${100 * (image - 1) / totalImages}%`;   // left edge of an image

function drawTimeline() {
    const box = $('timeline-scenes');
    if (box.children.length !== scenes.length) {
        box.replaceChildren(...scenes.map((s, i) => el('div', { style: `flex-grow:${s.length}` }, String(i + 1), el('b', {}, ' ' + s.title))));
    }
    const current = sceneAt(viewIndex);
    scenes.forEach((scene, i) => {
        const made = Math.max(0, Math.min(1, (latestIndex - scene.start + 1) / scene.length));
        box.children[i].style.setProperty('--made', made * 100 + '%');
        box.children[i].classList.toggle('current', i === current);
        box.children[i].classList.toggle('changed', Object.keys(overrides.scenes).some(n => sceneAt(Number(n) + 1) === i));
    });
    if (totalImages) {
        $('playhead').style.left = percent(Math.max(1, viewIndex) + 0.5);
        const by = e => e.by && e.by !== 'person' ? ` by the ${AI_NAME}` : '';
        drawScores();
        marks = [
            ...events.filter(e => e.event === 'restart').map(e => ({ image: e.image, kind: 'restart', text: `rerolled from here${by(e)}` })),
            ...events.filter(e => e.event === 'problem' && e.image).map(e => ({ image: e.image, kind: 'problem', text: 'had a problem' })),
            ...Object.keys(overrides.frames).map(i => ({ image: Number(i) + 1, kind: 'changed', text: 'settings changed' })),
        ];
        $('timeline-marks').replaceChildren(...marks.map(m => el('span', { className: m.kind, style: `left:${percent(m.image)}` })));
    }
    const timeline = $('timeline');
    timeline.setAttribute('aria-valuemax', latestIndex);
    timeline.setAttribute('aria-valuenow', viewIndex);
}

const LOW_SCORE = 4;            // at or below this, the scene has lost its goal

// The goal scores as a line for each scene, since each has a goal of its own.
function drawScores() {
    const scores = watcher?.scores || [];
    // There from the start, so that the first score does not move the picture
    $('timeline-scores').hidden = !watcher?.on && !scores.length;
    // The caption is on the right, where the scores of later images will go
    $('timeline-scores').querySelector('.caption').hidden = latestIndex > 0.7 * totalImages;
    const x = s => s.image - 0.5, y = s => 10 - s.goal;
    const lines = scenes.map(scene => scores.filter(s => s.image >= scene.start && s.image < scene.start + scene.length));
    const svg = $('timeline-scores').querySelector('svg');
    svg.setAttribute('viewBox', `0 0 ${totalImages} 10`);
    svg.replaceChildren(...lines.filter(line => line.length > 1).map(line => {
        const polyline = document.createElementNS('http://www.w3.org/2000/svg', 'polyline');
        polyline.setAttribute('points', line.map(s => `${x(s)},${y(s)}`).join(' '));
        return polyline;
    }));
    $('timeline-scores').querySelector('.points').replaceChildren(...scores.map(s => el('span', {
        className: s.goal <= LOW_SCORE ? 'low' : '', style: `left:${100 * x(s) / totalImages}%;top:${10 * y(s)}%`,
    })));
}

// The score being pointed at, if the pointer is above the scenes.
function scoreUnder(event) {
    const box = $('timeline').getBoundingClientRect(), x = event.clientX - box.left;
    if (!watcher?.scores.length || event.clientY > $('timeline-scenes').getBoundingClientRect().top) return null;
    const distance = s => Math.abs((s.image - 0.5) / totalImages * box.width - x);
    const nearest = watcher.scores.reduce((best, s) => distance(s) < distance(best) ? s : best);
    return distance(nearest) < 14 ? nearest : null;
}

function imageUnder(event) {
    const box = $('timeline').getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (event.clientX - box.left) / box.width));
    return Math.max(1, Math.ceil(x * totalImages));
}

// The mark being pointed at, if the pointer is on the strip below the scenes.
function markUnder(event) {
    const box = $('timeline').getBoundingClientRect(), x = event.clientX - box.left;
    if (event.clientY < $('timeline-scenes').getBoundingClientRect().bottom - 3) return null;
    const distance = m => Math.abs((m.image - 0.5) / totalImages * box.width - x);
    const nearest = marks.reduce((best, m) => !best || distance(m) < distance(best) ? m : best, null);
    return nearest && distance(nearest) < 9 ? nearest : null;
}

function setupTimeline() {
    const timeline = $('timeline'), peek = $('peek');
    let peekTimer;
    timeline.addEventListener('pointerdown', e => {
        timeline.setPointerCapture(e.pointerId);
        show((scoreUnder(e) || markUnder(e))?.image ?? imageUnder(e));
    });
    timeline.addEventListener('pointermove', e => {
        const mark = e.buttons ? null : markUnder(e), score = e.buttons ? null : scoreUnder(e);
        const image = (score || mark)?.image ?? imageUnder(e), scene = scenes[sceneAt(image)];
        if (e.buttons) show(image);
        if (e.pointerType === 'touch') return;
        const width = timeline.clientWidth, x = e.clientX - timeline.getBoundingClientRect().left;
        peek.hidden = false;
        peek.style.left = Math.max(84, Math.min(width - 84, x)) + 'px';
        peek.lastChild.textContent = score ? `Image ${image}: ${describeScore(score)}` : image > latestIndex
            ? `${scene?.title || ''} (image ${image}, not made yet)`
            : [`Image ${image}`, ...new Set(marks.filter(m => mark && m.image === image).map(m => m.text))].join(', ');
        clearTimeout(peekTimer);
        if (image > latestIndex) peek.firstChild.hidden = true;
        else peekTimer = setTimeout(() => {
            peek.firstChild.hidden = false;
            peek.firstChild.src = `/api/image/${image}?width=320&g=${generation}`;
        }, 40);
    });
    timeline.addEventListener('pointerleave', () => { clearTimeout(peekTimer); peek.hidden = true; });
}

// ---------------------------------------------------------------- The supervisor

// A single picture has no health, and only a rehearsal scores beauty
const describeScore = s => ['goal', 'health', 'beauty'].filter(name => s[name] != null).map(name => `${name} ${s[name]}`).join(', ');

const WATCHER_DOES = {
    off: () => 'is off',
    watching: () => 'is watching',
    judging: d => `is looking at ${d}`,
    correcting: d => `is correcting. ${d}`,
    standing_by: () => 'is standing by, because the run was changed by hand',
    waiting: () => 'could not fix this scene and is waiting for you',
    unavailable: d => `can't look right now: ${d}`,
};

function drawWatcher() {
    const tab = document.querySelector('[data-tab=watcher]');
    $('watcher').hidden = tab.hidden = !watcher;
    if (!watcher) return;
    const { status, detail, scores, on, rehearsal } = watcher, last = scores.at(-1);
    const over = on && (loopStatus === 'completed' || loopStatus === 'stopped');
    $('watcher').className = over ? 'off' : status;
    $('watcher-text').replaceChildren(
        el('b', {}, `${AI_NAME} ${over ? 'is done' : WATCHER_DOES[status](detail)}`),
        last ? ` \u00b7 Image ${last.image}: ${describeScore(last)}. ${last.sees}` : '');
    $('watcher-text').title = $('watcher-text').textContent;
    $('btn-watcher').textContent = !on ? 'Turn on' : status === 'standing_by' ? 'Hand back' : 'Turn off';
    $('btn-watcher').hidden = over;
    tab.textContent = AI_NAME;

    const model = watcher.name[0].toUpperCase() + watcher.name.slice(1);
    $('watcher-about').textContent = (rehearsal
        ? `This is a rehearsal: every scene is played in short. The ${AI_NAME} approves the picture that a scene grows out of, plays the scene, changes what is weak and keeps the best try. The result is saved as a new workflow for the long run. `
        : `The ${AI_NAME} judges the picture each scene grows out of${watcher.first_look ? '' : ' (turned off below)'}, then looks at the newest images and scores how well they show the goal of their scene. When a scene falls apart, it goes back to the last good image, changes something and tries again. `)
        + `If you change a setting or reroll, it stands by until you hand the run back. It sees through the ${model} model.`;
    for (const option of ['every', 'then', 'first-look']) {     // a rehearsal looks at fixed points, always at the first picture, and always goes on
        const field = $('watcher-' + option);
        (field.closest('.unit') || field).hidden = document.querySelector(`label[for=watcher-${option}]`).hidden = !!rehearsal;
    }
    $('btn-watcher-save').textContent = !on ? `Turn the ${AI_NAME} on` : status === 'standing_by' ? `Hand back to the ${AI_NAME}` : 'Save';
    $('btn-watcher-save').disabled = over;
    if (!$('watcher-form').contains(document.activeElement)) {
        for (const option of ['every', 'tries', 'then']) $('watcher-' + option).value = watcher[option];
        $('watcher-first-look').checked = watcher.first_look;
    }
    $('checks').replaceChildren(...scores.toReversed().map(s => el('li', {},
        el('button', { className: 'link', onclick: () => show(s.image) }, `Image ${s.image}`),
        el('span', { className: s.goal <= LOW_SCORE ? 'low' : '' }, ` ${describeScore(s)}`),
        el('div', { className: 'detail' }, s.sees))));
    if (!scores.length) $('checks').replaceChildren(el('li', { className: 'detail' }, 'None yet.'));
}

async function commandWatcher(body) {
    setMessage($('watcher-message'), '');
    try {
        await post('/api/supervisor', body);
    } catch (e) {
        openTab('watcher');
        setMessage($('watcher-message'), e.message);
        return;
    }
    document.activeElement?.blur();
    await poll();
}

function setupWatcher() {
    $('btn-watcher').onclick = () => commandWatcher({ on: !watcher.on || watcher.status === 'standing_by' });
    $('watcher-text').onclick = () => openTab('watcher');
    $('watcher-form').onsubmit = e => {
        e.preventDefault();
        commandWatcher({
            on: true, every: Number($('watcher-every').value), tries: Number($('watcher-tries').value), then: $('watcher-then').value,
            first_look: $('watcher-first-look').checked,
        });
    };
}

// ---------------------------------------------------------------- Playback

const FRAMES_AHEAD = 16;        // loaded before they are needed, to ride out a slow connection

// Play from the image on screen, or from the start if that is the newest one. Playback waits for
// a late image instead of skipping it, and ends at the newest image, which the page then follows.
async function play() {
    const session = playing = {};
    const width = Math.ceil($('image-wrapper').clientWidth * devicePixelRatio);
    const frames = new Map();   // image number -> promise of a picture that is ready to be shown
    const load = image => {
        if (!frames.has(image)) {
            const picture = el('img', { id: 'main-image', alt: `Image ${image}`, src: `/api/image/${image}?width=${width}&g=${generation}` });
            frames.set(image, picture.decode().then(() => picture, () => null));
        }
        return frames.get(image);
    };
    following = false;
    let due = performance.now();
    for (let image = viewIndex >= latestIndex ? minIndex : viewIndex; image <= latestIndex; image++) {
        for (let next = image; next <= Math.min(latestIndex, image + FRAMES_AHEAD); next++) load(next);
        const picture = await load(image);
        frames.delete(image);
        await new Promise(r => setTimeout(r, due - performance.now()));
        if (playing !== session) return;
        due = Math.max(due, performance.now() - 50) + 1000 / Number($('play-speed').value);
        if (picture) $('main-image').replaceWith(picture);
        viewIndex = image;
        refresh();
    }
    show(viewIndex);
}

const togglePlay = () => playing ? show(viewIndex) : play();

// ---------------------------------------------------------------- Transport

// Run an action now, then repeatedly and faster for as long as the button or key is held.
function holdToRepeat(action) {
    let timer;
    return {
        start() {
            clearTimeout(timer);
            action();
            const began = performance.now();
            const again = () => {
                action();
                const held = performance.now() - began;
                timer = setTimeout(again, held > 5000 ? 100 : held > 3000 ? 200 : 400);
            };
            timer = setTimeout(again, 700);
        },
        stop() { clearTimeout(timer); },
    };
}

function setupTransport() {
    const back = holdToRepeat(() => { if (viewIndex > minIndex) show(viewIndex - 1); });
    const forward = holdToRepeat(() => { if (viewIndex < latestIndex) show(viewIndex + 1); });
    for (const [button, hold] of [[$('btn-back'), back], [$('btn-forward'), forward]]) {
        button.addEventListener('pointerdown', hold.start);
        for (const type of ['pointerup', 'pointerleave', 'pointercancel']) button.addEventListener(type, hold.stop);
        // Enter and Space send a click with no pointer
        button.addEventListener('click', e => { if (e.detail === 0) { hold.start(); hold.stop(); } });
        button.addEventListener('contextmenu', e => e.preventDefault());
    }
    const keys = { ArrowLeft: back, ArrowRight: forward };
    document.addEventListener('keydown', e => {
        if (!(e.key in keys) || e.target.matches('input, textarea, select') || $('export-dialog').open) return;
        e.preventDefault();
        if (!e.repeat) keys[e.key].start();
    });
    document.addEventListener('keyup', e => keys[e.key]?.stop());
    document.addEventListener('keydown', e => {
        if (e.key !== ' ' || e.repeat || e.target.matches('input, textarea, select, button, summary, a') || $('export-dialog').open) return;
        e.preventDefault();
        if (!$('btn-play').disabled) togglePlay();
    });
    $('btn-play').onclick = togglePlay;
    window.addEventListener('blur', () => { back.stop(); forward.stop(); });

    $('btn-scene-back').onclick = () => show(previousScene());
    $('btn-scene-forward').onclick = () => show(nextScene());
    $('btn-sync').onclick = () => show(latestIndex);
    $('btn-pause').onclick = () => command('/api/pause');
    $('btn-resume').onclick = () => command('/api/resume');
    $('btn-restart').onclick = () => reroll(viewIndex);
    $('btn-stop').onclick = async () => {
        if (!confirm('Stop this run and go back to the workflow list?\n\nImages made so far are kept, and the run can be resumed.')) return;
        await command('/api/reset', {}, { timeout: 30000 });
        location.href = '/';
    };

    const input = $('frame-input');
    const typed = () => {
        const n = Number(input.value);
        const ok = input.value.trim() !== '' && Number.isInteger(n) && n >= minIndex && n <= latestIndex;
        input.classList.toggle('invalid', !ok);
        return ok ? n : null;
    };
    input.addEventListener('focus', () => input.select());
    input.addEventListener('input', typed);
    input.addEventListener('keydown', e => {
        if (e.key === 'Enter' && typed() != null) { show(typed()); input.blur(); }
        if (e.key === 'Escape') input.blur();
    });
    input.addEventListener('blur', () => { input.value = viewIndex; input.classList.remove('invalid'); });
}

async function command(url, body, options) {
    try {
        await post(url, body, options);
    } catch (e) {
        alert(e.message);
        return false;
    }
    await poll();
    return true;
}

const confirmReroll = image => image >= latestIndex ||
    confirm(`Reroll from image ${image}?\n\nImages ${image} to ${latestIndex} move to the run's "takes" folder and are made again with a new seed.`);

async function reroll(image) {
    if (!confirmReroll(image)) return;
    generation++;
    following = true;
    await command('/api/restart', { from_image_index: image });
}

// ---------------------------------------------------------------- History tab

async function loadHistory() {
    try {
        const [history, changes] = await Promise.all([api('/api/events'), api('/api/overrides')]);
        events = history.events;
        overrides = changes;
    } catch (e) { return; }                             // the next poll tries again
    drawHistory();
    drawOverrideList();
    drawTimeline();
}

const labelOf = name => FIELDS.find(f => f.name === name)?.label.toLowerCase() || name;

// "denoise 0.8, prompt". Values that are too long to show are left out.
function describeChanges(changes = {}) {
    return Object.entries(changes).map(([name, value]) => {
        const text = value === null ? 'off' : typeof value === 'object' ? '' : String(round(value));
        return labelOf(name) + (text && text.length <= 60 ? ' ' + text : '');
    }).join(', ');
}

function sceneChangeLabel(image) {
    const index = sceneAt(image);
    return `Scene ${index + 1}` + (scenes[index]?.start === image ? '' : ` from image ${image}`);
}

const EVENTS = {
    start: () => 'Started',
    reopen: e => `Continued from image ${e.image}`,
    pause: e => `Paused at image ${e.image}`,
    resume: () => 'Resumed',
    change: () => 'Changed',
    undo: e => `Took back the changes to ${e.scope === 'scene' ? sceneChangeLabel(e.image).toLowerCase() : `image ${e.image}`}`,
    undo_all: () => 'Took back every change',
    restart: e => `Rerolled from image ${e.image}`,
    problem: e => e.message,
    complete: () => 'Finished',
    stop: () => 'Stopped',
    supervise: e => e.on ? 'Supervision on' : 'Supervision off',
    check: e => `Image ${e.image}: ${describeScore(e)}`,
    settled: e => `Scene ${sceneAt(e.image) + 1} is ready: ${describeScore(e)}`,
    rehearsed: e => `Saved the tuned workflow as ${e.path.split('/').pop()}`,
    recovered: e => `Fixed after ${plural(e.tries, 'try').replace('trys', 'tries')}`,
    gave_up: () => 'Gave up on this scene',
    restore: e => `Brought back take ${e.restored}`,
    no_answer: e => `Could not look: ${e.message}`,
};

// Checks that found nothing wrong are on the timeline and would bury everything else here.
const isWorthListing = e => e.event !== 'check' || e.goal <= LOW_SCORE;

// The changes to a scene without its prompt, which gets a line of its own. Null if that was all.
function otherThanPrompt({ prompt, ...others } = {}) {
    return Object.keys(others).length ? others : null;
}

function drawHistory() {
    const today = new Date().toDateString();
    const when = time => {
        const date = new Date(time), clock = date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' });
        return date.toDateString() === today ? clock : `${date.toLocaleDateString([], { month: 'short', day: 'numeric' })}, ${clock}`;
    };
    $('history').replaceChildren(...events.filter(isWorthListing).toReversed().map(e => {
        const text = EVENTS[e.event]?.(e) ?? e.event;
        const who = e.by && e.by !== 'person' ? ` \u00b7 ${AI_NAME}` : '';
        return el('li', { className: e.event },
            el('div', { className: 'when' }, when(e.time) + who),
            e.image ? el('button', { className: 'link', onclick: () => show(e.image) }, text) : el('div', {}, text),
            ...[
                e.reason,
                e.event === 'check' && e.sees,
                e.set_scene?.prompt && `New prompt: ${e.set_scene.prompt}`,
                e.event === 'supervise' && e.on && `Every ${e.every} images, ${e.tries} tries, then ${e.then}${e.first_look === false ? ', first pictures not judged' : ''}`,
                e.set && `Image ${e.image}: ${describeChanges(e.set)}`,
                ...[otherThanPrompt(e.set_scene)].filter(Boolean).map(changes => `${sceneChangeLabel(e.image)}: ${describeChanges(changes)}`),
                e.take && `${plural(e.images, 'old image')} kept in takes/${String(e.take).padStart(3, '0')}`,
            ].filter(Boolean).map(line => el('div', { className: 'detail' }, line)));
    }));
}

// ---------------------------------------------------------------- Settings tab

async function loadSettings() {
    const index = viewIndex;
    let data = {};
    try { data = await api('/api/settings/' + index); } catch (e) { /* shown as unavailable below */ }
    if (index !== viewIndex) return;                    // moved on while waiting
    try { settings = JSON.parse(data.settings); } catch (e) { settings = null; }
    morph = data.morph;
    drawSettings();
    if (!$('tab-override').hidden) fillForm();
}

const round = v => typeof v === 'number' && !Number.isInteger(v) ? Number(v.toFixed(3)) : v;
const describeTransform = ({ name, ...params }) =>
    [name.replaceAll('_', ' '), Object.entries(params).map(([k, v]) => `${k.replaceAll('_', ' ')} ${round(v)}`).join(', ')];

function drawSettings() {
    const view = $('settings-view');
    $('settings-json').textContent = settings ? JSON.stringify(settings, null, 2) : '';
    $('settings-json').parentElement.hidden = !settings;
    if (!settings) {
        view.replaceChildren(el('div', { className: 'empty' }, viewIndex === 0 ? 'The starting image has no settings.' : 'No settings for this image.'));
        return;
    }
    const row = (label, value) => value == null || value === '' ? null : el('div', {}, el('dt', {}, label), el('dd', {}, value));
    const list = (label, items) => items?.length ? row(label, el('ul', {}, ...items.map(([name, detail]) =>
        el('li', {}, name + ' ', el('span', {}, detail))))) : null;
    const s = settings;
    const goal = scenes[sceneAt(viewIndex)]?.goal;
    view.replaceChildren(...[
        goal !== s.prompt && row('Goal', goal),         // without one of its own, a scene's goal is its prompt
        row('Prompt', s.prompt),
        row('Avoid', s.neg_prompt),
        morph && row('Morph', `${morph.step} of ${morph.length}, on the way ${morph.step < morph.length ? 'to' : 'in'} this scene`),
        el('div', { className: 'numbers' }, row('Denoise', round(s.denoise_amt)), row('Steps', s.denoise_steps), row('CFG', round(s.cfg)), s.hold ? row('Hold', round(s.hold)) : null),
        list('Transforms, in order', s.transforms?.filter(Boolean).map(describeTransform)),
        list('LoRAs', s.loras?.map(l => [l.lora_path.replace(/\.safetensors$/, ''), round(l.lora_strength)])),
        list('Concept shifts', s.con_deltas?.map(c => [`${c.pos}, not ${c.neg}`, round(c.strength)])),
        s.canny && row('Canny edges', `strength ${round(s.canny.strength)}, thresholds ${round(s.canny.low_thresh)} to ${round(s.canny.high_thresh)}`),
        row('Checkpoint', s.checkpoint),
        row('Seed', String(s.seed)),
    ].filter(Boolean));
}

function openTab(name) {
    document.querySelectorAll('.tabs button').forEach(t => t.setAttribute('aria-selected', t.dataset.tab === name));
    document.querySelectorAll('.tab-content').forEach(c => c.hidden = c.id !== 'tab-' + name);
    if (name === 'override') fillForm();
}

function setupTabs() {
    document.querySelectorAll('.tabs button').forEach(tab => tab.onclick = () => openTab(tab.dataset.tab));
}

// ---------------------------------------------------------------- Change tab

const FIELDS = [
    { name: 'prompt', label: 'Prompt', kind: 'text', rows: 4 },
    { name: 'neg_prompt', label: 'Avoid', kind: 'text', rows: 2 },
    { name: 'morph', label: 'Morph into this over (images)', kind: 'count', min: 0, max: 100, sceneOnly: true, hint: 'As for the whole run' },
    { name: 'denoise_amt', label: 'Denoise', kind: 'number', min: 0, max: 1, step: 0.01, example: '0.6 + 0.1*sin(0.2*n)' },
    { name: 'denoise_steps', label: 'Steps', kind: 'number', min: 1, max: 100, step: 1, example: '30 + n % 10' },
    { name: 'cfg', label: 'CFG', kind: 'number', min: 1, max: 30, step: 0.1, example: '7 + relu(2*sin(n))' },
    { name: 'hold', label: "Hold on to the scene's picture", kind: 'number', min: 0, max: 1, step: 0.01, example: '0.25' },
    { name: 'transforms', label: 'Transforms', kind: 'json', example: '[{"name": "zoom_in", "zoom_amt": 0.05}]' },
    { name: 'loras', label: 'LoRAs', kind: 'json', example: '[{"lora_path": "style.safetensors", "lora_strength": 0.7}]' },
    { name: 'canny', label: 'Canny edges', kind: 'json', example: '{"low_thresh": 0.1, "high_thresh": 0.5, "strength": 0.7}' },
    { name: 'con_deltas', label: 'Concept shifts', kind: 'json', example: '[{"pos": "...", "neg": "...", "strength": 1.0}]' },
    { name: 'checkpoint', label: 'Checkpoint', kind: 'line' },
    { name: 'seed', label: 'Seed', kind: 'seed' },
];
const edited = new Set();       // names of fields changed since the form was last filled

const isSceneMode = () => document.querySelector('input[name=override-mode]:checked').value === 'scene';

function markEdited(name, on = true) {
    if (on) edited.add(name); else edited.delete(name);
    $('field-' + name).classList.toggle('edited', on);
}

function buildForm() {
    $('override-fields').replaceChildren(...FIELDS.map(field => {
        const { name, kind } = field, id = 'ovr-' + name;
        const touch = () => markEdited(name);
        let control;
        if (kind === 'text' || kind === 'json') {
            control = el('textarea', { id, rows: field.rows || 1, className: kind === 'json' ? 'json' : '', spellcheck: kind === 'text' });
        } else if (kind === 'line') {
            control = el('input', { id, type: 'text', spellcheck: false });
        } else if (kind === 'count') {
            control = el('input', { id, type: 'number', min: field.min, max: field.max, step: 1 });
        } else if (kind === 'seed') {
            control = el('div', { className: 'pair' },
                el('input', { id, type: 'text', inputMode: 'numeric' }),
                el('button', { className: 'small', onclick() { $(id).value = Math.floor(Math.random() * Number.MAX_SAFE_INTEGER); touch(); } }, 'Random'));
        } else {
            const { min, max, step } = field;
            const slider = el('input', { type: 'range', id: id + '-slider', min, max, step, ariaLabel: field.label });
            const box = el('input', { type: 'number', id, min, max, step });
            slider.addEventListener('input', () => { box.value = slider.value; });
            box.addEventListener('input', () => { slider.value = box.value; });
            control = el('div', {}, el('div', { className: 'pair' }, slider, box), el('input', { type: 'text', id: id + '-expr', spellcheck: false }));
        }
        const node = el('div', { className: 'field', id: 'field-' + name }, el('label', { htmlFor: id }, field.label), control);
        node.addEventListener('input', touch);
        return node;
    }));
}

function fillField(field, value, sceneMode) {
    const input = $('ovr-' + field.name);
    if (field.sceneOnly) $('field-' + field.name).hidden = !sceneMode;
    const hint = value == null ? (field.hint || (sceneMode ? 'Same as the scene before' : 'Not set')) : '';
    if (field.kind === 'json') {
        input.value = value == null ? '' : JSON.stringify(value, null, 2);
        input.placeholder = hint && `${hint}. Example: ${field.example}`;
        input.rows = Math.min(10, Math.max(3, input.value.split('\n').length));
    } else if (field.kind === 'number') {
        const expr = $(input.id + '-expr');
        input.parentElement.hidden = sceneMode;
        expr.hidden = !sceneMode;
        if (sceneMode) {
            expr.value = value ?? '';
            expr.placeholder = hint && `${hint}. Example: ${field.example}`;
        } else {
            input.value = value == null ? '' : round(value);
            $(input.id + '-slider').value = value ?? field.min;
        }
    } else {
        input.value = value ?? '';
        input.placeholder = hint;
    }
}

// Fill in everything the user has not edited.
async function fillForm() {
    const sceneMode = isSceneMode(), index = viewIndex;
    let values = settings || {};
    if (sceneMode && index > 0) {
        try { values = (await api(`/api/settings/${index}/raw`)).raw_settings; } catch (e) { values = {}; }
        if (index !== viewIndex || sceneMode !== isSceneMode()) return;
    }
    for (const field of FIELDS) if (!edited.has(field.name)) fillField(field, values[field.name], sceneMode);
}

function clearEdits() {
    for (const name of [...edited]) markEdited(name, false);
    setMessage($('override-message'), '');
}

// Read the edited fields. Throws with a message naming the field that is wrong.
function readForm() {
    const result = {}, sceneMode = isSceneMode();
    for (const { name, label, kind, min, max, sceneOnly } of FIELDS) {
        if (!edited.has(name) || (sceneOnly && !sceneMode)) continue;
        const text = $('ovr-' + name + (kind === 'number' && sceneMode ? '-expr' : '')).value.trim();
        if (kind === 'json') {
            try { result[name] = text ? parseJson(text) : null; } catch (e) { throw new Error(`${label}: ${e.message}`); }
        } else if (kind === 'text' || kind === 'line') {
            result[name] = text;
        } else if (!text) {
            throw new Error(`${label} is empty.`);
        } else if (kind === 'number' && sceneMode && isNaN(text)) {
            result[name] = text;    // an expression
        } else {
            result[name] = Number(text);
            if (isNaN(result[name])) throw new Error(`${label} must be a number.`);
            if (result[name] < min || result[name] > max) throw new Error(`${label} must be from ${min} to ${max}.`);
            if (kind === 'seed' && !Number.isSafeInteger(result[name])) throw new Error(`Seed must be a whole number up to ${Number.MAX_SAFE_INTEGER}.`);
        }
    }
    return result;
}

async function saveChanges(thenReroll) {
    const message = $('override-message'), image = viewIndex, sceneMode = isSceneMode();
    try {
        const values = readForm();
        if (!Object.keys(values).length) throw new Error('Edit something first.');
        if (thenReroll && !confirmReroll(image)) return;
        if (thenReroll) {
            await post('/api/restart', { from_image_index: image, [sceneMode ? 'scene_overrides' : 'overrides']: values });
            generation++;
            following = true;
        } else {
            await post('/api/override/' + (sceneMode ? 'scene' : 'frame'), { iteration: image - 1, overrides: values });
        }
        clearEdits();
        setMessage(message, `Saved. ${thenReroll ? `Making images again from ${image}.` : `Reroll from image ${image} to see the difference.`}`, 'success');
        await Promise.all([poll(), loadHistory(), loadSettings()]);
    } catch (e) {
        setMessage(message, e.message);
    }
}

function drawOverrideList() {
    const entries = [
        ...Object.entries(overrides.scenes).map(([i, fields]) => ({ scope: 'scene', key: i, image: Number(i) + 1, label: sceneChangeLabel(Number(i) + 1), fields })),
        ...Object.entries(overrides.frames).map(([i, fields]) => ({ scope: 'frame', key: i, image: Number(i) + 1, label: `Image ${Number(i) + 1}`, fields })),
    ].sort((a, b) => a.image - b.image);
    $('override-list').hidden = !entries.length;
    $('override-list').querySelector('ul').replaceChildren(...entries.map(e => el('li', {},
        el('button', { className: 'link', onclick: () => show(e.image), disabled: e.image > latestIndex }, e.label),
        el('span', {}, e.fields.map(labelOf).join(', ')),
        el('button', { className: 'small quiet danger', onclick: () => removeChange(e), ariaLabel: `Remove changes to ${e.label}` }, 'Remove'))));
}

async function takeBack(action) {
    try {
        await action();
        setMessage($('override-message'), '');
    } catch (e) {
        setMessage($('override-message'), e.message);
    }
    await Promise.all([poll(), loadSettings()]);
}

function removeChange({ scope, key, label }) {
    if (confirm(`Remove the changes to ${label.toLowerCase()}?`)) takeBack(() => api(`/api/override/${scope}/${key}`, { method: 'DELETE' }));
}

function setupForm() {
    buildForm();
    document.querySelectorAll('input[name=override-mode]').forEach(radio => radio.onchange = () => { clearEdits(); fillForm(); });
    $('btn-override-clear').onclick = () => { clearEdits(); fillForm(); };
    $('btn-override-apply').onclick = () => saveChanges(false);
    $('btn-override-reroll').onclick = () => saveChanges(true);
    $('btn-override-reset').onclick = () => {
        if (confirm('Remove every change and go back to the original workflow?')) { clearEdits(); takeBack(() => post('/api/override/reset')); }
    };
}

// ---------------------------------------------------------------- Export

const PHASES = {
    extracting: 'Collecting images', loading: 'Loading images', converting: 'Converting colors',
    encoding: 'Encoding video', 'encoding audio': 'Encoding audio', writing: 'Writing the file', done: 'Finishing',
};
let exportAbort = null;         // set while an export or its download is under way

function drawExportForm() {
    const active = { mp4: $('export-format').value === 'mp4', bounce: $('export-bounce').checked };
    document.querySelectorAll('[data-when]').forEach(node => node.hidden = !active[node.dataset.when]);
    $('fps-hint').textContent = `(${(1000 / (Number($('export-frame-delay').value) || 125)).toFixed(1)} per second)`;
    $('btn-export-start').disabled = !!exportAbort || !$('export-filename').value.trim();
    $('btn-export-cancel').textContent = exportAbort ? 'Cancel export' : 'Close';
    $('export-progress').hidden = !exportAbort;
}

function showExportProgress(fraction, label) {
    $('export-bar').value = fraction * 100;
    $('export-label').textContent = `${Math.round(fraction * 100)}% \u00b7 ${label}`;
}

async function runExport() {
    const number = (id, fallback) => { const v = parseInt($(id).value, 10); return isNaN(v) ? fallback : v; };
    exportAbort = new AbortController();
    const { signal } = exportAbort;
    setMessage($('export-message'), '');
    showExportProgress(0, 'Starting');
    drawExportForm();
    try {
        await post('/api/export', {
            format: $('export-format').value,
            filename: $('export-filename').value.trim(),
            frame_delay: number('export-frame-delay', 125),
            max_dim: number('export-max-dim', 1024),
            v_bitrate: $('export-vbitrate').value.trim() || '12000k',
            bounce: $('export-bounce').checked,
            bounce_frame_skip: number('export-bounce-skip', 0),
            mp3_file: $('export-mp3').value.trim(),
            start_frame: number('export-start-frame', 0),
            end_frame: number('export-end-frame', -1),
        });
        await waitForExport(signal);
        await downloadExport(signal);
        setMessage($('export-message'), 'Exported.', 'success');
    } catch (e) {
        if (signal.aborted) {
            await post('/api/export/cancel').catch(() => {});      // refused if it had already finished
            setMessage($('export-message'), 'Export cancelled.', 'success');
        } else {
            setMessage($('export-message'), e.message);
        }
    } finally {
        exportAbort = null;
        drawExportForm();
    }
}

async function waitForExport(signal) {
    let failures = 0;
    while (true) {
        await new Promise(r => setTimeout(r, 500));
        signal.throwIfAborted();
        let data;
        try {
            data = await api('/api/export/status');
            failures = 0;
        } catch (e) {
            if (++failures >= 30) throw e;
            $('export-label').textContent = 'Connection lost. Trying again.';
            continue;
        }
        if (data.status === 'done') return;
        if (data.status === 'error') throw new Error('Export failed: ' + (data.error || 'unknown error'));
        if (data.status === 'cancelled') throw new Error('The export was cancelled from another window.');
        const count = data.total_frames ? ` (${plural(data.total_frames, 'image')})` : '';
        showExportProgress(data.progress || 0, (PHASES[data.phase] || 'Working') + count);
    }
}

async function downloadExport(signal) {
    const resp = await fetch('/api/export/download', { signal });
    if (!resp.ok) throw new Error('The export finished but could not be downloaded.');
    const name = resp.headers.get('Content-Disposition')?.match(/filename="?([^";]+)"?/)?.[1] || 'export';
    const size = Number(resp.headers.get('Content-Length'));
    const megabytes = n => (n / 1048576).toFixed(1);
    const chunks = [];
    let received = 0;
    for (const reader = resp.body.getReader(); ;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.length;
        if (size) showExportProgress(received / size, `Downloading ${megabytes(received)} of ${megabytes(size)} MB`);
    }
    const file = new File(chunks, name, { type: resp.headers.get('Content-Type') || 'application/octet-stream' });

    // On phones, the share sheet is the way into the photo library.
    if (matchMedia('(pointer: coarse)').matches && navigator.canShare?.({ files: [file] })) {
        try {
            await navigator.share({ files: [file] });
            return;
        } catch (e) {
            if (e.name === 'AbortError') return;        // closed the share sheet
        }
    }
    const url = URL.createObjectURL(file);
    el('a', { href: url, download: name }).click();
    setTimeout(() => URL.revokeObjectURL(url), 60000);
}

function setupExport() {
    const dialog = $('export-dialog');
    const close = () => exportAbort ? exportAbort.abort() : dialog.close();
    $('btn-export').onclick = () => { drawExportForm(); dialog.showModal(); };
    $('btn-export-start').onclick = runExport;
    $('btn-export-cancel').onclick = close;
    dialog.addEventListener('cancel', e => { if (exportAbort) e.preventDefault(); });
    dialog.addEventListener('click', e => { if (e.target === dialog && !exportAbort) dialog.close(); });
    dialog.addEventListener('input', drawExportForm);
    dialog.querySelector('form').addEventListener('submit', e => { e.preventDefault(); if (!$('btn-export-start').disabled) runExport(); });
}

// ---------------------------------------------------------------- Preferences kept in this browser

function setupPreferences() {
    const quality = $('quality-select');
    quality.value = localStorage.getItem('looper-preview-quality') || 'png';
    quality.onchange = () => { localStorage.setItem('looper-preview-quality', quality.value); loadImage(true); };

    const speed = $('play-speed');
    speed.value = localStorage.getItem('looper-play-speed') || '8';
    speed.onchange = () => localStorage.setItem('looper-play-speed', speed.value);

    const KEY = 'looper-img-size', wrapper = $('image-wrapper'), handle = $('resize-handle');
    const setWidth = px => {
        wrapper.classList.toggle('sized', !!px);
        wrapper.style.width = px ? px + 'px' : '';
    };
    setWidth(Number(localStorage.getItem(KEY)));
    handle.addEventListener('pointerdown', e => {
        e.preventDefault();
        handle.setPointerCapture(e.pointerId);
        const startX = e.clientX, startWidth = wrapper.offsetWidth;
        // The picture is centered, so it grows on both sides
        const move = m => setWidth(Math.max(200, startWidth + (m.clientX - startX) * 2));
        handle.addEventListener('pointermove', move);
        handle.addEventListener('pointerup', () => {
            handle.removeEventListener('pointermove', move);
            if (wrapper.offsetWidth !== startWidth) localStorage.setItem(KEY, wrapper.offsetWidth);
        }, { once: true });
    });
    handle.addEventListener('dblclick', () => { localStorage.removeItem(KEY); setWidth(0); });
}

setupTimeline();
setupTransport();
setupTabs();
setupWatcher();
setupForm();
setupExport();
setupPreferences();
poll();
setInterval(poll, POLL_MS);

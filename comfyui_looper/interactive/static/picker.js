// The page for choosing a workflow: list, edit, starting image, earlier runs.

let startImage = null;      // path on the server, or null to draw the first image from the prompt

function showNotice(text) {
    $('notice').hidden = !text;
    $('notice').textContent = text || '';
}

// Start a run, or resume one, then go to its page.
async function launch(url, body) {
    showNotice('');
    document.body.style.cursor = 'progress';
    document.querySelectorAll('main button').forEach(b => { b.disabled = true; });
    try {
        await post(url, body, { timeout: 60000 });
        location.href = '/';
    } catch (e) {
        document.body.style.cursor = '';
        showNotice(e.message);
        await Promise.all([loadWorkflows(), loadRuns()]);
        document.querySelectorAll('#start-image button, #btn-new').forEach(b => { b.disabled = false; });
    }
}

// ---------------------------------------------------------------- Workflows

async function loadWorkflows() {
    const list = $('workflow-list');
    let workflows;
    try {
        ({ workflows } = await api('/api/workflows'));
    } catch (e) {
        list.replaceChildren(el('div', { className: 'error-msg' }, 'Could not load workflows. ' + e.message));
        return;
    }
    const group = (title, source) => {
        const items = workflows.filter(w => w.source === source);
        return items.length ? [el('div', { className: 'source' }, title), ...items.map(drawWorkflow)] : [];
    };
    list.className = '';
    list.replaceChildren(...group('Yours', 'user'), ...group('Built in', 'built-in'));
    if (!workflows.length) list.replaceChildren(el('div', { className: 'empty' }, 'No workflows yet.'));
}

let hasDirector = false;    // whether a vision model is set up to watch and tune runs

function start(w, rehearse = false) {
    launch('/api/start', {
        rehearse,
        json_file: w.path, input_img: startImage || '',
        ...((rehearse || $('supervise').checked) && { supervise: {} }),
        ...(w.morph == null && { morph: Number($('morph').value) }),    // a workflow that says it itself knows best
    });
}

function drawWorkflow(w) {
    const button = (label, onclick, className = 'small quiet') => el('button', { className, onclick }, label);
    const mine = w.source === 'user';
    const size = w.error ? null : `${plural(w.total_iterations, 'image')}, ${plural(w.scenes.length, 'scene')}`;
    return el('article', { className: 'workflow' },
        el('div', { className: 'workflow-top' },
            el('div', { className: 'name' }, w.name.replace(/\.json$/, ''), size && el('span', { className: 'size' }, size)),
            el('div', { className: 'buttons' },
                mine ? button('Delete', () => deleteWorkflow(w), 'small quiet danger') : null,
                mine ? button('Edit', () => editWorkflow(w)) : null,
                button('Clone', () => cloneWorkflow(w)),
                hasDirector && !w.error ? el('button', { className: 'small', onclick: () => start(w, true),
                    title: `Plays every scene in short. The ${AI_NAME} tunes each one and saves the result as a new workflow, ready for the long run.` }, 'Rehearse') : null,
                el('button', { className: 'small primary', disabled: !!w.error,
                    onclick: () => start(w) }, 'Start'))),
        w.scenes.length > 1 ? el('div', { className: 'scenes' }, ...w.scenes.map((s, i) =>
            el('div', { style: `flex-grow:${s.length}`, title: `Scene ${i + 1}: ${s.title}, ${plural(s.length, 'image')}` },
                String(i + 1), el('b', { style: 'font-weight:400' }, ' ' + s.title)))) : null,
        w.error ? el('div', { className: 'problem error-msg' }, "Can't start: " + w.error) : null,
        ...w.warnings.map(text => el('div', { className: 'problem' }, text)));
}

async function deleteWorkflow(w) {
    if (!confirm(`Delete ${w.name}? This can't be undone.`)) return;
    try {
        await api('/api/workflows', { method: 'DELETE', body: { path: w.path } });
        showNotice('');
    } catch (e) {
        showNotice(e.message);
    }
    loadWorkflows();
}

// ---------------------------------------------------------------- Editor

let saveEditor = null;      // async (text, name) => save it on the server
let originalText = '';

function openEditor({ title, text, name = null, save }) {
    $('editor-title').textContent = title;
    $('editor-name-row').hidden = name === null;
    $('editor-name').value = name || '';
    $('editor-text').value = originalText = text;
    saveEditor = save;
    checkEditor();
    $('editor').showModal();
    $('editor-text').setSelectionRange(0, 0);
    $('editor-text').scrollTop = 0;
    (name === '' ? $('editor-name') : $('editor-text')).focus();
}

const readWorkflow = async w => (await post('/api/workflows/read', { path: w.path })).content;

async function editWorkflow(w) {
    try {
        openEditor({ title: 'Edit ' + w.name, text: await readWorkflow(w), save: content => post('/api/workflows/save', { path: w.path, content }) });
    } catch (e) { showNotice(e.message); }
}

async function cloneWorkflow(w) {
    try {
        openEditor({
            title: 'Clone ' + w.name, name: w.name.replace(/\.json$/, '') + '_copy', text: await readWorkflow(w),
            save: (content, name) => post('/api/workflows/clone', { source: w.path, name, content }),
        });
    } catch (e) { showNotice(e.message); }
}

const STARTER = `{
    "all_settings": [
        {
            "loop_iterations": 50,
            "checkpoint": "sdXL_v10VAEFix.safetensors",
            "prompt": "a glowing coral reef, psychedelic, vivid colors",
            "neg_prompt": "blurry, dull",
            "denoise_steps": 30,
            "denoise_amt": 0.55,
            "cfg": 7,
            "hold": 0.25,
            "transforms": [
                {"name": "zoom_in", "zoom_amt": 0.03}
            ]
        }
    ],
    "version": 1
}
`;

function newWorkflow() {
    openEditor({ title: 'New workflow', name: '', text: STARTER, save: (content, name) => post('/api/workflows/clone', { name, content }) });
}

function checkEditor() {
    const text = $('editor-text').value;
    const lines = text.split('\n').length;
    if ($('line-numbers').childElementCount !== lines) {
        $('line-numbers').replaceChildren(...Array.from({ length: lines }, (_, i) => el('div', {}, String(i + 1))));
    }
    $('line-numbers').scrollTop = $('editor-text').scrollTop;
    let problem = '';
    try { parseJson(text); } catch (e) { problem = e.message; }
    $('btn-save').disabled = $('btn-format').disabled = !!problem;
    setMessage($('editor-message'), problem || 'Valid JSON', problem ? 'error' : 'success');
}

async function save() {
    const name = $('editor-name').value.trim();
    if (!$('editor-name-row').hidden && !name) {
        setMessage($('editor-message'), 'Give it a name first.');
        $('editor-name').focus();
        return;
    }
    $('btn-save').disabled = true;
    try {
        await saveEditor($('editor-text').value, name);
        $('editor').close();
        loadWorkflows();
    } catch (e) {
        setMessage($('editor-message'), e.message);
    }
    $('btn-save').disabled = false;
}

function closeEditor() {
    if ($('editor-text').value === originalText || confirm('Discard your edits?')) $('editor').close();
}

function setupEditor() {
    const text = $('editor-text');
    text.addEventListener('input', checkEditor);
    text.addEventListener('scroll', () => { $('line-numbers').scrollTop = text.scrollTop; });
    text.addEventListener('keydown', e => {
        if (e.key === 'Tab' && !e.shiftKey) {       // Shift+Tab still leaves the editor
            e.preventDefault();
            text.setRangeText('    ', text.selectionStart, text.selectionEnd, 'end');
            checkEditor();
        }
        if (e.key === 's' && (e.ctrlKey || e.metaKey)) {
            e.preventDefault();
            if (!$('btn-save').disabled) save();
        }
    });
    $('btn-format').onclick = () => {
        if (/^\s*\/\//m.test(text.value) && !confirm('Formatting removes the // comment lines. Continue?')) return;
        text.value = JSON.stringify(parseJson(text.value), null, 4) + '\n';
        checkEditor();
    };
    $('btn-save').onclick = save;
    $('btn-cancel').onclick = closeEditor;
    $('editor').addEventListener('cancel', e => { e.preventDefault(); closeEditor(); });
    $('editor').querySelector('form').addEventListener('submit', e => { e.preventDefault(); if (!$('btn-save').disabled) save(); });
    $('btn-new').onclick = newWorkflow;

    const size = $('text-size');
    const apply = () => $('editor').style.setProperty('--editor-size', size.value + 'px');
    size.value = localStorage.getItem('editorTextSize') || 14;
    size.oninput = () => { localStorage.setItem('editorTextSize', size.value); apply(); };
    apply();
}

// ---------------------------------------------------------------- Starting image

const imageUrl = path => '/api/images/file?path=' + encodeURIComponent(path);

function chooseImage(path) {
    startImage = path;
    $('chosen-img').hidden = $('btn-clear').hidden = !path;
    if (path) $('chosen-img').src = imageUrl(path);
    $('chosen-name').textContent = path ? path.split('/').pop() : 'None. The first image is drawn from the prompt.';
    document.querySelectorAll('#img-grid button').forEach(b => b.setAttribute('aria-pressed', b.dataset.path === path));
}

async function loadImages() {
    const grid = $('img-grid');
    try {
        const { images } = await api('/api/images');
        grid.replaceChildren(...images.map(({ name, path }) => el('button',
            { title: name, 'data-path': path, 'aria-pressed': path === startImage, onclick: () => chooseImage(path) },
            el('img', { src: imageUrl(path), alt: name, loading: 'lazy' }))));
        if (!images.length) setMessage($('img-message'), 'No images yet. Upload one to use it here.', 'empty');
    } catch (e) {
        setMessage($('img-message'), e.message);
    }
}

function setupImages() {
    $('btn-browse').onclick = () => {
        const opening = $('img-grid').hidden;
        $('img-grid').hidden = !opening;
        $('btn-browse').textContent = opening ? 'Hide' : 'Browse';
        if (opening) loadImages();
    };
    $('btn-clear').onclick = () => chooseImage(null);
    $('btn-upload').onclick = () => $('img-upload').click();
    $('img-upload').onchange = async () => {
        const file = $('img-upload').files[0];
        if (!file) return;
        const form = new FormData();
        form.append('file', file);
        try {
            setMessage($('img-message'), '');
            chooseImage((await post('/api/images/upload', form, { timeout: 120000 })).path);
            if (!$('img-grid').hidden) loadImages();
        } catch (e) {
            setMessage($('img-message'), e.message);
        }
        $('img-upload').value = '';
    };
    chooseImage(null);
}

// ---------------------------------------------------------------- Earlier runs

async function loadRuns() {
    try {
        const runs = await api('/api/output-folders');
        $('resume-list').replaceChildren(...runs.map(run => el('li', {},
            el('button', { className: 'run', title: run.name, onclick: () => launch('/api/resume-run', { folder_name: run.name }) },
                el('img', { src: `/api/output-folders/${encodeURIComponent(run.name)}/thumbnail`, alt: '', loading: 'lazy' }),
                el('div', {}, run.name, el('div', { className: 'meta' }, plural(run.frame_count, 'image')))),
            el('button', { className: 'small quiet danger', ariaLabel: 'Delete ' + run.name, onclick: () => deleteRun(run) }, 'Delete'))));
        if (!runs.length) setMessage($('resume-message'), 'Runs you stop will be listed here.', 'empty');
    } catch (e) {
        setMessage($('resume-message'), e.message);
    }
}

async function deleteRun(run) {
    if (!confirm(`Delete ${run.name} and its ${plural(run.frame_count, 'image')}? This can't be undone.`)) return;
    try {
        await api('/api/output-folders/' + encodeURIComponent(run.name), { method: 'DELETE' });
        setMessage($('resume-message'), '');
    } catch (e) {
        setMessage($('resume-message'), e.message);
    }
    loadRuns();
}

// Offer supervision if there is someone to do it, and remember the choice.
async function setupSupervise() {
    let name;
    try { name = (await api('/api/app-status')).supervisor; } catch (e) { /* the page works without it */ }
    if (!name) return;
    hasDirector = true;
    const box = $('supervise');
    box.checked = localStorage.getItem('supervise') !== 'no';
    box.onchange = () => localStorage.setItem('supervise', box.checked ? 'yes' : 'no');
    $('supervise-row').lastElementChild.textContent = `Let the ${AI_NAME} watch and fix scenes that go wrong`;
    $('supervise-row').hidden = false;
}

function setupMorph() {
    const input = $('morph');
    input.value = localStorage.getItem('morph') ?? input.value;
    input.onchange = () => localStorage.setItem('morph', input.value);
}

setupEditor();
setupMorph();
setupImages();
setupSupervise().finally(loadWorkflows);     // the list offers rehearsals if there is someone to hold them
loadRuns();

// If a run is started somewhere else, go to it.
setInterval(async () => {
    try { if ((await api('/api/app-status')).loop_running) location.href = '/'; } catch (e) { /* try again next time */ }
}, 3000);

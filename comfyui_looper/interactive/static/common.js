// Helpers shared by both pages.

const AI_NAME = 'AI Director';     // what the vision model that watches runs is called on the pages

const $ = id => document.getElementById(id);

// Build an element. Children that are strings become text, never HTML.
function el(tag, props = {}, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props)) {
        if (key === 'style') node.style.cssText = value;
        else if (key in node) node[key] = value;
        else node.setAttribute(key, value);
    }
    node.append(...children.filter(c => c != null));
    return node;
}

// Call the API. Throws an Error carrying the server's own message if it refuses.
async function api(url, { method = 'GET', body, timeout = 15000, signal } = {}) {
    const options = { method, signal: signal || (timeout ? AbortSignal.timeout(timeout) : undefined) };
    if (body instanceof FormData) {
        options.body = body;
    } else if (body !== undefined) {
        options.headers = { 'Content-Type': 'application/json' };
        options.body = JSON.stringify(body);
    }
    const resp = await fetch(url, options);
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(data.error || `Request failed (HTTP ${resp.status})`);
    return data;
}

const post = (url, body = {}, options = {}) => api(url, { method: 'POST', body, ...options });

// Workflow files may have // comment lines. Keep the line breaks so error positions stay right.
const parseJson = text => JSON.parse(text.replace(/^\s*\/\/.*$/gm, ''));

const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? '' : 's'}`;

function setMessage(node, text, kind = 'error') {
    node.replaceChildren(text ? el('div', { className: kind + '-msg' }, text) : '');
}

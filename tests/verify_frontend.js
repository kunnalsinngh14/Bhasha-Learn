const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const scriptPath = process.argv[2];
const mode = process.argv[3] || 'en';
const code = fs.readFileSync(scriptPath, 'utf8');

class FakeClassList {
    constructor(initial = []) {
        this._set = new Set(initial);
    }
    add(...tokens) { tokens.forEach(t => t && this._set.add(t)); }
    remove(...tokens) { tokens.forEach(t => this._set.delete(t)); }
    contains(t) { return this._set.has(t); }
}

class FakeElement {
    constructor(id = '', tag = 'div') {
        this.id = id;
        this.tagName = tag.toUpperCase();
        this.value = '';
        this.disabled = false;
        this.title = '';
        this.textContent = '';
        this._innerHTML = '';
        this.dataset = {};
        this.attributes = {};
        this.listeners = {};
        this.children = [];
        this.classList = new FakeClassList();
        this.className = '';
        this.scrollHeight = 100;
        this.scrollTop = 0;
        this._listenBtns = [];
    }
    set innerHTML(val) {
        this._innerHTML = String(val);
        this._listenBtns = [];
        if (this._innerHTML.includes('class="listen-btn')) {
            const btn = new FakeElement('', 'button');
            const label = new FakeElement('', 'span');
            label.textContent = 'Listen';
            btn._label = label;
            this._listenBtns.push(btn);
        }
    }
    get innerHTML() { return this._innerHTML; }
    setAttribute(k, v) {
        this.attributes[k] = String(v);
        if (k === 'disabled') this.disabled = true;
    }
    removeAttribute(k) {
        delete this.attributes[k];
        if (k === 'disabled') this.disabled = false;
    }
    getAttribute(k) { return this.attributes[k]; }
    addEventListener(type, fn) {
        if (!this.listeners[type]) this.listeners[type] = [];
        this.listeners[type].push(fn);
    }
    dispatchEvent(event) {
        const list = this.listeners[event.type] || [];
        list.forEach(fn => fn.call(this, event));
    }
    appendChild(child) {
        this.children.push(child);
        if (child.id) elementsById[child.id] = child;
    }
    querySelector(sel) {
        if (sel === '.listen-btn') {
            if (this._listenBtns.length > 0) return this._listenBtns[0];
            for (const c of this.children) {
                const found = c.querySelector(sel);
                if (found) return found;
            }
            return null;
        }
        if (sel === '.listen-label') return this._label || null;
        return null;
    }
    closest(sel) {
        if (sel === '.listen-btn' && this.classList.contains('listen-btn')) return this;
        return null;
    }
}

const elementsById = {};
function setupDOM(voiceSupported) {
    Object.keys(elementsById).forEach(k => delete elementsById[k]);
    const chatForm = new FakeElement('chat-form', 'form');
    chatForm.requestSubmit = function () {
        chatForm.dispatchEvent({ type: 'submit', preventDefault() {} });
    };
    const queryInput = new FakeElement('query-input', 'input');
    const chatHistory = new FakeElement('chat-history', 'div');
    const greetingBtn = new FakeElement('', 'button');
    greetingBtn.classList.add('listen-btn');
    greetingBtn.dataset.speechText = 'Initial greeting';
    greetingBtn._label = new FakeElement('', 'span');
    greetingBtn._label.textContent = 'Listen';
    if (!voiceSupported) greetingBtn.disabled = true;
    chatHistory._listenBtns.push(greetingBtn);

    const micBtn = new FakeElement('mic-btn', 'button');
    if (!voiceSupported) micBtn.disabled = true;
    const voiceStatus = new FakeElement('voice-status', 'div');
    const exportBar = new FakeElement('export-bar', 'div');

    elementsById['chat-form'] = chatForm;
    elementsById['query-input'] = queryInput;
    elementsById['chat-history'] = chatHistory;
    elementsById['mic-btn'] = micBtn;
    elementsById['voice-status'] = voiceStatus;
    elementsById['export-bar'] = exportBar;
}

async function runTests() {
    if (mode === 'sa') {
        setupDOM(false);
        let recognitionCreated = 0;
        const spoken = [];
        const windowObj = {
            SpeechRecognition: function () { recognitionCreated++; },
            SpeechSynthesisUtterance: function (t) { this.text = t; },
            speechSynthesis: {
                getVoices: () => [],
                speak: u => spoken.push(u),
                cancel: () => {},
            },
            addEventListener: () => {},
        };
        const sandbox = {
            window: windowObj,
            document: {
                getElementById: id => elementsById[id] || null,
                createElement: tag => new FakeElement('', tag),
            },
            Event: function (t) { this.type = t; },
            FormData: function () { this.append = () => {}; },
            fetch: async () => ({
                ok: true,
                headers: { get: () => 'application/json' },
                json: async () => ({ html: '<p>Refusal</p>', plain_text: 'Refusal' }),
            }),
            Date,
        };
        vm.runInNewContext(code, sandbox);
        assert.strictEqual(elementsById['mic-btn'].disabled, true, 'Sanskrit mic should be disabled');
        assert.strictEqual(elementsById['chat-history'].querySelector('.listen-btn').disabled, true, 'Sanskrit listen should be disabled');
        assert.ok(elementsById['voice-status'].textContent.includes('Sanskrit'), 'Sanskrit status notice should be shown');
        elementsById['mic-btn'].dispatchEvent({ type: 'click' });
        assert.strictEqual(recognitionCreated, 0, 'Clicking disabled mic in Sanskrit must not start recognition');
        assert.strictEqual(spoken.length, 0);
        return;
    }

    if (mode === 'unsupported') {
        setupDOM(true);
        const windowObj = {
            SpeechSynthesisUtterance: function (t) { this.text = t; },
            speechSynthesis: { getVoices: () => [], speak: () => {}, cancel: () => {} },
            addEventListener: () => {},
        };
        const sandbox = {
            window: windowObj,
            document: {
                getElementById: id => elementsById[id] || null,
                createElement: tag => new FakeElement('', tag),
            },
            Event: function (t) { this.type = t; },
            FormData: function () {},
            fetch: async () => ({}),
            Date,
        };
        vm.runInNewContext(code, sandbox);
        assert.strictEqual(elementsById['mic-btn'].disabled, true, 'Unsupported browser should disable mic');
        assert.ok(elementsById['voice-status'].textContent.toLowerCase().includes('not supported'), 'Unsupported message shown');
        return;
    }

    // Default full flow ('en' -> en-IN)
    setupDOM(true);
    let recognitionInstances = [];
    let cancelCalls = 0;
    const spokenUtterances = [];
    let fetchCalls = [];

    function MockSpeechRecognition() {
        this.lang = '';
        this.interimResults = false;
        this.continuous = true;
        this.started = false;
        this.stopped = false;
        this.aborted = false;
        this.start = () => {
            this.started = true;
            if (this.onstart) this.onstart();
        };
        this.stop = () => {
            this.stopped = true;
            if (this.onend) this.onend();
        };
        this.abort = () => {
            this.aborted = true;
            if (this.onend) this.onend();
        };
        recognitionInstances.push(this);
    }

    const windowObj = {
        webkitSpeechRecognition: MockSpeechRecognition,
        SpeechSynthesisUtterance: function (t) { this.text = t; this.lang = ''; this.voice = null; },
        speechSynthesis: {
            getVoices: () => [{ lang: 'en_IN', name: 'Indian English' }],
            speak: u => spokenUtterances.push(u),
            cancel: () => { cancelCalls += 1; },
        },
        addEventListener: () => {},
    };

    const sandbox = {
        window: windowObj,
        document: {
            getElementById: id => elementsById[id] || null,
            createElement: tag => new FakeElement('', tag),
        },
        Event: function (t) { this.type = t; },
        FormData: function () {
            this.fields = {};
            this.append = (k, v) => { this.fields[k] = v; };
        },
        fetch: async (url, opts) => {
            fetchCalls.push({ url, query: opts.body.fields.query });
            return {
                ok: true,
                headers: { get: () => 'application/json' },
                json: async () => ({
                    html: '<p><strong>Mutex</strong> locks shared resources.</p>',
                    plain_text: 'Mutex locks shared resources.',
                }),
            };
        },
        Date,
    };

    vm.runInNewContext(code, sandbox);

    // 1. Permission timing & no auto-play on load
    assert.strictEqual(recognitionInstances.length, 0, 'Mic must not be requested on load');
    assert.strictEqual(spokenUtterances.length, 0, 'Voice output must never auto-play on load');
    assert.strictEqual(elementsById['mic-btn'].disabled, false);

    // 2. Click mic -> speak -> auto-submit on speech end
    elementsById['mic-btn'].dispatchEvent({ type: 'click' });
    assert.strictEqual(recognitionInstances.length, 1);
    const rec = recognitionInstances[0];
    assert.strictEqual(rec.lang, 'en-IN');
    assert.strictEqual(rec.interimResults, true);
    assert.strictEqual(rec.continuous, false);
    assert.strictEqual(rec.started, true);

    rec.onresult({
        results: [{ isFinal: true, 0: { transcript: 'What is a mutex?' } }],
    });
    assert.strictEqual(elementsById['query-input'].value, 'What is a mutex?');
    rec.onend();

    await new Promise(r => setTimeout(r, 20));
    assert.strictEqual(fetchCalls.length, 1);
    assert.strictEqual(fetchCalls[0].url, '/chat');
    assert.strictEqual(fetchCalls[0].query, 'What is a mutex?');
    assert.strictEqual(spokenUtterances.length, 0, 'Answer must not auto-play');

    // 3. Click Listen on newly rendered answer -> speaks plain text in en-IN & matches en_IN voice
    const greetingBtn = elementsById['chat-history'].querySelector('.listen-btn');
    const aiMsg = elementsById['chat-history'].children[elementsById['chat-history'].children.length - 1];
    const listenBtn = aiMsg.querySelector('.listen-btn');
    assert.ok(listenBtn, 'AI answer must have a Listen button');
    assert.strictEqual(listenBtn.dataset.speechText, 'Mutex locks shared resources.');
    listenBtn.classList.add('listen-btn');

    elementsById['chat-history'].dispatchEvent({ type: 'click', target: listenBtn });
    assert.strictEqual(spokenUtterances.length, 1);
    assert.strictEqual(spokenUtterances[0].text, 'Mutex locks shared resources.');
    assert.strictEqual(spokenUtterances[0].lang, 'en-IN');
    assert.ok(spokenUtterances[0].voice && spokenUtterances[0].voice.lang === 'en_IN');
    assert.strictEqual(listenBtn.querySelector('.listen-label').textContent, 'Stop');

    // 3b. Switch Listen directly from answer card to greeting card
    elementsById['chat-history'].dispatchEvent({ type: 'click', target: greetingBtn });
    assert.strictEqual(listenBtn.querySelector('.listen-label').textContent, 'Listen', 'Previous Listen button must reset');
    assert.strictEqual(greetingBtn.querySelector('.listen-label').textContent, 'Stop', 'New Listen button must become active');
    assert.strictEqual(spokenUtterances.length, 2);

    // 4. Click Stop -> cancels speech
    elementsById['chat-history'].dispatchEvent({ type: 'click', target: greetingBtn });
    assert.ok(cancelCalls >= 3);
    assert.strictEqual(greetingBtn.querySelector('.listen-label').textContent, 'Listen');

    // 5. Long answer chunking -> speaks sequentially via onend and resets on last chunk
    const longText = (
        'Sentence one explains the basic concept of mutual exclusion in operating systems. ' +
        'Sentence two describes how threads acquire and release locks around critical sections safely. ' +
        'Sentence three warns about deadlocks when lock ordering is inconsistent across concurrent tasks.'
    );
    listenBtn.dataset.speechText = longText;
    const beforeChunks = spokenUtterances.length;
    elementsById['chat-history'].dispatchEvent({ type: 'click', target: listenBtn });
    assert.strictEqual(spokenUtterances.length, beforeChunks + 1, 'Should start with first chunk');
    assert.strictEqual(listenBtn.querySelector('.listen-label').textContent, 'Stop');
    spokenUtterances[spokenUtterances.length - 1].onend();
    assert.strictEqual(spokenUtterances.length, beforeChunks + 2, 'Should advance to second chunk');
    assert.strictEqual(listenBtn.querySelector('.listen-label').textContent, 'Stop');
    spokenUtterances[spokenUtterances.length - 1].onend();
    assert.strictEqual(listenBtn.querySelector('.listen-label').textContent, 'Listen', 'Should reset after final chunk');

    // 6. Permission denied error -> clear message, no submit
    elementsById['mic-btn'].dispatchEvent({ type: 'click' });
    const rec2 = recognitionInstances[1];
    rec2.onerror({ error: 'not-allowed' });
    rec2.onend();
    assert.ok(elementsById['voice-status'].textContent.toLowerCase().includes('denied'));
    assert.strictEqual(fetchCalls.length, 1, 'Permission error must not submit');

    // 7. Manual Stop mid-utterance preserves final + trailing interim transcript
    elementsById['mic-btn'].dispatchEvent({ type: 'click' });
    const rec3 = recognitionInstances[2];
    rec3.onresult({
        results: [
            { isFinal: true, 0: { transcript: 'What is' } },
            { isFinal: false, 0: { transcript: 'a semaphore' } },
        ],
    });
    assert.strictEqual(elementsById['query-input'].value, 'What is a semaphore');
    elementsById['mic-btn'].dispatchEvent({ type: 'click' });
    await new Promise(r => setTimeout(r, 20));
    assert.strictEqual(fetchCalls.length, 2);
    assert.strictEqual(fetchCalls[1].query, 'What is a semaphore');

    // 8. Race condition check: abort mid-recording via manual submit, start new recording BEFORE stale onend fires
    let delayedOnEnd = null;
    elementsById['mic-btn'].dispatchEvent({ type: 'click' });
    const rec4 = recognitionInstances[3];
    rec4.abort = function () {
        rec4.aborted = true;
        delayedOnEnd = rec4.onend;
    };
    rec4.onresult({
        results: [{ isFinal: true, 0: { transcript: 'Stale voice text' } }],
    });
    elementsById['query-input'].value = 'Manual typed query';
    elementsById['chat-form'].requestSubmit();
    await new Promise(r => setTimeout(r, 20));
    assert.strictEqual(fetchCalls.length, 3);
    assert.strictEqual(fetchCalls[2].query, 'Manual typed query');

    // Immediately start rec5 before rec4.onend fires
    elementsById['mic-btn'].dispatchEvent({ type: 'click' });
    const rec5 = recognitionInstances[4];
    assert.strictEqual(rec5.started, true);
    if (delayedOnEnd) delayedOnEnd();
    assert.strictEqual(fetchCalls.length, 3, 'Stale aborted onend must not submit');
    assert.strictEqual(elementsById['mic-btn'].getAttribute('aria-pressed'), 'true', 'Stale aborted onend must not clobber active rec5 UI');
    rec5.onresult({
        results: [{ isFinal: true, 0: { transcript: 'Fresh voice query' } }],
    });
    rec5.onend();
    await new Promise(r => setTimeout(r, 20));
    assert.strictEqual(fetchCalls.length, 4);
    assert.strictEqual(fetchCalls[3].query, 'Fresh voice query');
}

runTests().catch(err => {
    console.error(err);
    process.exit(1);
});

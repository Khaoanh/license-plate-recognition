const assert = require('node:assert/strict');
class Element {
  constructor() { this.listeners = {}; this.children = []; this.style = {}; this.classList = { add() {}, remove() {} }; this.attributes = {}; this.hidden = false; this.disabled = false; this.files = []; this.textContent = ''; }
  addEventListener(name, fn) { (this.listeners[name] ||= []).push(fn); }
  fire(name, event = {}) { return (this.listeners[name] || []).map(fn => fn(event)); }
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  setAttribute(k, v) { this.attributes[k] = v; }
  removeAttribute(k) { delete this.attributes[k]; }
}
const elements = {};
global.document = { getElementById: id => elements[id] ||= new Element(), createElement: () => new Element() };
global.URL = { createObjectURL: () => 'blob:test', revokeObjectURL() {} };
global.FormData = class { append(k, v) { this.key = k; this.value = v; } };
let calls = [];
global.fetch = (url, options) => new Promise(resolve => calls.push({url, options, resolve}));
require('../web/app.js');
const el = id => elements[id];
const choose = file => { el('file-input').files = [file]; el('file-input').fire('change'); };
const image = { name: 'car.jpg', type: 'image/jpeg', size: 1234 };
const text = node => node.textContent + node.children.map(text).join(' ');
const reply = (call, data, status = 200) => call.resolve({ok: status === 200, status, json: async () => data});
const flush = () => new Promise(resolve => setImmediate(resolve));
(async () => {
  choose({ ...image, type: 'image/gif' }); assert.match(el('input-error').textContent, /JPEG/); assert.equal(el('submit').disabled, true);
  choose({ ...image, size: 10 * 1024 * 1024 + 1 }); assert.match(el('input-error').textContent, /10 MB/);
  choose({ ...image, size: 0 }); assert.match(el('input-error').textContent, /rỗng/);
  choose({ ...image, size: 10 * 1024 * 1024 }); assert.equal(el('submit').disabled, false);
  el('submit').fire('click'); el('submit').fire('click'); assert.equal(calls.length, 1); assert.equal(calls[0].url, '/api/predict'); assert.equal(calls[0].options.body.key, 'file'); assert.equal(el('submit').disabled, true);
  choose(image); assert.equal(calls[0].options.signal.aborted, true);
  reply(calls[0], { plates: [{plate_text: 'OLD'}], annotated_image_base64: 'data:image/jpeg;base64,AA' }); await flush(); assert.doesNotMatch(text(el('result')), /OLD/);
  el('submit').fire('click'); reply(calls[1], { plates: [{plate_text:'30A', confidence:92.4}, {plate_text:'29B', confidence:80}], annotated_image_base64:'data:image/jpeg;base64,AA' }); await flush(); assert.match(text(el('result')), /30A/); assert.match(text(el('result')), /29B/); assert.match(text(el('result')), /92.4%/);
  el('submit').fire('click'); reply(calls[2], {plates: [], annotated_image_base64:'data:image/jpeg;base64,AA'}); await flush(); assert.match(text(el('result')), /Không nhận dạng được/);
  el('submit').fire('click'); reply(calls[3], {}, 413); await flush(); assert.match(text(el('result')), /giới hạn/); assert.equal(el('submit').disabled, false);
  el('drop-zone').fire('drop', { preventDefault() {}, dataTransfer: { files: [{...image, name:'new.png', type:'image/png'}] } }); assert.equal(el('file-name').textContent, 'new.png');
})().catch(error => { console.error(error); process.exitCode = 1; });

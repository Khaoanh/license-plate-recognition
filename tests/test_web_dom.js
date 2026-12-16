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
let stored = {}, quota = false, readers = [];
global.localStorage = { getItem: k => stored[k] ?? null, setItem: (k, v) => { if (quota) throw Error('quota'); stored[k] = v; }, removeItem: k => { delete stored[k]; } };
global.FileReader = class { readAsDataURL(file) { this.file = file; readers.push(this); } };
const finishRead = reader => { reader.result = `data:${reader.file.type || 'application/octet-stream'};base64,AAAA`; reader.onload(); };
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
  choose({ ...image, type: '', name: 'car.WEBP' }); assert.equal(el('submit').disabled, false);
  choose({ ...image, type: '', name: 'car.gif' }); assert.equal(el('submit').disabled, true);
  choose({ ...image, type: 'image/webp', name: 'car.webp', size: 10 * 1024 * 1024 }); assert.equal(el('submit').disabled, false);
  el('submit').fire('click'); el('submit').fire('click'); assert.equal(calls.length, 1); assert.equal(calls[0].url, '/api/predict-detail'); assert.equal(calls[0].options.body.key, 'file'); assert.equal(calls[0].options.body.value.type, 'image/webp'); assert.equal(el('submit').disabled, true);
  choose(image); assert.equal(calls[0].options.signal.aborted, true);
  reply(calls[0], { plates: [{plate_text: 'OLD'}], annotated_image_base64: 'data:image/jpeg;base64,AA' }); await flush(); assert.doesNotMatch(text(el('result')), /OLD/);
  el('submit').fire('click'); reply(calls[1], { plates: [{plate_text:'30A', confidence:92.4, crop_image_base64:'data:image/jpeg;base64,BB', characters:[{image_base64:'data:image/png;base64,CC', character:'O', confidence:87}]}, {plate_text:'29B', confidence:80, characters:[]}], annotated_image_base64:'data:image/jpeg;base64,AA' }); await flush();
  assert.match(text(el('result')), /30A/); assert.match(text(el('result')), /29B/); assert.match(text(el('result')), /92.4%/); assert.match(text(el('result')), /87.0%/); assert.match(text(el('result')), /có thể khác kết quả sau xử lý/); assert.match(text(el('result')), /Không có dữ liệu ký tự/); assert.match(text(el('result')), /Không có ảnh crop/);
  assert.equal(readers.length, 1); finishRead(readers[0]);
  assert.equal(JSON.parse(stored['plate-history-v1'])[0].name, 'car.jpg'); assert.match(text(el('history-list')), /30A/);
  el('history-list').children[0].children[1].fire('click');
  assert.equal(el('preview').src, 'data:image/jpeg;base64,AAAA'); assert.match(text(el('result')), /30A/); assert.equal(el('submit').disabled, true);
  const nodes = node => [node, ...node.children.flatMap(nodes)]; const rendered = nodes(el('result')); assert.equal(rendered.find(n => n.className === 'crop-box').children[0].src, 'data:image/jpeg;base64,BB'); assert.equal(rendered.find(n => n.className === 'character-item').children[0].src, 'data:image/png;base64,CC'); assert.equal(rendered.find(n => n.className === 'character-label').textContent, 'O'); assert.equal(el('result').children[1].className, 'result-image');
  choose(image);
  el('submit').fire('click'); reply(calls[2], {plates: [], annotated_image_base64:'data:image/jpeg;base64,AA'}); await flush(); assert.match(text(el('result')), /Không nhận dạng được/); assert.equal(el('result').children[1].className, 'result-image');
  finishRead(readers[1]); assert.equal(JSON.parse(stored['plate-history-v1']).length, 2);
  el('history-list').children[0].children[2].fire('click'); assert.equal(JSON.parse(stored['plate-history-v1']).length, 1);
  quota = true; el('submit').fire('click'); reply(calls[3], {plates: [], annotated_image_base64:'data:image/jpeg;base64,AA'}); await flush(); finishRead(readers[2]);
  assert.match(el('history-status').textContent, /đầy/); assert.equal(JSON.parse(stored['plate-history-v1']).length, 1); quota = false;
  el('history-clear').fire('click'); assert.equal(stored['plate-history-v1'], undefined);
  el('submit').fire('click'); reply(calls[4], {plates: [], annotated_image_base64:'data:image/jpeg;base64,AA'}); await flush(); choose({...image, name:'other.jpg'}); finishRead(readers[3]); assert.equal(stored['plate-history-v1'], undefined);
  el('submit').fire('click'); reply(calls[5], {}, 413); await flush(); assert.match(text(el('result')), /giới hạn/); assert.equal(el('submit').disabled, false);
  el('drop-zone').fire('drop', { preventDefault() {}, dataTransfer: { files: [{...image, name:'new.png', type:'image/png'}] } }); assert.equal(el('file-name').textContent, 'new.png');
  stored['plate-history-v1'] = '{broken'; for (const key of Object.keys(elements)) delete elements[key];
  delete require.cache[require.resolve('../web/app.js')]; require('../web/app.js');
  assert.match(el('history-status').textContent, /hỏng/); assert.equal(el('history-clear').disabled, false);
  el('history-clear').fire('click'); assert.equal(stored['plate-history-v1'], undefined);
})().catch(error => { console.error(error); process.exitCode = 1; });

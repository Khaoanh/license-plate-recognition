(() => {
  'use strict';
  const $ = id => document.getElementById(id);
  const input = $('file-input'), drop = $('drop-zone'), submit = $('submit');
  const result = $('result'), panel = $('result-panel');
  const MAX_SIZE = 10 * 1024 * 1024, TIMEOUT = 60000;
  let file = null, previewUrl = null, request = null, generation = 0;

  function state(title, detail, icon = '⌗') {
    result.replaceChildren();
    const box = document.createElement('div'); box.className = 'empty-state';
    const symbol = document.createElement('div'); symbol.className = 'empty-icon'; symbol.setAttribute('aria-hidden', 'true'); symbol.textContent = icon;
    const heading = document.createElement('strong'); heading.textContent = title;
    const text = document.createElement('p'); text.textContent = detail;
    box.append(symbol, heading, text); result.append(box);
  }
  function resetRequest() {
    generation++;
    if (request) request.abort();
    request = null; panel.setAttribute('aria-busy', 'false');
    submit.disabled = !file; submit.innerHTML = 'Nhận diện <span aria-hidden="true">→</span>';
  }
  function choose(next) {
    resetRequest();
    file = null;
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    $('preview').removeAttribute('src'); $('preview-wrap').hidden = true;
    $('upload-prompt').hidden = false; $('file-details').hidden = true;
    $('input-error').hidden = true; input.value = '';
    submit.disabled = true;
    state('Chưa có kết quả', 'Chọn ảnh và nhấn Nhận diện để bắt đầu.');
    if (!next) return;
    let error = '';
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(next.type) && !(next.type === '' && /\.(jpe?g|png|webp)$/i.test(next.name))) error = 'Vui lòng chọn ảnh JPEG, PNG hoặc WebP.';
    else if (next.size > MAX_SIZE) error = 'Ảnh vượt quá 10 MB. Vui lòng chọn ảnh nhỏ hơn.';
    else if (!next.size) error = 'Tệp ảnh rỗng. Vui lòng chọn ảnh khác.';
    if (error) { $('input-error').textContent = error; $('input-error').hidden = false; return; }
    file = next; previewUrl = URL.createObjectURL(file); $('preview').src = previewUrl;
    $('preview-wrap').hidden = false; $('upload-prompt').hidden = true; $('file-details').hidden = false;
    $('file-name').textContent = file.name; $('file-size').textContent = `${(file.size / 1024 / 1024).toFixed(2)} MB`;
    submit.disabled = false;
  }
  input.addEventListener('change', () => { if (input.files.length) choose(input.files[0]); });
  for (const event of ['dragenter', 'dragover']) drop.addEventListener(event, e => { e.preventDefault(); drop.classList.add('dragging'); });
  for (const event of ['dragleave', 'drop']) drop.addEventListener(event, e => { e.preventDefault(); drop.classList.remove('dragging'); });
  drop.addEventListener('drop', e => { if (e.dataTransfer.files.length) choose(e.dataTransfer.files[0]); });
  $('preview').addEventListener('error', () => { choose(null); $('input-error').textContent = 'Không thể đọc ảnh này. Vui lòng chọn ảnh JPEG, PNG hoặc WebP khác.'; $('input-error').hidden = false; });

  function render(data) {
    if (!data || !Array.isArray(data.plates) || typeof data.annotated_image_base64 !== 'string' || !/^data:image\/(jpeg|png);base64,/i.test(data.annotated_image_base64)) throw new Error('invalid');
    // Keep the annotated image visible even when no plates were detected.
    result.replaceChildren();
    const label = document.createElement('p'); label.className = 'result-image-label'; label.textContent = 'Ảnh đã đánh dấu';
    const imageBox = document.createElement('div'); imageBox.className = 'result-image';
    const image = document.createElement('img'); image.className = 'annotated-image'; image.alt = 'Ảnh kết quả đã đánh dấu biển số'; image.src = data.annotated_image_base64; imageBox.append(image);
    const heading = document.createElement('p'); heading.className = 'results-heading'; heading.textContent = `${data.plates.length} kết quả nhận diện`;
    const list = document.createElement('div'); list.className = 'plate-list';
    const make = (tag, className, content) => { const node = document.createElement(tag); node.className = className; node.textContent = content; return node; };
    const percent = value => typeof value === 'number' && Number.isFinite(value) ? `${value.toFixed(1)}%` : 'Không có dữ liệu';
    const validImage = (value, type) => typeof value === 'string' && new RegExp(`^data:image/${type};base64,`, 'i').test(value);
    if (!data.plates.length) list.append(make('p', 'detail-empty', 'Không nhận dạng được biển số. Hãy thử ảnh rõ hơn.'));
    data.plates.forEach((plate, index) => {
      plate = plate && typeof plate === 'object' ? plate : {};
      const card = document.createElement('article'); card.className = 'plate-card';
      card.append(make('h3', 'plate-heading', `Biển số ${index + 1}`));
      const crop = document.createElement('div'); crop.className = 'crop-box';
      if (validImage(plate.crop_image_base64, 'jpeg')) {
        const img = document.createElement('img'); img.src = plate.crop_image_base64; img.alt = `Ảnh crop biển số ${index + 1}`; crop.append(img);
      } else crop.append(make('p', 'detail-empty', 'Không có ảnh crop biển số.'));
      card.append(make('p', 'detail-label', 'Ảnh crop biển số'), crop);
      card.append(make('p', 'detail-label', 'Ký tự CNN thô'));
      card.append(make('p', 'detail-note', 'Nhãn ký tự CNN thô có thể khác kết quả sau xử lý.'));
      const chars = document.createElement('div'); chars.className = 'character-list';
      if (!Array.isArray(plate.characters) || !plate.characters.length) chars.append(make('p', 'detail-empty', 'Không có dữ liệu ký tự.'));
      else plate.characters.forEach((character, charIndex) => {
        character = character && typeof character === 'object' ? character : {};
        const item = document.createElement('div'); item.className = 'character-item';
        if (validImage(character.image_base64, 'png')) {
          const img = document.createElement('img'); img.src = character.image_base64; img.alt = `Ảnh ký tự ${charIndex + 1}`; item.append(img);
        } else item.append(make('span', 'character-missing', 'Không có ảnh'));
        item.append(make('strong', 'character-label', typeof character.character === 'string' && character.character ? character.character : '—'));
        item.append(make('span', 'character-confidence', `Tin cậy: ${percent(character.confidence)}`));
        chars.append(item);
      });
      card.append(chars);
      const summary = document.createElement('div'); summary.className = 'plate-summary';
      summary.append(make('p', 'detail-label', 'Kết quả sau xử lý'));
      summary.append(make('strong', 'plate-text', typeof plate.plate_text === 'string' && plate.plate_text ? plate.plate_text : 'Không có nội dung'));
      summary.append(make('p', 'detail-note', `Tin cậy ký tự trung bình: ${percent(plate.confidence)} (tham khảo)`));
      card.append(summary); list.append(card);
    });
    result.append(label, imageBox, heading, list);
  }
  const HISTORY_KEY = 'plate-history-v1', HISTORY_LIMIT = 10, HISTORY_BYTES = 4 * 1024 * 1024;
  let history = [], historyReadable = true;
  const historyStatus = message => { $('history-status').textContent = message; };
  function validEntry(entry) {
    return entry && typeof entry.name === 'string' && typeof entry.date === 'string' &&
      typeof entry.image === 'string' && /^data:image\/(jpeg|png|webp);base64,/i.test(entry.image) &&
      entry.data && Array.isArray(entry.data.plates) && typeof entry.data.annotated_image_base64 === 'string' &&
      /^data:image\/(jpeg|png);base64,/i.test(entry.data.annotated_image_base64);
  }
  function showHistory() {
    const list = $('history-list'); list.replaceChildren();
    $('history-clear').disabled = !history.length && historyReadable;
    if (!history.length) { const empty = document.createElement('p'); empty.textContent = 'Chưa có lịch sử nhận diện.'; list.append(empty); return; }
    history.forEach((entry, index) => {
      const row = document.createElement('div'); row.className = 'history-item';
      const description = document.createElement('p');
      const plates = entry.data.plates.map(p => p && typeof p.plate_text === 'string' ? p.plate_text : '').filter(Boolean).join(', ');
      description.textContent = `${entry.name} · ${entry.date} · ${plates || 'Không có biển số'}`;
      const view = document.createElement('button'); view.type = 'button'; view.className = 'history-button'; view.textContent = 'Xem lại';
      view.addEventListener('click', () => {
        choose(null);
        $('preview').src = entry.image; $('preview-wrap').hidden = false; $('upload-prompt').hidden = true;
        $('file-details').hidden = false; $('file-name').textContent = entry.name; $('file-size').textContent = 'Ảnh trong lịch sử';
        render(entry.data);
      });
      const remove = document.createElement('button'); remove.type = 'button'; remove.className = 'history-button'; remove.textContent = 'Xóa';
      remove.addEventListener('click', () => { const next = history.filter((_, i) => i !== index); saveHistory(next, 'Đã xóa mục lịch sử.'); });
      row.append(description, view, remove); list.append(row);
    });
  }
  function saveHistory(next, message) {
    try { localStorage.setItem(HISTORY_KEY, JSON.stringify(next)); history = next; historyReadable = true; showHistory(); historyStatus(message); }
    catch (_) { historyStatus('Không thể lưu lịch sử: bộ nhớ trình duyệt đầy hoặc không khả dụng. Kết quả vẫn hiển thị.'); }
  }
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (raw !== null) {
      const parsed = JSON.parse(raw);
      if (!Array.isArray(parsed) || parsed.length > HISTORY_LIMIT || raw.length * 2 > HISTORY_BYTES || !parsed.every(validEntry)) throw new Error('invalid history');
      history = parsed;
    }
  } catch (_) { historyReadable = false; historyStatus('Lịch sử bị hỏng hoặc không khả dụng. Hãy xóa tất cả để thử lại.'); }
  showHistory();
  $('history-clear').addEventListener('click', () => {
    try { localStorage.removeItem(HISTORY_KEY); history = []; historyReadable = true; showHistory(); historyStatus('Đã xóa tất cả lịch sử.'); }
    catch (_) { historyStatus('Không thể xóa lịch sử trong trình duyệt này.'); }
  });
  function remember(selected, data, current) {
    if (!historyReadable) { historyStatus('Không lưu lịch sử vì dữ liệu cũ bị hỏng hoặc không khả dụng. Hãy xóa tất cả để thử lại.'); return; }
    const reader = new FileReader();
    reader.onload = () => {
      if (current !== generation) return;
      let image = reader.result;
      if (typeof image === 'string' && /^data:application\/octet-stream;base64,/i.test(image)) {
        const ext = selected.name.split('.').pop().toLowerCase();
        image = image.replace(/^data:application\/octet-stream/i, `data:image/${ext === 'jpg' ? 'jpeg' : ext}`);
      }
      const entry = { name: selected.name, date: new Date().toLocaleString('vi-VN'), image, data };
      if (!validEntry(entry)) { historyStatus('Không thể đọc ảnh để lưu lịch sử.'); return; }
      let next = [entry, ...history].slice(0, HISTORY_LIMIT);
      while (next.length > 1 && JSON.stringify(next).length * 2 > HISTORY_BYTES) next.pop();
      if (JSON.stringify(next).length * 2 > HISTORY_BYTES) { historyStatus('Ảnh và kết quả quá lớn để lưu lịch sử (giới hạn 4 MB).'); return; }
      saveHistory(next, next.length < history.length + 1 ? 'Đã lưu; các mục cũ nhất được bỏ để giới hạn dung lượng.' : 'Đã lưu vào lịch sử trên trình duyệt.');
    };
    reader.onerror = () => { if (current === generation) historyStatus('Không thể đọc ảnh để lưu lịch sử.'); };
    try { reader.readAsDataURL(selected); } catch (_) { historyStatus('Không thể đọc ảnh để lưu lịch sử.'); }
  }
  submit.addEventListener('click', async () => {
    if (!file || request) return;
    const current = ++generation, controller = new AbortController(); request = controller;
    submit.disabled = true; submit.textContent = 'Đang xử lý…'; panel.setAttribute('aria-busy', 'true');
    state('Đang xử lý ảnh', 'Vui lòng chờ trong giây lát.', '…');
    const form = new FormData(); form.append('file', file);
    let timedOut = false;
    const timer = setTimeout(() => { timedOut = true; controller.abort(); }, TIMEOUT);
    try {
      const response = await fetch('/api/predict-detail', { method: 'POST', body: form, signal: controller.signal });
      if (!response.ok) {
        const message = response.status === 400 ? 'Ảnh không hợp lệ hoặc không được hỗ trợ. Hãy chọn ảnh khác.' : response.status === 413 ? 'Ảnh vượt quá giới hạn cho phép. Hãy chọn ảnh nhỏ hơn.' : 'Dịch vụ gặp lỗi. Vui lòng thử lại.';
        throw new Error(message);
      }
      const data = await response.json();
      if (current === generation) { render(data); remember(file, data, current); }
    } catch (error) {
      if (current !== generation) return;
      const message = timedOut ? 'Yêu cầu đã hết thời gian chờ. Hãy thử lại; máy chủ có thể vẫn đang xử lý yêu cầu trước.' : error.message === 'invalid' || error instanceof SyntaxError ? 'Phản hồi từ dịch vụ không hợp lệ. Vui lòng thử lại.' : error.message === 'Failed to fetch' || error.name === 'TypeError' ? 'Không kết nối được dịch vụ. Vui lòng thử lại.' : error.message;
      state('Không thể nhận diện', message || 'Đã xảy ra lỗi. Vui lòng thử lại.', '!');
    } finally {
      clearTimeout(timer);
      if (current === generation) { request = null; submit.disabled = !file; submit.innerHTML = 'Nhận diện <span aria-hidden="true">→</span>'; panel.setAttribute('aria-busy', 'false'); }
    }
  });
})();

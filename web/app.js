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
    if (!['image/jpeg', 'image/png'].includes(next.type)) error = 'Vui lòng chọn ảnh JPEG hoặc PNG.';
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
  $('preview').addEventListener('error', () => { choose(null); $('input-error').textContent = 'Không thể đọc ảnh này. Vui lòng chọn ảnh JPEG hoặc PNG khác.'; $('input-error').hidden = false; });

  function render(data) {
    if (!data || !Array.isArray(data.plates) || typeof data.annotated_image_base64 !== 'string' || !/^data:image\/(jpeg|png);base64,/i.test(data.annotated_image_base64)) throw new Error('invalid');
    if (!data.plates.length) { state('Không nhận dạng được', 'Không có kết quả được trả về. Hãy thử ảnh rõ hơn.'); return; }
    result.replaceChildren();
    const label = document.createElement('p'); label.className = 'result-image-label'; label.textContent = 'Ảnh đã đánh dấu';
    const imageBox = document.createElement('div'); imageBox.className = 'result-image';
    const image = document.createElement('img'); image.className = 'annotated-image'; image.alt = 'Ảnh kết quả đã đánh dấu biển số'; image.src = data.annotated_image_base64; imageBox.append(image);
    const heading = document.createElement('p'); heading.className = 'results-heading'; heading.textContent = `${data.plates.length} kết quả nhận diện`;
    const list = document.createElement('div'); list.className = 'plate-list';
    data.plates.forEach((plate, index) => {
      const card = document.createElement('div'); card.className = 'plate-card'; card.style.animationDelay = `${Math.min(index, 8) * 40}ms`;
      const text = document.createElement('strong'); text.textContent = typeof plate.plate_text === 'string' ? plate.plate_text : 'Không có nội dung';
      const confidence = document.createElement('span'); confidence.textContent = `Tin cậy ký tự trung bình: ${typeof plate.confidence === 'number' && Number.isFinite(plate.confidence) ? plate.confidence.toFixed(1) + '%' : 'Không có dữ liệu'} (tham khảo)`;
      card.append(text, confidence); list.append(card);
    });
    result.append(label, imageBox, heading, list);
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
      const response = await fetch('/api/predict', { method: 'POST', body: form, signal: controller.signal });
      if (!response.ok) {
        const message = response.status === 400 ? 'Ảnh không hợp lệ hoặc không được hỗ trợ. Hãy chọn ảnh khác.' : response.status === 413 ? 'Ảnh vượt quá giới hạn cho phép. Hãy chọn ảnh nhỏ hơn.' : 'Dịch vụ gặp lỗi. Vui lòng thử lại.';
        throw new Error(message);
      }
      const data = await response.json();
      if (current === generation) render(data);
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

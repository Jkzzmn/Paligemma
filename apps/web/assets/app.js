const health = document.querySelector('#health');
const form = document.querySelector('#caption-form');
const input = document.querySelector('#image');
const preview = document.querySelector('#preview');
const output = document.querySelector('#output');

fetch('/api/health').then((response) => response.json()).then((data) => {
  health.textContent = `API 정상 · ${data.precision} · 모델 ${data.model_loaded ? '로드됨' : '대기 중'}`;
  health.classList.add('ok');
}).catch(() => { health.textContent = 'API에 연결할 수 없습니다.'; });

input.addEventListener('change', () => {
  const file = input.files[0];
  if (!file) return;
  preview.src = URL.createObjectURL(file);
  preview.hidden = false;
  [...document.querySelectorAll('#drop-zone > :not(img)')].forEach((node) => node.hidden = true);
});

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  output.textContent = '모델을 준비하고 이미지를 분석하는 중입니다…';
  const button = form.querySelector('button');
  button.disabled = true;
  try {
    const response = await fetch('/api/inference/caption', { method: 'POST', body: new FormData(form) });
    const body = await response.json();
    if (!response.ok) throw new Error(body.detail || '분석에 실패했습니다.');
    output.textContent = `${body.caption}\n\n${body.runtime.precision} · ${body.timing.tokens_per_second} tokens/s`;
  } catch (error) {
    output.textContent = `실행할 수 없습니다: ${error.message}`;
  } finally { button.disabled = false; }
});


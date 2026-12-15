# Проверка окружения: что есть, чего не хватает, как поставить.
import importlib.util, sys, os, json, glob
from common import run, DIRS
from hardware import gpus

PKGS = [  # модуль, pip-имя, зачем, обязателен
    ('torch', 'torch', 'PyTorch — движок нейросетей', True),
    ('transformers', 'transformers', 'Transformers — загрузка и обучение моделей', True),
    ('peft', 'peft', 'PEFT — LoRA / QLoRA', True),
    ('datasets', 'datasets', 'Datasets — наборы данных Hugging Face', True),
    ('accelerate', 'accelerate', 'Accelerate — обучение на нескольких GPU', True),
    ('safetensors', 'safetensors', 'Safetensors — формат весов', True),
    ('sentencepiece', 'sentencepiece', 'SentencePiece — токенизаторы', True),
    ('gguf', 'gguf', 'GGUF — экспорт для телефона', True),
    ('pypdf', 'pypdf', 'Чтение PDF', True),
    ('docx', 'python-docx', 'Чтение DOCX', True),
    ('google.protobuf', 'protobuf', 'Protobuf — нужен некоторым токенизаторам', True),
    ('psutil', 'psutil', 'psutil — память компьютера (оценка размеров)', True),
    ('zstandard', 'zstandard', 'Распаковка архивов .zst', False),
    ('trl', 'trl', 'TRL — дополнительные методы обучения', False),
    ('bitsandbytes', 'bitsandbytes', 'bitsandbytes — 4-битный QLoRA (только с NVIDIA)', False),
]

def has(mod):
    try:
        return importlib.util.find_spec(mod) is not None
    except Exception:
        return False

def llama_tools():
    d = os.path.join(DIRS['tools'], 'llama.cpp')
    q = glob.glob(os.path.join(d, '**', 'llama-quantize*'), recursive=True)
    c = glob.glob(os.path.join(d, '**', 'convert_hf_to_gguf.py'), recursive=True)
    return (q[0] if q else os.environ.get('UCHITEL_QUANTIZE', '')), (c[0] if c else os.environ.get('UCHITEL_CONVERT', ''))

def check():
    items = [{'id': 'python', 'name': f'Python {sys.version.split()[0]}', 'ok': sys.version_info >= (3, 10), 'required': True,
              'hint': sys.executable}]
    g, cuda = gpus()
    items.append({'id': 'driver', 'name': 'Драйвер NVIDIA', 'ok': bool(g), 'required': False,
                  'hint': (f"{g[0]['name']}, драйвер {g[0]['driver']}, CUDA {cuda}" if g else 'Видеокарта NVIDIA не найдена: обучение пойдёт на процессоре. Драйвер: nvidia.com/drivers'),
                  'install': None if g else 'driver'})
    for mod, pipn, why, req in PKGS:
        if mod == 'bitsandbytes' and not g:
            req = False
        items.append({'id': pipn, 'name': why, 'ok': has(mod), 'required': req, 'install': pipn})
    if g:
        try: cv = float(cuda)
        except ValueError: cv = 0
        if cv and cv < 12.6:
            items.append({'id': 'driver-old', 'name': 'Драйвер NVIDIA устарел', 'ok': False, 'required': True,
                          'hint': f'Драйвер поддерживает CUDA {cuda}, а нужна 12.6 или новее. Обновите драйвер.', 'install': 'driver'})
    if has('torch'):
        try:
            import torch
            ok = torch.cuda.is_available()
            items.append({'id': 'torch-cuda', 'name': 'PyTorch видит видеокарту (CUDA)', 'ok': ok, 'required': bool(g),
                          'hint': f'torch {torch.__version__}' + (f', {torch.cuda.get_device_name(0)}' if ok else (' — стоит версия без CUDA, нажмите «Установить»' if g else '')),
                          'install': 'torch' if g and not ok else None})
        except Exception as e:
            items.append({'id': 'torch-cuda', 'name': 'PyTorch', 'ok': False, 'required': True, 'hint': str(e)[:200], 'install': 'torch'})
    q, c = llama_tools()
    items.append({'id': 'llama.cpp', 'name': 'llama.cpp — конвертер и сжатие в GGUF', 'ok': bool(q and c), 'required': True,
                  'hint': q or 'не установлен', 'install': 'llama.cpp'})
    return {'items': items, 'missing': [i for i in items if not i['ok'] and i['required']], 'gpu': bool(g)}

# 2.14.1 есть на cu126/cu130 и на PyPI, но НЕ на индексе cpu (там последняя проверенная — 2.9.1).
# Команда только с --index-url без PyPI не находит зависимости torch. Поэтому всегда есть extra-index-url.
CPU_TORCH = '2.9.1'
CUDA_TORCH = '2.14.1'
PYPI = 'https://pypi.org/simple'
PINS = {'transformers': '5.20.2', 'peft': '0.21.2', 'datasets': '5.1.0', 'accelerate': '1.15.0', 'safetensors': '0.8.0', 'sentencepiece': '0.2.2',
        'gguf': '0.19.0', 'pypdf': '6.21.1', 'python-docx': '1.2.0', 'protobuf': '7.36.2', 'trl': '1.16.0'}  # проверенные вместе версии

def torch_index(gpu, cuda_version=None):
    if not gpu: return 'https://download.pytorch.org/whl/cpu'
    if cuda_version is None:
        _, cuda_version = gpus()
    try: v = float(cuda_version or 0)
    except (TypeError, ValueError): v = 0
    # cu130 — драйвер с CUDA 13; cu126 — драйвер с CUDA 12.6 и новее. На индексе cu128 сборки 2.14.1 нет.
    return 'https://download.pytorch.org/whl/' + ('cu130' if v >= 13.0 else 'cu126')

def pin(p): return f'{p}=={PINS[p]}' if p in PINS else p

def _pip(*args):
    return [sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', '--no-warn-script-location', '--progress-bar', 'off', *args]

def torch_step(gpu, cuda_version=None):
    idx = torch_index(gpu, cuda_version)
    pinned = CPU_TORCH if not gpu else CUDA_TORCH
    primary = _pip('--upgrade', 'torch==' + pinned, '--index-url', idx, '--extra-index-url', PYPI)
    fallbacks = [
        _pip('--upgrade', 'torch', '--index-url', idx, '--extra-index-url', PYPI),
        _pip('--upgrade', 'torch'),
    ]
    return {'cmd': primary, 'fallbacks': fallbacks, 'optional': False, 'id': 'torch'}

def install_plan(what, gpu, cuda_version=None):
    """Шаги pip. У каждого шага есть запасные команды: если точный индекс молчит, берём следующий."""
    if what == 'torch':
        return [torch_step(gpu, cuda_version)]
    if what == 'all':
        steps = []
        st = check()
        if any(i['id'] in ('torch', 'torch-cuda') and not i['ok'] for i in st['items']):
            steps.append(torch_step(bool(gpu), cuda_version))
        rest = [p for m, p, _, req in PKGS if p not in ('torch', 'bitsandbytes') and req and not has(m)]
        if rest:
            steps.append({'cmd': _pip(*[pin(p) for p in rest]), 'fallbacks': [_pip(*rest)], 'optional': False, 'id': 'libs'})
        # bitsandbytes нужен только QLoRA и часто без колеса под конкретную ОС. Его сбой не должен срывать остальные библиотеки.
        if gpu and not has('bitsandbytes'):
            steps.append({'cmd': _pip('bitsandbytes'), 'fallbacks': [], 'optional': True, 'id': 'bitsandbytes'})
        return steps
    return [{'cmd': _pip(pin(what)), 'fallbacks': [_pip(what)], 'optional': False, 'id': what}]

def install_cmds(what, gpu):
    """Плоский список основных команд (без запасных). Предпочтителен install_plan."""
    return [s['cmd'] for s in install_plan(what, gpu)]

def choose_llama_asset(names, windows):
    """Имя архива llama.cpp с CPU-сборкой. Имена релизов ggml-org: llama-<tag>-bin-win-cpu-x64.zip и llama-<tag>-bin-ubuntu-x64.tar.gz."""
    import re
    rx = re.compile(r'^llama-.+-bin-win-cpu-x64\.zip$' if windows else r'^llama-.+-bin-ubuntu-x64\.tar\.gz$')
    for n in names or []:
        if rx.match(n):
            return n
    return None

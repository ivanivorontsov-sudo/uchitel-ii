# Определение железа и рекомендации по моделям/методу обучения.
import os, sys, platform, ctypes, shutil, re
from common import run, HOME

def ram_gb():
    try:
        if os.name == 'nt':
            class M(ctypes.Structure):
                _fields_ = [('l', ctypes.c_ulong), ('load', ctypes.c_ulong), ('total', ctypes.c_ulonglong), ('avail', ctypes.c_ulonglong),
                            ('tp', ctypes.c_ulonglong), ('ap', ctypes.c_ulonglong), ('tv', ctypes.c_ulonglong), ('av', ctypes.c_ulonglong), ('x', ctypes.c_ulonglong)]
            m = M(); m.l = ctypes.sizeof(M); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.total / 2**30, m.avail / 2**30
        d = dict(l.split(':', 1) for l in open('/proc/meminfo'))
        return int(d['MemTotal'].split()[0]) / 2**20, int(d['MemAvailable'].split()[0]) / 2**20
    except Exception:
        return 0, 0

def gpus():
    code, out = run(['nvidia-smi', '--query-gpu=name,memory.total,memory.free,driver_version,compute_cap', '--format=csv,noheader,nounits'])
    res = []
    if code == 0:
        for line in out.strip().splitlines():
            p = [x.strip() for x in line.split(',')]
            if len(p) >= 4:
                res.append({'name': p[0], 'vram_gb': round(float(p[1]) / 1024, 1), 'free_gb': round(float(p[2]) / 1024, 1),
                            'driver': p[3], 'cc': p[4] if len(p) > 4 else ''})
    cuda = ''
    if code == 0:
        _, o2 = run(['nvidia-smi'])
        m = re.search(r'CUDA Version:\s*([\d.]+)', o2); cuda = m.group(1) if m else ''
    return res, cuda

def detect():
    tot, av = ram_gb()
    g, cuda = gpus()
    du = shutil.disk_usage(HOME)
    return {'os': f'{platform.system()} {platform.release()} ({platform.version()})', 'cpu': platform.processor() or platform.machine(),
            'cores': os.cpu_count(), 'ram_gb': round(tot, 1), 'ram_free_gb': round(av, 1), 'gpus': g, 'cuda_driver': cuda,
            'disk_free_gb': round(du.free / 1e9, 1), 'home': HOME, 'recommend': recommend(g, av)}

CATALOG = [  # id, параметров (млрд), описание
    ('HuggingFaceTB/SmolLM2-135M-Instruct', 0.135, 'Крошечная Apache-2.0. Учится на процессоре почти на любом компьютере.'),
    ('Qwen/Qwen2.5-0.5B-Instruct', 0.5, 'Крошечная, понимает русский. Учится даже на процессоре, если свободно около 3 ГБ.'),
    ('HuggingFaceTB/SmolLM2-360M-Instruct', 0.36, 'Маленькая, для слабых ПК (английский сильнее русского).'),
    ('Qwen/Qwen2.5-1.5B-Instruct', 1.5, 'Лёгкая, хорошо для телефона.'),
    ('Qwen/Qwen2.5-3B-Instruct', 3, 'Средняя для телефона, заметно умнее.'),
    ('meta-llama/Llama-3.2-3B-Instruct', 3.2, 'Llama 3.2 3B (нужен доступ на Hugging Face).'),
    ('Qwen/Qwen2.5-7B-Instruct', 7.6, 'Мощная 7B, лучший русский среди 7B.'),
    ('mistralai/Mistral-7B-Instruct-v0.3', 7.2, 'Mistral 7B.'),
    ('meta-llama/Llama-3.1-8B-Instruct', 8, 'Llama 3.1 8B (нужен доступ на Hugging Face).'),
    ('Qwen/Qwen2.5-14B-Instruct', 14.7, 'Большая 14B — для 16+ ГБ видеопамяти.'),
    ('Qwen/Qwen2.5-32B-Instruct', 32.5, 'Очень большая 32B — 24+ ГБ видеопамяти.'),
    ('Qwen/Qwen2.5-72B-Instruct', 72.7, 'Огромная 72B — серверные видеокарты или несколько GPU.'),
    ('meta-llama/Llama-3.1-70B-Instruct', 70.6, 'Llama 70B — несколько GPU / 48+ ГБ.'),
]

# Совпадает с backend/stability.py: CPU LoRA хранит замороженную базу в fp32 (4 байта на параметр).
# fp16 на процессоре PyTorch для обучения не используем — на части машин он даёт NaN.
FORMULA = {'full': [16.0, 1.5], 'lora': [2.2, 1.0], 'qlora': [0.55, 1.2], 'cpu': [4.0, 0.45],
           'vram_frac': 0.80, 'ram_frac': 0.72, 'cpu_max_b': 1.6}

def need_gb(b, method):
    """Оценка памяти (ГБ) на модель с b млрд параметров. cpu — свободная ОЗУ под LoRA fp32."""
    a, c = FORMULA[method]
    return b * a + c

def pick(b, vram, ram):
    # TrainingArguments/Trainer currently use DDP, not model sharding:
    # every GPU must hold a complete copy of the model. Use the least-free GPU,
    # never the sum of VRAM across cards, to avoid impossible recommendations.
    if vram > 0:
        for m in ('full', 'lora', 'qlora'):
            if need_gb(b, m) <= vram * FORMULA['vram_frac']:
                return m
    # RAM is the currently available memory, not installed physical RAM.
    # До 1.6B на процессоре ещё реально; крупнее — только если влезло в видеокарту.
    if b <= FORMULA['cpu_max_b'] and ram > 0 and need_gb(b, 'cpu') <= ram * FORMULA['ram_frac']:
        return 'cpu'
    return None

METHODS = {'full': 'Полное обучение (меняются все веса)', 'lora': 'LoRA (быстрые «насадки» к весам)',
           'qlora': 'QLoRA 4 бита (экономит видеопамять)', 'cpu': 'На процессоре (медленно, только маленькие)'}

def recommend(g, ram):
    # DDP replicates the model on every GPU. The weakest/free-memory-lowest
    # device determines whether a configuration fits.
    per_gpu = min((x.get('free_gb', x.get('vram_gb', 0)) for x in g), default=0)
    total = sum(x.get('vram_gb', 0) for x in g)
    out = []
    for mid, b, desc in CATALOG:
        m = pick(b, per_gpu, ram)
        out.append({'id': mid, 'params_b': b, 'desc': desc, 'method': m, 'method_ru': METHODS.get(m, 'Не хватит памяти на этом ПК — нужен мощнее'),
                    'need': {k: round(need_gb(b, k), 1) for k in METHODS}})
    from models_catalog import MODELS
    picks = []
    for m in MODELS:
        method = pick(m['params_b'], per_gpu, ram)
        picks.append({**m, 'method': method, 'method_ru': METHODS.get(method, 'Свободной памяти мало для этой модели'), 'fits': bool(method)})
    picks.sort(key=lambda r: (not r['fits'], -r['params_b']))
    return {'vram_total_gb': total, 'vram_per_gpu_free_gb': round(per_gpu, 1), 'models': out, 'multi_gpu': len(g) > 1,
            'picks': picks, 'formula': FORMULA}

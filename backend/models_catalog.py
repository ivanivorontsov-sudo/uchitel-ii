# Модели, которые можно скачать и дообучать без отдельного договора.
# Лицензия проверена по файлу LICENSE в репозитории Hugging Face (15.12.2026):
# SmolLM2-135M/360M — apache-2.0 в карточке; Qwen2.5 0.5B, 1.5B, 7B, 14B Instruct — текст Apache-2.0.
# Qwen2.5-3B-Instruct в этот список не входит: в репозитории Qwen Research License, не Apache.
MODELS = [
    {'id': 'HuggingFaceTB/SmolLM2-135M-Instruct', 'params_b': 0.135, 'approx_gb': 0.35,
     'license': 'Apache-2.0', 'url': 'https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct',
     'why': 'Самая лёгкая. Учится на процессоре почти на любом компьютере. Русский слабее английского.'},
    {'id': 'HuggingFaceTB/SmolLM2-360M-Instruct', 'params_b': 0.36, 'approx_gb': 0.8,
     'license': 'Apache-2.0', 'url': 'https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct',
     'why': 'Всё ещё маленькая, заметно способнее 135M. Хороша для слабого ПК без видеокарты.'},
    {'id': 'Qwen/Qwen2.5-0.5B-Instruct', 'params_b': 0.5, 'approx_gb': 1.1,
     'license': 'Apache-2.0', 'url': 'https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct',
     'why': 'Лучший русский среди крошечных. Дообучение на процессоре, если свободно около 3 ГБ.'},
    {'id': 'Qwen/Qwen2.5-1.5B-Instruct', 'params_b': 1.5, 'approx_gb': 3.2,
     'license': 'Apache-2.0', 'url': 'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct',
     'why': 'Уверенный русский при умеренном размере. Нужна видеокарта или много свободной памяти.'},
    {'id': 'Qwen/Qwen2.5-7B-Instruct', 'params_b': 7.6, 'approx_gb': 15.5,
     'license': 'Apache-2.0', 'url': 'https://huggingface.co/Qwen/Qwen2.5-7B-Instruct',
     'why': 'Сильная 7B на Apache-2.0. На 8–12 ГБ видеопамяти — QLoRA.'},
    {'id': 'Qwen/Qwen2.5-14B-Instruct', 'params_b': 14.7, 'approx_gb': 29.0,
     'license': 'Apache-2.0', 'url': 'https://huggingface.co/Qwen/Qwen2.5-14B-Instruct',
     'why': 'Большая открытая модель. Имеет смысл от 16 ГБ видеопамяти, лучше 24 ГБ, способом QLoRA.'},
]

_ALLOW = {
    'config.json', 'generation_config.json', 'tokenizer.json', 'tokenizer_config.json',
    'special_tokens_map.json', 'vocab.json', 'merges.txt', 'added_tokens.json',
    'chat_template.jinja', 'tokenizer.model', 'model.safetensors.index.json',
    'LICENSE', 'NOTICE', 'README.md',
}


def by_id(repo):
    for m in MODELS:
        if m['id'] == repo:
            return dict(m)
    return None


def wanted_files(names):
    """Какие файлы репозитория нужны, чтобы модель открылась офлайн. Лицензию сохраняем рядом с весами."""
    names = [n for n in names if n and '..' not in n.split('/') and not n.startswith('/')]
    has_st = any(n.endswith('.safetensors') for n in names)
    out = []
    for n in names:
        base = n.rsplit('/', 1)[-1]
        if has_st and (base.endswith('.bin') or base.endswith('.pt')):
            continue
        if n.endswith('.safetensors') or base in _ALLOW:
            out.append(n)
    return out

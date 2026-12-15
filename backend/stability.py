# Правила устойчивого обучения. Числа сверены с:
# - Karpathy nanoGPT: AdamW β=(0.9, 0.95), clip 1.0, cosine до 0.1·lr, fp32 на CPU, GradScaler только для fp16
#   (https://github.com/karpathy/nanoGPT/blob/master/train.py) и nanoGPT#167: fused AdamW + fp16 давал NaN
# - PyTorch AMP: scaler.step пропускает шаг с Inf/NaN, clip только после unscale
#   (https://docs.pytorch.org/docs/stable/notes/amp_examples.md)
# - PEFT QLoRA: bnb_4bit_compute_dtype = bf16, иначе fp32; не fp16. prepare_model_for_kbit_training обязателен
#   (https://github.com/huggingface/peft/blob/main/docs/source/developer_guides/quantization.md)
# - Hugging Face debugging: NaN чаще от fp16-переполнения и слишком большого lr; полный шаг ~2e-5, LoRA ~2e-4
#   (https://huggingface.co/docs/transformers/debugging)
# - Память Adam fp32 ≈ 16 байт/параметр (веса+град+m+v), LoRA замораживает базу
#   (Hu et al., LoRA, 2021; оценка активаций отдельно, поэтому здесь запас)
import math

# Маленькая модель: до 0.6 млрд параметров (Qwen 0.5B и SmolLM 360M входят, 1.5B — уже нет).
SMALL_PARAMS = 600_000_000
# Полное обучение на CPU: веса fp32 + градиент + Adam.
ADAM_CPU_BYTES = 20
SGD_CPU_BYTES = 10


def finite_number(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v)


def nonfinite_action(streak, lr):
    """Что делать после подряд идущих шагов с NaN/Inf. Шаг с NaN нельзя записывать в веса."""
    lr = float(lr)
    if streak >= 12:
        return {'abort': True, 'lr': max(lr * 0.5, 1e-6), 'fp32': True}
    return {'abort': False, 'lr': max(lr * 0.5, 1e-6) if streak % 3 == 0 else lr, 'fp32': streak >= 8}


def qlora_compute_dtype(bf16):
    """QLoRA считает матрицы в bf16. Если bf16 нет, только fp32: fp16 на 4-битных весах даёт NaN."""
    return 'bf16' if bf16 else 'fp32'


def min_warmup(steps, ratio=0.03):
    steps = int(steps or 0)
    if steps <= 1:
        return 0
    return max(1, int(steps * float(ratio or 0)))


def cap_lr(method, lr):
    lr = float(lr or 0)
    if lr <= 0:
        lr = 2e-5 if method == 'full' else 1e-4 if method == 'cpu' else 2e-4
    if method == 'full' and lr > 5e-5:
        return 2e-5
    if method == 'cpu' and lr > 2e-4:
        return 1e-4
    return lr


def collate_causal(features, pad_id):
    """Паддинг по длине, а не по равенству id. Иначе pad=eos затирает конец фразы и cross_entropy даёт NaN."""
    rows = [list(f.get('input_ids') or []) for f in features]
    if not rows or not any(rows):
        raise ValueError('пустой батч')
    width = max(len(r) for r in rows)
    pad_id = 0 if pad_id is None else int(pad_id)
    ids, labels, mask = [], [], []
    for r in rows:
        if len(r) < 1:
            r = [pad_id]
        n = width - len(r)
        ids.append(r + [pad_id] * n)
        labels.append(r + [-100] * n)
        mask.append([1] * len(r) + [0] * n)
    return {'input_ids': ids, 'labels': labels, 'attention_mask': mask}


def mix_counts(n_user, share_percent, cap):
    """Сколько строк взять из файлов пользователя и из открытого набора.

    Доля — процент выборки, который составляют ваши тексты. При 100% берётся всё, что есть в файлах,
    даже один короткий. При меньшей доле все ваши строки сохраняются, пока сумма не упрётся в cap,
    и дополняются открытым текстом так, чтобы доля сошлась.
    """
    cap = max(1, int(cap or 1))
    s = min(100, max(0, int(share_percent)))
    n_user = int(n_user or 0)
    if s <= 0:
        return 0, cap
    if n_user <= 0:
        raise ValueError('empty')
    if s >= 100:
        return n_user, 0
    share = s / 100.0
    n_base = int(round(n_user * (1.0 - share) / share))
    if n_user + n_base <= cap:
        return n_user, n_base
    n_keep = max(1, min(n_user, int(round(cap * share))))
    return n_keep, max(0, cap - n_keep)


def cycle_take(items, n):
    if n <= 0 or not items:
        return []
    return [items[i % len(items)] for i in range(int(n))]


def _gb(n):
    return n / (1024 ** 3)


def plan_finetune(params, ram_bytes, vram_bytes, cuda, bf16, method, max_len, batch, lr):
    """Подбор способа, который реально помещается. Маленькую модель не бросаем, пока влезает LoRA fp32."""
    params = max(0, int(params or 0))
    method = method if method in ('full', 'lora', 'qlora', 'cpu') else ('qlora' if cuda else 'cpu')
    ram_budget = int((ram_bytes or 0) * 0.72)
    vram_budget = int((vram_bytes or 0) * 0.80)
    seq = max(32, int(max_len or 512))
    bsz = max(1, int(batch or 1))

    def need(kind):
        if kind == 'full' and cuda:
            return params * 16 + int(1.5 * 1024 ** 3)
        if kind == 'full':
            return params * ADAM_CPU_BYTES + int(0.8 * 1024 ** 3)
        if kind == 'lora':
            return params * 2 + int(1.0 * 1024 ** 3)
        if kind == 'qlora':
            return int(params * 0.55) + int(1.2 * 1024 ** 3)
        return params * 4 + int(0.45 * 1024 ** 3)

    def room(kind):
        if kind == 'cpu' or (kind == 'full' and not cuda):
            return ram_budget
        return vram_budget if cuda else 0

    ladder = {
        'full': ['full', 'lora', 'qlora', 'cpu'] if cuda else ['full', 'cpu'],
        'lora': ['lora', 'qlora', 'cpu'] if cuda else ['cpu'],
        'qlora': ['qlora', 'cpu'] if cuda else ['cpu'],
        'cpu': ['cpu'],
    }[method]
    chosen = None
    note = ''
    if params == 0:
        chosen = 'cpu' if (not cuda or method == 'cpu') else ('lora' if method == 'lora' else 'qlora')
        note = 'Размер модели заранее неизвестен. Беру экономный режим, пачку 1 и короткие примеры, чтобы не занять всю память.'
    else:
        for kind in ladder:
            if kind in ('lora', 'qlora') and not cuda:
                continue
            budget = room('cpu' if kind == 'cpu' or (kind == 'full' and not cuda) else kind)
            if budget and need(kind) <= budget:
                chosen = kind
                break
    if chosen is None:
        cpu_need = _gb(need('cpu'))
        return {'fits': False, 'reason': (
            f'Маленькая модель тоже не помещается: для LoRA на процессоре нужно около {cpu_need:.1f} ГБ свободной памяти, '
            f'сейчас свободно {_gb(ram_bytes or 0):.1f} ГБ. Закройте лишние программы или скачайте SmolLM2-135M '
            f'(Apache-2.0) — она легче. Веса с NaN при нехватке памяти не пишутся.')}
    if chosen != method and params:
        names = {'full': 'полное обучение', 'lora': 'LoRA', 'qlora': 'QLoRA', 'cpu': 'LoRA на процессоре'}
        note = f'Запрошено «{names.get(method, method)}», но так модель не помещается. Беру {names[chosen]}, чтобы обучение дошло до конца.'
    if chosen == 'cpu':
        bsz = 1
        tight = params and ram_budget and need('cpu') > int(ram_budget * 0.85)
        seq = min(seq, 128 if tight else 256)
        if not note and seq < int(max_len or seq):
            note = f'На процессоре длина примера ограничена {seq} токенами: так активации не выталкивают систему в своп.'
    lr_out = cap_lr(chosen, lr)
    if lr_out < float(lr or lr_out) - 1e-12:
        extra = f'Скорость обучения снижена до {lr_out:.1e}: при большем шаге полный/процессорный прогон часто уходит в NaN.'
        note = (note + ' ' + extra).strip()
    return {
        'fits': True, 'method': chosen, 'max_len': int(seq), 'batch': int(bsz),
        'grad_ckpt': chosen in ('cpu', 'qlora') or (chosen == 'full' and params > 50_000_000),
        'lr': lr_out, 'qlora_compute': qlora_compute_dtype(bool(bf16)),
        'note': note, 'need_gb': round(_gb(need(chosen)), 2) if params else 0,
    }


def plan_pretrain(params, ram_bytes, cuda, bf16, max_len, batch, lr):
    """Полное предобучение. На CPU Adam заменяется на SGD, если второй момент не влезает."""
    params = max(0, int(params or 0))
    seq = max(8, int(max_len or 512))
    bsz = int(batch or 0)
    ram_budget = int((ram_bytes or 0) * 0.70)
    optim = 'adamw'
    note = ''
    if not cuda:
        adam = params * ADAM_CPU_BYTES
        sgd = params * SGD_CPU_BYTES
        if params and ram_budget and adam > ram_budget:
            if sgd <= ram_budget:
                optim = 'sgd'
                note = 'Adam не помещается в свободную память. Для этой модели беру SGD: весов и градиента достаточно, обучение не прерывается.'
            else:
                return {'fits': False, 'reason': (
                    f'Полное предобучение не запускаю: нужно около {_gb(sgd):.1f} ГБ даже с SGD, свободно {_gb(ram_bytes or 0):.1f} ГБ. '
                    'Возьмите модель меньше (10–50 млн) или LoRA во вкладке «Обучение».')}
        bsz = 1 if not bsz else min(bsz, 2)
        seq = min(seq, 128 if (params and ram_budget and adam > int(ram_budget * 0.5)) else 512)
    elif bsz < 0:
        bsz = 0
    return {
        'fits': True, 'optim': optim, 'max_len': int(seq), 'batch': int(bsz),
        'grad_ckpt': (not cuda) or params > 300_000_000,
        'fused_adam': bool(cuda and bf16),
        'amp': 'bf16' if cuda and bf16 else ('fp16' if cuda else 'fp32'),
        'lr': float(lr or 6e-4), 'note': note,
    }

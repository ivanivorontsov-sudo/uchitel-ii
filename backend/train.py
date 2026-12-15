# Дообучение модели. Запуск: python train.py <папка запуска> (там config.json).
# Многокарточно: accelerate launch train.py <папка>  (сформирует программа).
import sys, os, json, time, math, glob
RUN = sys.argv[1]
CFG = json.load(open(os.path.join(RUN, 'config.json'), encoding='utf-8'))
RANK0 = int(os.environ.get('LOCAL_RANK', '0')) == 0
def emit(**k):
    if RANK0: print(json.dumps(k, ensure_ascii=False), flush=True)
def log(t): emit(log=t)

import torch
import stability
from datasets import load_dataset
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, TrainerCallback)

method = CFG['method']; cuda = torch.cuda.is_available()
if method in ('lora', 'qlora') and not cuda:
    log('Видеокарта недоступна PyTorch — переключаюсь на LoRA на процессоре.'); method = 'cpu'
bf16 = cuda and torch.cuda.is_bf16_supported()

def ram_avail():
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception:
        return 0

def vram_avail():
    if not cuda: return 0
    try:
        free, _ = torch.cuda.mem_get_info()
        return int(free)
    except Exception:
        try: return int(torch.cuda.get_device_properties(0).total_memory * 0.8)
        except Exception: return 0

def estimate_params(path, cfg_obj):
    if os.path.isdir(path):
        total = 0
        for root, _, files in os.walk(path):
            for f in files:
                if f.endswith('.safetensors'):
                    total += os.path.getsize(os.path.join(root, f))
        if total > 1_000_000:
            return total // 2
    L = getattr(cfg_obj, 'num_hidden_layers', 0) or 0
    H = getattr(cfg_obj, 'hidden_size', 0) or 0
    I = getattr(cfg_obj, 'intermediate_size', 0) or 0
    V = getattr(cfg_obj, 'vocab_size', 0) or 0
    if L and H:
        return int((L * (4 * H * H + 3 * H * (I or 4 * H)) + V * H) * 1.15)
    return 0

log('Смотрю, поместится ли модель, и подбираю устойчивые настройки…')
try:
    mc = AutoConfig.from_pretrained(CFG['model'], trust_remote_code=CFG.get('trust_remote_code', False))
except Exception as e:
    raise SystemExit(f'Не удалось прочитать описание модели ({type(e).__name__}: {e}).')
params = estimate_params(CFG['model'], mc)
plan = stability.plan_finetune(params, ram_avail(), vram_avail(), cuda, bf16, method, int(CFG.get('max_len', 512)), int(CFG.get('batch', 1) or 1), float(CFG.get('lr', 2e-4)))
if not plan['fits']:
    raise SystemExit(plan['reason'])
if plan.get('note'):
    log(plan['note'])
if plan['method'] != method:
    method = plan['method']
CFG['batch'] = plan['batch']; CFG['max_len'] = plan['max_len']; CFG['lr'] = plan['lr']; CFG['grad_ckpt'] = plan['grad_ckpt']
if method == 'qlora' and cuda:
    import importlib.util
    if importlib.util.find_spec('bitsandbytes') is None:
        raise SystemExit('Для QLoRA не установлен bitsandbytes. Откройте «Окружение» и установите необязательный пакет bitsandbytes, затем повторите запуск.')
# QLoRA в fp16 нестабилен: считаем в bf16, а если его нет — в fp32. GradScaler для QLoRA не включаем.
fp16 = cuda and not bf16 and method != 'qlora'
dtype = torch.bfloat16 if bf16 else torch.float16 if fp16 else torch.float32
log(f"Модель: {CFG['model']}, метод: {method}, устройство: {torch.cuda.get_device_name(0) if cuda else 'процессор'}, точность: {'bf16' if bf16 and method != 'cpu' else 'fp16' if fp16 else 'fp32'}")
if not cuda:
    torch.set_num_threads(max(1, (os.cpu_count() or 2) - 1))

tok = AutoTokenizer.from_pretrained(CFG['model'], trust_remote_code=CFG.get('trust_remote_code', False))
if tok.pad_token is None: tok.pad_token = tok.eos_token
kw = dict(dtype=dtype if method != 'cpu' else torch.float32, low_cpu_mem_usage=True, trust_remote_code=CFG.get('trust_remote_code', False))
if method == 'qlora':
    from transformers import BitsAndBytesConfig
    compute = torch.bfloat16 if plan['qlora_compute'] == 'bf16' else torch.float32
    kw['dtype'] = compute
    kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=compute, bnb_4bit_use_double_quant=True)
    kw['device_map'] = {'': int(os.environ.get('LOCAL_RANK', 0))}
log('Загружаю модель (первый раз скачивается с Hugging Face, если её ещё нет на диске)…')
model = AutoModelForCausalLM.from_pretrained(CFG['model'], **kw)
model.config.use_cache = False
if method in ('lora', 'qlora', 'cpu'):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if method == 'qlora': model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=CFG.get('grad_ckpt', True))
    lc = LoraConfig(r=int(CFG.get('lora_r', 16)), lora_alpha=int(CFG.get('lora_alpha', 32)), lora_dropout=float(CFG.get('lora_dropout', 0.05)),
                    target_modules=CFG.get('target_modules') or 'all-linear', task_type='CAUSAL_LM')
    model = get_peft_model(model, lc)
    if CFG.get('grad_ckpt', True):
        try:
            if hasattr(model, 'enable_input_require_grads'): model.enable_input_require_grads()
            model.gradient_checkpointing_enable(); model.config.use_cache = False
        except Exception as e:
            log(f'Контрольные точки градиента недоступны ({type(e).__name__}) — учу без них.')
    tp = sum(p.numel() for p in model.parameters() if p.requires_grad); ap = sum(p.numel() for p in model.parameters())
    log(f'Обучаемых параметров: {tp/1e6:.2f} млн из {ap/1e6:.0f} млн ({100*tp/max(1, ap):.2f}%)')

ML = int(CFG.get('max_len', 512))
def fmt(ex):
    if ex.get('messages'):
        try:
            return tok.apply_chat_template(ex['messages'], tokenize=False)
        except Exception:
            return '\n'.join(f"{m['role']}: {m['content']}" for m in ex['messages']) + (tok.eos_token or '')
    return (ex.get('text') or '') + (tok.eos_token or '')
dataset_path = CFG.get('dataset')
if not dataset_path or not os.path.isfile(dataset_path):
    raise SystemExit(f'Файл обучающего набора не найден: {dataset_path!r}. Во вкладке «Данные» выберите или создайте JSONL-набор.')
try:
    ds = load_dataset('json', data_files=dataset_path, split='train')
except Exception as e:
    raise SystemExit(f'Не удалось прочитать набор данных ({type(e).__name__}: {e}). Проверьте JSONL: одна корректная запись на строку.')
if len(ds) == 0:
    raise SystemExit('Набор данных пуст. Добавьте примеры с полем text или messages.')
if CFG.get('max_examples'):
    ds = ds.select(range(min(len(ds), max(1, int(CFG['max_examples'])))))

def tokenize_ds(rows, length):
    mapped = rows.map(lambda b: tok([fmt(dict(zip(b, v))) for v in zip(*b.values())], truncation=True, max_length=length),
                      batched=True, remove_columns=rows.column_names)
    mapped = mapped.filter(lambda row: len(row.get('input_ids') or []) >= 2)
    return mapped

ds = tokenize_ds(ds, ML)
if len(ds) == 0:
    raise SystemExit('После токенизации не осталось обучающих примеров. Проверьте поля text/messages и содержимое файлов.')
log(f'Примеров для обучения: {len(ds)}, длина до {ML} токенов' + ('; будет отложенная проверка' if len(ds) >= 20 else '; набор мал — отдельной проверочной части нет'))

class Progress(TrainerCallback):
    def __init__(s): s.t0 = time.time()
    def on_log(s, args, state, control, logs=None, **k):
        logs = logs or {}; done = state.global_step / max(1, state.max_steps)
        el = time.time() - s.t0; eta = el / max(1e-6, done) * (1 - done) if done > 0 else 0
        loss, ev = logs.get('loss'), logs.get('eval_loss')
        if loss is not None and not stability.finite_number(loss): loss = None
        if ev is not None and not stability.finite_number(ev): ev = None
        if RANK0 and (loss is not None or ev is not None):
            with open(os.path.join(RUN, 'metrics.jsonl'), 'a', encoding='utf-8') as f:
                f.write(json.dumps({'step': state.global_step, 'loss': loss, 'eval_loss': ev}) + '\n')
        emit(progress=done, step=state.global_step, max_steps=state.max_steps, epoch=round(state.epoch or 0, 3),
             loss=loss, eval_loss=ev, lr=logs.get('learning_rate'), eta=int(eta),
             text=f'шаг {state.global_step} из {state.max_steps}')
    def on_step_end(s, args, state, control, **k):
        if os.path.exists(os.path.join(RUN, 'PAUSE')):
            control.should_save = True; control.should_training_stop = True
            log('Пауза: сохраняю контрольную точку…')
    def on_save(s, args, state, control, **k):
        log(f'Контрольная точка сохранена (шаг {state.global_step}).')

class CausalCollator:
    def __init__(s, pad_id): s.pad_id = pad_id
    def __call__(s, features):
        raw = stability.collate_causal(features, s.pad_id)
        return {k: torch.tensor(v) for k, v in raw.items()}

class SafeTrainer(Trainer):
    def __init__(s, *a, **k):
        super().__init__(*a, **k); s.nan_streak = 0
    def training_step(s, model, inputs, *a, **k):
        loss = super().training_step(model, inputs, *a, **k)
        bad = True
        try: bad = not torch.isfinite(loss.detach()).all().item()
        except Exception: bad = True
        if not bad:
            s.nan_streak = 0
            return loss
        s.nan_streak += 1
        model.zero_grad(set_to_none=True)
        act = stability.nonfinite_action(s.nan_streak, float(s.args.learning_rate))
        log(f'Шаг пропущен: loss стал NaN или Inf (серия {s.nan_streak}). Веса не обновляю.')
        if s.optimizer is not None and act['lr'] < float(s.args.learning_rate):
            for g in s.optimizer.param_groups: g['lr'] = act['lr']
            s.args.learning_rate = act['lr']
            log(f'Снижаю скорость обучения до {act["lr"]:.2e}.')
        if act['abort']:
            raise SystemExit('Обучение остановлено: несколько шагов подряд дали NaN. Сохранённые веса не должны быть испорчены. Уменьшите скорость или длину примера и запустите снова.')
        return torch.zeros((), device=getattr(loss, 'device', 'cpu'), dtype=torch.float32)

def finite_trainable(m):
    for p in m.parameters():
        if p.requires_grad and not torch.isfinite(p).all().item():
            return False
    return True

import inspect
_steps = int(CFG.get('max_steps', -1) or -1)
if _steps <= 0:
    _steps = math.ceil(len(ds) / max(1, int(CFG.get('batch', 1)) * int(CFG.get('grad_accum', 4)))) * float(CFG.get('epochs', 1))
A = dict(
    output_dir=os.path.join(RUN, 'checkpoints'), num_train_epochs=float(CFG.get('epochs', 1)), max_steps=int(CFG.get('max_steps', -1) or -1),
    per_device_train_batch_size=int(CFG.get('batch', 1)), gradient_accumulation_steps=int(CFG.get('grad_accum', 4)),
    learning_rate=float(CFG.get('lr', 2e-4)), lr_scheduler_type=CFG.get('scheduler', 'cosine'), warmup_steps=stability.min_warmup(_steps, CFG.get('warmup', 0.03)),
    weight_decay=float(CFG.get('weight_decay', 0.0)), logging_steps=int(CFG.get('log_steps', 1)), save_steps=int(CFG.get('save_steps', 50)),
    save_total_limit=3, bf16=bf16 and method != 'cpu', fp16=fp16, use_cpu=not cuda,
    gradient_checkpointing=bool(CFG.get('grad_ckpt', True)),
    max_grad_norm=float(CFG.get('max_grad_norm', 1.0)),
    eval_strategy='steps' if len(ds) >= 20 else 'no', eval_steps=int(CFG.get('save_steps', 50)), report_to=[], seed=int(CFG.get('seed', 42)),
    optim='paged_adamw_8bit' if method == 'qlora' else 'adamw_torch', dataloader_num_workers=0, dataloader_pin_memory=bool(cuda),
    disable_tqdm=True, remove_unused_columns=False, logging_nan_inf_filter=False,
    deepspeed=CFG.get('deepspeed') or None)
_ok = set(inspect.signature(TrainingArguments.__init__).parameters)

def make_trainer(rows):
    args = TrainingArguments(**{k: v for k, v in A.items() if k in _ok})
    sp = rows.train_test_split(test_size=max(1, min(len(rows) - 1, int(len(rows) * 0.05))), seed=42) if len(rows) >= 20 else None
    return SafeTrainer(model=model, args=args, train_dataset=sp['train'] if sp else rows, eval_dataset=sp['test'] if sp else None,
                       data_collator=CausalCollator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id or 0),
                       callbacks=[Progress()]), sp

tr, split = make_trainer(ds)
ck = sorted(glob.glob(os.path.join(RUN, 'checkpoints', 'checkpoint-*')), key=lambda p: int(p.rsplit('-', 1)[1]))
if ck and CFG.get('resume', True):
    log(f'Продолжаю с контрольной точки {os.path.basename(ck[-1])}')
log('Обучение началось.')

def is_oom(e):
    if isinstance(e, MemoryError): return True
    oom_t = getattr(getattr(torch, 'cuda', None), 'OutOfMemoryError', None)
    if oom_t and isinstance(e, oom_t): return True
    return 'out of memory' in str(e).lower()

def shrink():
    if int(CFG.get('batch', 1)) > 1:
        CFG['batch'] = max(1, int(CFG['batch']) // 2); CFG['grad_accum'] = int(CFG.get('grad_accum', 4)) * 2
        A.update(per_device_train_batch_size=CFG['batch'], gradient_accumulation_steps=CFG['grad_accum'])
        log(f"Не хватило памяти — уменьшаю пачку до {CFG['batch']} (накопление {CFG['grad_accum']}).")
        return False
    if int(CFG.get('max_len', ML)) > 64:
        CFG['max_len'] = max(64, int(CFG['max_len']) // 2)
        log(f"Не хватило памяти — укорачиваю примеры до {CFG['max_len']} токенов и токенизирую заново.")
        return True
    return None

try:
    tr.train(resume_from_checkpoint=ck[-1] if ck and CFG.get('resume', True) else None)
except (MemoryError, RuntimeError) as e:
    if not is_oom(e): raise
    if cuda: torch.cuda.empty_cache()
    retok = shrink()
    if retok is None:
        raise SystemExit('Не хватило памяти даже на пачке 1 и коротких примерах. Выберите модель меньше, например SmolLM2-135M.')
    json.dump(CFG, open(os.path.join(RUN, 'config.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    rows = tokenize_ds(load_dataset('json', data_files=dataset_path, split='train'), int(CFG['max_len'])) if retok else (split['train'] if split else ds)
    if retok and len(rows) == 0:
        raise SystemExit('После укорачивания не осталось примеров длиннее одного токена.')
    tr, split = make_trainer(rows)
    ck = sorted(glob.glob(os.path.join(RUN, 'checkpoints', 'checkpoint-*')), key=lambda p: int(p.rsplit('-', 1)[1]))
    try: tr.train(resume_from_checkpoint=ck[-1] if ck else None)
    except (MemoryError, RuntimeError) as e2:
        if not is_oom(e2): raise
        raise SystemExit('Не хватило памяти и после уменьшения пачки. Выберите модель меньше или QLoRA.')
if os.path.exists(os.path.join(RUN, 'PAUSE')):
    emit(paused=True); log('Обучение на паузе. Нажмите «Продолжить», чтобы продолжить с этого места.'); sys.exit(0)
if not finite_trainable(model):
    raise SystemExit('В обучаемых весах появился NaN. Результат не сохранён, чтобы не записать испорченную модель.')
if RANK0:
    dst = os.path.join(RUN, 'adapter' if method != 'full' else 'full')
    tr.save_model(dst); tok.save_pretrained(dst)
    log(f'Обучение завершено. Результат: {dst}'); emit(done=True, progress=1.0, result={'path': dst})

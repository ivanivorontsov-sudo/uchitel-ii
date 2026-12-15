# Фоновые задачи «Учитель ИИ». Запуск: python tasks.py <вид> <json-файл параметров>.
# Пишут в stdout строки JSON: {"log": "..."} / {"progress": 0..1, "text": "..."} / {"result": {...}}
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, hashlib, zipfile, re, io, glob, shutil, csv, unicodedata, subprocess, urllib.request, urllib.parse
from common import DIRS, free_gb, human, child_env, decode

def emit(**k):
    print(json.dumps(k, ensure_ascii=False), flush=True)

def log(t): emit(log=t)

# ---------- скачивание с докачкой ----------
def http_download(url, dest, sha256=None, attempts=3):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + '.part'
    for a in range(1, attempts + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        req = urllib.request.Request(url, headers={'User-Agent': 'UchitelII/1.0', **({'Range': f'bytes={have}-'} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if have and r.status != 206:
                    log('Сервер не поддерживает докачку — начинаю заново'); have = 0
                total = int(r.headers.get('Content-Length') or 0) + have
                if total and free_gb(os.path.dirname(dest)) * 1e9 < (total - have) * 1.05 + 1e9:
                    raise SystemExit(f'Мало места на диске: нужно {human(total - have)}, свободно {free_gb(os.path.dirname(dest)):.1f} ГБ')
                log(f'Скачиваю {url} ({human(total) if total else "размер неизвестен"}){", продолжаю с " + human(have) if have else ""}')
                with open(part, 'ab' if have else 'wb') as f:
                    done, t0, last = have, time.time(), 0
                    while True:
                        b = r.read(1 << 20)
                        if not b: break
                        f.write(b); done += len(b)
                        if time.time() - last > 1:
                            last = time.time(); sp = (done - have) / max(1e-3, last - t0)
                            emit(progress=done / total if total else 0, text=f'{human(done)} из {human(total) if total else "?"}, {human(sp)}/с')
            if total and os.path.getsize(part) < total:
                raise IOError('файл скачался не полностью')
            break
        except SystemExit:
            raise
        except Exception as e:
            log(f'Ошибка скачивания (попытка {a} из {attempts}): {e}')
            if a == attempts:
                raise SystemExit('Не удалось скачать. Файл недокачан сохранён, можно продолжить позже той же кнопкой.')
            time.sleep(3 * a)
    if sha256:
        log('Проверяю контрольную сумму SHA-256…')
        h = hashlib.sha256()
        with open(part, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
        if h.hexdigest().lower() != sha256.strip().lower():
            os.remove(part); raise SystemExit('Контрольная сумма не совпала — файл испорчен и удалён.')
        log('Контрольная сумма совпала.')
    os.replace(part, dest)
    return dest

def t_download(p):
    url = p['url'].strip()
    name = p.get('name') or os.path.basename(urllib.parse.urlparse(url).path) or 'download.bin'
    name = re.sub(r'[^A-Za-z0-9._-]', '_', name)
    dest = http_download(url, os.path.join(DIRS['downloads'], name), p.get('sha256'))
    if zipfile.is_zipfile(dest) and p.get('extract', True):
        out = dest + '_files'; log('Распаковываю архив…')
        with zipfile.ZipFile(dest) as z:
            z.extractall(out)
        dest = out
    elif re.search(r'\.(tar(\.gz|\.xz|\.bz2)?|tgz)$', dest) and p.get('extract', True):
        import tarfile; out = dest + '_files'; log('Распаковываю архив…')
        with tarfile.open(dest) as t: t.extractall(out, filter='data')
        dest = out
    emit(result={'path': dest}); log(f'Готово: {dest}')

def t_hfdata(p):
    from datasets import load_dataset
    rid, split, limit = p['repo'].strip(), p.get('split') or 'train', int(p.get('limit') or 0)
    log(f'Открываю набор {rid} (потоково, без скачивания целиком)…')
    ds = load_dataset(rid, p.get('config') or None, split=split, streaming=True)
    out = os.path.join(DIRS['downloads'], re.sub(r'[^A-Za-z0-9._-]', '_', rid) + f'_{split}.jsonl')
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for row in ds:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n'); n += 1
            if n % 500 == 0:
                emit(progress=n / limit if limit else 0, text=f'{n} записей')
                if free_gb() < 2: log('На диске меньше 2 ГБ — останавливаюсь.'); break
            if limit and n >= limit: break
    log(f'Сохранено {n} записей в {out}'); emit(result={'path': out, 'rows': n})

# ---------- подготовка данных ----------
TEXT_EXT = {'.txt', '.md', '.markdown', '.rst', '.html', '.htm', '.py', '.js', '.cs', '.pon', '.log'}
def read_text_file(path):
    raw = open(path, 'rb').read()
    return decode(raw)

def extract(path):
    """Возвращает список ('text', str) или ('chat', [messages])."""
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in TEXT_EXT:
            t = read_text_file(path)
            if ext in ('.html', '.htm'): t = re.sub(r'<script.*?</script>|<style.*?</style>|<[^>]+>', ' ', t, flags=re.S)
            return [('text', t)]
        if ext == '.pdf':
            from pypdf import PdfReader
            return [('text', '\n'.join((pg.extract_text() or '') for pg in PdfReader(path).pages))]
        if ext == '.docx':
            import docx
            return [('text', '\n'.join(p.text for p in docx.Document(path).paragraphs))]
        if ext in ('.json', '.jsonl'):
            rows = []
            txt = read_text_file(path)
            if ext == '.jsonl' or not txt.lstrip().startswith(('[', '{')):
                for l in txt.splitlines():
                    l = l.strip()
                    if l:
                        try: rows.append(json.loads(l))
                        except Exception: pass
            else:
                d = json.loads(txt); rows = d if isinstance(d, list) else d.get('data', [d]) if isinstance(d, dict) else []
            return [r for r in (row_to_item(x) for x in rows) if r]
        if ext in ('.csv', '.tsv'):
            txt = read_text_file(path)
            rd = csv.DictReader(io.StringIO(txt), delimiter='\t' if ext == '.tsv' else ',')
            return [r for r in (row_to_item(x) for x in rd) if r]
        if ext == '.zip':
            out = os.path.join(DIRS['tmp'], 'unz_' + hashlib.md5(path.encode()).hexdigest()[:8])
            with zipfile.ZipFile(path) as z: z.extractall(out)
            return [x for f in walk(out) for x in extract(f)]
    except Exception as e:
        log(f'Не удалось прочитать {os.path.basename(path)}: {e}')
    return []

PAIRS = [('instruction', 'output'), ('prompt', 'response'), ('question', 'answer'), ('input', 'output'), ('prompt', 'completion'), ('query', 'response'), ('вопрос', 'ответ')]
def row_to_item(r):
    if not isinstance(r, dict):
        return ('text', str(r)) if r else None
    low = {str(k).lower(): v for k, v in r.items()}
    for key in ('messages', 'conversations', 'conversation'):
        m = low.get(key)
        if isinstance(m, list) and m and isinstance(m[0], dict):
            msgs = []
            for x in m:
                role = x.get('role') or x.get('from') or 'user'; content = x.get('content') or x.get('value') or ''
                role = {'human': 'user', 'gpt': 'assistant', 'bot': 'assistant', 'model': 'assistant'}.get(role, role)
                msgs.append({'role': role, 'content': str(content)})
            return ('chat', msgs)
    for a, b in PAIRS:
        if low.get(a) and low.get(b):
            q = str(low[a]); 
            if a == 'instruction' and low.get('input'): q += '\n\n' + str(low['input'])
            return ('chat', [{'role': 'user', 'content': q}, {'role': 'assistant', 'content': str(low[b])}])
    for k in ('text', 'content', 'body', 'текст'):
        if low.get(k): return ('text', str(low[k]))
    vals = [str(v) for v in r.values() if isinstance(v, str)]
    return ('text', '\n'.join(vals)) if vals else None

def walk(p):
    if os.path.isfile(p): yield p; return
    for root, _, files in os.walk(p):
        for f in sorted(files): yield os.path.join(root, f)

def clean(t):
    t = unicodedata.normalize('NFC', t).replace('\r\n', '\n').replace('\u00a0', ' ')
    t = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]', '', t)
    t = re.sub(r'[ \t]+', ' ', t); t = re.sub(r'\n{3,}', '\n\n', t)
    return t.strip()

def chunks(t, size, overlap):
    paras, cur, out = re.split(r'\n\s*\n', t), '', []
    for para in paras:
        while len(para) > size:
            out.append((cur + '\n\n' + para[:size]).strip() if cur else para[:size]); cur = ''; para = para[size - overlap:]
        if len(cur) + len(para) + 2 > size and cur:
            out.append(cur); cur = cur[-overlap:] + '\n\n' + para if overlap else para
        else:
            cur = (cur + '\n\n' + para) if cur else para
    if cur.strip(): out.append(cur)
    return out

def _base_rows(kind, n):
    """Открытый текст, которым добивается доля, не занятая файлами пользователя."""
    if kind in ('', 'none') or n <= 0: return []
    if kind == 'builtin':
        from builtin_corpus import items
        return items()
    import sources as S
    acc = []
    def _emit(**k):
        if k.get('log'): log(k['log'])
    try:
        if kind == 'gutenberg':
            for t in S.gutenberg_texts({'ids': '1342,11,1661'}, _emit):
                t = S.clean(t)
                if len(t) >= 80: acc.append({'text': t[:6000]})
                if len(acc) >= n: break
        elif kind == 'fineweb2_ru':
            spec = {'repo': 'HuggingFaceFW/fineweb-2', 'config': 'rus_Cyrl', 'field': 'text', 'split': 'train'}
            for t in S.hf_texts(spec, _emit):
                t = S.clean(t)
                if len(t) < 80: continue
                acc.append({'text': t[:6000]})
                if len(acc) >= n: break
        else:
            log('Неизвестный открытый источник, беру встроенные тексты.')
            return _base_rows('builtin', n)
    except Exception as e:
        log(f'Источник {kind} не открылся ({type(e).__name__}: {e}).')
        return []
    return acc

def t_prepare(p):
    import stability
    sources = [s for s in p['sources'] if str(s).strip()]
    size, overlap, minlen = int(p.get('chunk', 1500)), int(p.get('overlap', 150)), int(p.get('min_len', 40))
    mode = p.get('mode', 'auto')  # auto | text | chat
    name = re.sub(r'[^A-Za-z0-9._-]', '_', p.get('name') or 'dataset')
    out_dir = os.path.join(DIRS['datasets'], name); os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'train.jsonl')
    files = [f for s in sources for f in walk(s.strip().strip('"'))]
    log(f'Найдено файлов: {len(files)}')
    seen, stats = set(), {'files': len(files), 'texts': 0, 'chats': 0, 'dupes': 0, 'short': 0}
    user_items = []
    for i, path in enumerate(files):
        emit(progress=i / max(1, len(files)), text=os.path.basename(path))
        for kind, val in extract(path):
            if kind == 'text':
                pieces = chunks(clean(val), size, overlap)
                if mode == 'chat':
                    log('Обычный текст нельзя превратить в диалог без вопросов — сохраняю как текст.')
                items = [{'text': c} for c in pieces]
            else:
                msgs = [{'role': m['role'], 'content': clean(m['content'])} for m in val]
                items = [{'messages': msgs}] if mode != 'text' else [{'text': '\n\n'.join(m['content'] for m in msgs)}]
            for it in items:
                s = it.get('text') or ' '.join(m['content'] for m in it['messages'])
                if len(s) < minlen: stats['short'] += 1; continue
                h = hashlib.sha1(re.sub(r'\W+', '', s.lower()).encode()).hexdigest()
                if h in seen: stats['dupes'] += 1; continue
                seen.add(h); user_items.append(it)
                stats['texts' if 'text' in it else 'chats'] += 1
    share = int(p.get('share', 100) if p.get('share') is not None else 100)
    cap = max(1, int(p.get('cap', 2000) or 2000))
    base_kind = (p.get('base') or 'builtin').strip()
    try:
        n_user, n_base = stability.mix_counts(len(user_items), share, cap)
    except ValueError:
        raise SystemExit('В файлах не нашлось текста. Добавьте файл или поставьте долю ваших текстов 0 — тогда выборка будет только из открытого набора.')
    chosen = user_items[:n_user]
    if n_user < len(user_items):
        log(f'Ваших фрагментов {len(user_items)}, в выборку беру {n_user}, чтобы доля {share}% уложилась в лимит {cap}.')
    base_rows = []
    if n_base:
        raw = _base_rows(base_kind, n_base)
        if not raw and base_kind != 'builtin':
            log('Беру встроенные открытые тексты вместо недоступного источника.')
            raw = _base_rows('builtin', n_base)
        base_rows = stability.cycle_take(raw, n_base)
        if raw and len(raw) < n_base:
            log('Открытого текста меньше, чем нужно для этой доли, поэтому он повторяется. Для большого набора выберите FineWeb-2.')
    rows = chosen + base_rows
    if not rows:
        raise SystemExit('Выборка пустая. Добавьте файлы или откройте доступ к открытому источнику.')
    with open(out, 'w', encoding='utf-8') as f:
        for it in rows:
            f.write(json.dumps(it, ensure_ascii=False) + '\n')
    stats['user'] = len(chosen); stats['base'] = len(base_rows); stats['share'] = share; stats['rows'] = len(rows)
    preview = rows[:5]
    json.dump({'stats': stats, 'sources': sources, 'chunk': size, 'share': share, 'base': base_kind if n_base else 'none'}, open(os.path.join(out_dir, 'info.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    pct = (100 * len(chosen) / len(rows)) if rows else 0
    log(f"Готово: в выборке {len(rows)} примеров, ваши тексты — {pct:.0f}% ({len(chosen)}), открытый текст — {len(base_rows)}. Повторов убрано {stats['dupes']}, коротких отброшено {stats['short']}.")
    emit(result={'path': out, 'stats': stats, 'preview': preview})

# ---------- llama.cpp ----------
def gh_json(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'UchitelII'}), timeout=60) as r:
        return json.load(r)

def t_install_llama(p):
    from envcheck import choose_llama_asset
    d = os.path.join(DIRS['tools'], 'llama.cpp'); os.makedirs(d, exist_ok=True)
    base = 'https://github.com/ggml-org/llama.cpp/releases'
    windows = os.name == 'nt'
    tag = (p.get('tag') or '').strip()
    if not tag:
        try:   # /releases/latest не включает часть предрелизов, но файл nightly-tag.txt обычно есть
            with urllib.request.urlopen(urllib.request.Request(base + '/latest/download/nightly-tag.txt', headers={'User-Agent': 'UchitelII/1.3'}), timeout=60) as r:
                tag = r.read().decode().strip()
        except Exception as e:
            log(f'Файл версии недоступен ({e}). Смотрю список релизов.')
    z = None
    if tag:
        an = f'llama-{tag}-bin-win-cpu-x64.zip' if windows else f'llama-{tag}-bin-ubuntu-x64.tar.gz'
        try:
            log(f'Версия llama.cpp: {tag}')
            z = http_download(f'{base}/download/{tag}/{an}', os.path.join(DIRS['downloads'], an))
        except SystemExit as e:
            log(str(e) + ' Ищу подходящий файл в последних релизах.')
            z = None
    if z is None:
        rels = gh_json('https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8')
        picked = None
        for rel in rels:
            name = choose_llama_asset([a.get('name') for a in rel.get('assets') or []], windows)
            if not name: continue
            url = next(a['browser_download_url'] for a in rel['assets'] if a.get('name') == name)
            tag = rel.get('tag_name') or tag
            log(f'Беру {name}')
            picked = http_download(url, os.path.join(DIRS['downloads'], name))
            break
        if not picked:
            raise SystemExit('Не нашёл CPU-сборку llama.cpp для этой системы. Проверьте интернет и повторите.')
        z = picked
        an = os.path.basename(z)
    if an.endswith('.zip'):
        with zipfile.ZipFile(z) as zz: zz.extractall(os.path.join(d, 'bin'))
    else:
        import tarfile
        with tarfile.open(z) as t: t.extractall(os.path.join(d, 'bin'), filter='tar')
    if os.name != 'nt':
        for f in glob.glob(os.path.join(d, 'bin', '**', 'llama-*'), recursive=True): os.chmod(f, 0o755)
    src = http_download(f'https://codeload.github.com/ggml-org/llama.cpp/zip/refs/tags/{tag}', os.path.join(DIRS['downloads'], f'llama.cpp-src-{tag}.zip'))
    with zipfile.ZipFile(src) as zz:
        for m in zz.namelist():   # нужны только конвертер и gguf-py
            if re.search(r'(^|/)(convert_hf_to_gguf\.py|convert_lora_to_gguf\.py)$', m) or '/gguf-py/' in m or '/conversion/' in m:
                zz.extract(m, os.path.join(d, 'src'))
    log('llama.cpp установлен.'); emit(result={'tag': tag})

# ---------- результат ----------
def t_merge(p):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    run = p['run']; cfg = json.load(open(os.path.join(run, 'config.json'), encoding='utf-8'))
    out = os.path.join(run, 'merged')
    adapter = os.path.join(run, 'adapter')
    if cfg['method'] == 'full':
        log('Полное обучение: веса уже целиком в папке full.'); emit(result={'path': os.path.join(run, 'full')}); return
    log('Загружаю базовую модель в полной точности (для слияния нужна оперативка ≈ 2× размера модели)…')
    base = AutoModelForCausalLM.from_pretrained(cfg['model'], dtype=torch.float16 if torch.cuda.is_available() else torch.float32, low_cpu_mem_usage=True)
    log('Вливаю LoRA в веса…'); emit(progress=0.5, text='слияние')
    m = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    m.save_pretrained(out, safe_serialization=True, max_shard_size='2GB')
    AutoTokenizer.from_pretrained(adapter).save_pretrained(out)
    log(f'Объединённая модель сохранена: {out}'); emit(result={'path': out})

def t_gguf(p):
    from envcheck import llama_tools
    q, conv = llama_tools()
    if not conv: raise SystemExit('Нет llama.cpp. Откройте «Окружение» и нажмите «Установить» у llama.cpp.')
    src, qt = p['model_dir'], p.get('quant', 'Q4_K_M')
    name = re.sub(r'[^A-Za-z0-9._-]', '_', p.get('name') or os.path.basename(os.path.dirname(src.rstrip('/\\'))))
    os.makedirs(DIRS['exports'], exist_ok=True)
    f16 = os.path.join(DIRS['exports'], f'{name}-f16.gguf')
    env = child_env(); env['PYTHONPATH'] = os.path.join(os.path.dirname(conv), 'gguf-py') + os.pathsep + env.get('PYTHONPATH', '')
    def sh(cmd, what):
        log(what)
        pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        for line in pr.stdout:
            l = decode(line).rstrip()
            if l: emit(log='  ' + l[-300:])
        if pr.wait() != 0: raise SystemExit(f'{what} — ошибка (код {pr.returncode}). Подробности выше.')
    # встроенный Python не читает PYTHONPATH — подключаем gguf-py и conversion из llama.cpp явно
    boot = ('import sys,runpy;c=sys.argv[1];d=__import__("os").path.dirname(c);sys.path[:0]=[d,d+"/gguf-py"];'
            'sys.argv=sys.argv[1:];import os\n'
            # SentencePiece-токенизатор у Qwen-MoE (своя модель): llama.cpp по умолчанию ждёт BPE Qwen — берём ветку SentencePiece
            'if os.path.exists(os.path.join(sys.argv[1],"tokenizer.model")):\n'
            ' try:\n  import conversion.qwen as q;q.Qwen2MoeModel.set_vocab=q.Qwen2Model.set_vocab\n except Exception: pass\n'
            'runpy.run_path(c,run_name="__main__")')
    sh([sys.executable, '-c', boot, conv, src, '--outfile', f16, '--outtype', 'f16'], 'Конвертирую в GGUF (f16)…')
    emit(progress=0.6, text='сжатие')
    final = f16
    if qt and qt.upper() != 'F16':
        if not q: raise SystemExit('Нет llama-quantize — переустановите llama.cpp в «Окружении».')
        final = os.path.join(DIRS['exports'], f'{name}-{qt}.gguf')
        sh([q, f16, final, qt], f'Сжимаю до {qt}…'); os.remove(f16)
    log(f'Готово: {final} ({human(os.path.getsize(final))}). Этот файл можно открыть в приложении «мини-ИИ» на телефоне.')
    emit(result={'path': final, 'size': os.path.getsize(final)})

def _run_cmd(cmd):
    log('> ' + ' '.join(cmd[3:]))
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=child_env(), creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    for line in pr.stdout:
        l = decode(line).rstrip()
        if l: emit(log='  ' + l[-300:])
    return pr.wait() == 0

def t_pip(p):
    plan = p.get('plan') or [{'cmd': c, 'fallbacks': [], 'optional': False} for c in p.get('cmds', [])]
    for step in plan:
        ok = False
        for cmd in [step['cmd']] + list(step.get('fallbacks') or []):
            if _run_cmd(cmd):
                ok = True; break
            log('Не вышло, пробую другой источник через 5 секунд…'); time.sleep(5)
        if ok: continue
        if step.get('optional'):
            log('Необязательный пакет пропущен. Обучение на процессоре и обычный LoRA работают без него.'); continue
        raise SystemExit('Установка не удалась (подробности выше). Проверьте интернет и нажмите ещё раз.')
    log('Установлено. Нажмите «Проверить снова».'); emit(result={})


# ---------- Ivan GPT и свои модели ----------
def _mdir(name): 
    d = os.path.join(DIRS['models'], re.sub(r'[^A-Za-z0-9._-]', '_', name)); return d
def _verify_ivan(src, tok, out):
    import torch, ivangpt as I
    sd, c, _ = I.load_ivan(src, tok)
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=os.path.join(out, 'tokenizer.model'))
    ids = [sp.encode('Человек: Привет! Расскажи про Москву.\nИИ: Москва — столица России, крупнейший город страны.')]
    r = I.compare(I.hf_logits(out, ids), I.ivan_reference(sd, c)(torch.tensor(ids)))
    log(f"Проверка переноса: макс. разница логитов {r['max_abs']:.2e}, совпадение лучшего токена {r['argmax_same']*100:.0f}%")
    if r['max_abs'] > 1e-3 or r['argmax_same'] < 1: raise SystemExit('Перенос неточный — модель не сохранена как рабочая.')
    return r
def t_ivan_import(p):
    """Скачанные файлы релиза (apk/zip/safetensors) или выбранная папка → модель HF (Llama или Qwen2) с проверкой логитов."""
    import ivangpt as I
    arch = p.get('arch', 'llama'); src = p['src']; tok = p.get('tok')
    out = _mdir(p.get('name') or f'ivan-gpt-{p.get("tag","local")}-{arch}')
    log(f'Переношу Ivan GPT в {I.ARCHS[arch]["name"]} без потерь…'); emit(progress=0.2, text='перенос')
    I.convert_ivan(src, out, arch, tok_path=tok)
    emit(progress=0.7, text='проверка'); r = _verify_ivan(src, tok, out)
    log(f'Готово: {out}'); emit(result={'path': out, 'check': r})
def t_grow(p):
    import ivangpt as I
    out = _mdir(p['name']); log('Увеличиваю модель с сохранением её знаний…')
    r = I.grow(p['src'], out, layers=p.get('layers'), dim=p.get('dim'), hidden=p.get('hidden'), heads=p.get('heads'), ctx=p.get('ctx'))
    emit(progress=0.8, text='проверка')
    chk = _same_function(p['src'], out); r['check'] = chk
    log(f"Было {r['params_before']/1e6:.1f} млн параметров, стало {r['params_after']/1e6:.1f} млн. Loss на проверочном тексте: до {chk['loss_before']:.4f}, после {chk['loss_after']:.4f}.")
    emit(result={'path': out, **r})
def _same_function(a, b):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tk = AutoTokenizer.from_pretrained(a)
    x = tk('Москва — столица России. Человек: Как дела?\nИИ: Хорошо, спасибо! Река Волга впадает в Каспийское море.', return_tensors='pt')['input_ids']
    res = {}
    for k, d in (('before', a), ('after', b)):
        m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
        with torch.no_grad(): o = m(x); res[k] = o.logits; res['loss_' + k] = float(torch.nn.functional.cross_entropy(o.logits[0, :-1], x[0, 1:]))
        del m
    res['max_abs'] = float((res.pop('before') - res.pop('after')).abs().max()); return res
def t_upcycle(p):
    import ivangpt as I
    out = _mdir(p['name']); log('Превращаю плотную модель в смесь экспертов (MoE)…')
    r = I.upcycle(p['src'], out, experts=int(p.get('experts', 8)), topk=int(p.get('topk', 2)), noise=float(p.get('noise', 0.01)))
    chk = _same_function(p['src'], out); r['check'] = chk
    log(f"Всего параметров {r['params_total']/1e6:.1f} млн, активных на токен {r['params_active']/1e6:.1f} млн. Loss до {chk['loss_before']:.4f}, после {chk['loss_after']:.4f}.")
    emit(result={'path': out, **r})
def t_new_model(p):
    import ivangpt as I
    out = _mdir(p['name']); tk = p.get('tokenizer', 'ivan')
    if tk == 'train':
        import sources as S
        tdir = os.path.join(out, '_tok'); log(f'Обучаю токенизатор на ваших данных (словарь {p.get("vocab", 16000)})…')
        def texts():
            for path in p['datasets']:
                for l in open(path, encoding='utf-8'):
                    d = json.loads(l); yield d.get('text') or '\n'.join(m['content'] for m in d.get('messages', []))
        I.train_tokenizer(texts(), tdir, int(p.get('vocab', 16000))); tok_dir = tdir
    elif tk == 'qwen':
        tok_dir = 'Qwen/Qwen2.5-0.5B'; log('Беру токенизатор Qwen (словарь 151 тыс.; первый раз скачивается с Hugging Face).')
    else:
        tok_dir = p.get('ivan_dir') or (sorted(glob.glob(os.path.join(DIRS['models'], 'ivan-gpt-*')) or [None])[0])
        if not tok_dir: raise SystemExit('Сначала скачайте Ivan GPT (нужен её токенизатор) или выберите другой токенизатор.')
    s = p['size']; emit(progress=0.4, text='создаю скелет')
    n = I.new_model(out, p['arch'], int(s['layers']), int(s['dim']), int(s['hidden']), int(s['heads']), int(s.get('kv_heads') or s['heads']),
                    int(p.get('ctx', 1024)), tok_dir, experts=int(p.get('experts', 8)), topk=int(p.get('topk', 2)))
    if os.path.isdir(os.path.join(out, '_tok')): shutil.rmtree(os.path.join(out, '_tok'))
    log(f'Скелет создан: {n/1e6:.1f} млн параметров со случайными весами — {out}'); emit(result={'path': out, 'params': n})
def t_tokenize(p):
    import sources as S
    out = p.get('out') or os.path.join(DIRS['datasets'], '_bin', re.sub(r'[^A-Za-z0-9._-]', '_', os.path.basename(p['model'].rstrip('/\\'))) + '_' + hashlib.sha1('|'.join(p['datasets']).encode()).hexdigest()[:8])
    log('Токенизирую данные в .bin (несколько процессов)…'); m = S.tokenize_jsonl(p['datasets'], p['model'], out, emit)
    log(f"Готово: {m['train_tokens']/1e6:.2f} млн токенов для обучения, {m['val_tokens']/1e3:.0f} тыс. для проверки."); emit(result={'path': out, **m})
def t_collect(p):
    import sources as S
    r = S.collect(p, emit); st = r['stats']
    log(f"Готово: текстов {st['texts']}, повторов убрано {st['dupes']}, коротких {st['short']}, не тот язык {st['lang']}" + (f", токенов {r['tokens']['train_tokens']/1e6:.1f} млн" if r.get('tokens') else ''))
    emit(result=r)
def t_getmodel(p):
    """Скачать открытую модель с Hugging Face в папку программы. Имя только вида организация/модель."""
    repo = (p.get('repo') or '').strip()
    if not re.fullmatch(r'[A-Za-z0-9_.-]{1,80}/[A-Za-z0-9_.-]{1,120}', repo):
        raise SystemExit('Имя модели должно быть вида организация/модель, как на Hugging Face.')
    from models_catalog import by_id, wanted_files
    meta = by_id(repo)
    need_gb = (meta or {}).get('approx_gb') or 2
    if free_gb(DIRS['models']) < need_gb + 1:
        raise SystemExit(f'Мало места на диске: для {repo} нужно около {need_gb:.1f} ГБ и ещё 1 ГБ запаса. Свободно {free_gb(DIRS["models"]):.1f} ГБ.')
    dest = os.path.join(DIRS['models'], repo.replace('/', '--'))
    os.makedirs(dest, exist_ok=True)
    if os.path.isfile(os.path.join(dest, 'config.json')) and glob.glob(os.path.join(dest, '*.safetensors')):
        log(f'Модель уже скачана: {dest}')
    else:
        api = 'https://huggingface.co/api/models/' + urllib.parse.quote(repo, safe='/')
        log(f'Смотрю файлы {repo}…')
        with urllib.request.urlopen(urllib.request.Request(api, headers={'User-Agent': 'UchitelII/1.3'}), timeout=60) as r:
            info = json.load(r)
        names = [s.get('rfilename') for s in info.get('siblings') or []]
        files = wanted_files(names)
        if not files:
            raise SystemExit('В репозитории нет файлов safetensors и токенизатора. Проверьте имя модели.')
        for i, name in enumerate(files):
            url = 'https://huggingface.co/' + repo + '/resolve/main/' + urllib.parse.quote(name, safe='/')
            target = os.path.join(dest, *name.split('/'))
            if os.path.isfile(target) and os.path.getsize(target) > 0:
                continue
            emit(progress=i / len(files), text=name)
            http_download(url, target)
        if not os.path.isfile(os.path.join(dest, 'config.json')):
            raise SystemExit('Скачивание закончилось без config.json. Повторите: докачка продолжит недокачанные файлы.')
    import hardware
    hw = hardware.detect()
    per = min((x.get('free_gb', 0) for x in hw.get('gpus') or []), default=0)
    method = hardware.pick(meta['params_b'], per, hw.get('ram_free_gb') or 0) if meta else None
    log(f'Модель на диске: {dest}' + (f'. Для этого компьютера подходит способ «{method}».' if method else ''))
    emit(result={'path': dest, 'repo': repo, 'method': method, 'license': (meta or {}).get('license', '')})

def t_ivan_export(p):
    import ivangpt as I
    out = os.path.join(DIRS['exports'], 'ivan-gpt-format', re.sub(r'[^A-Za-z0-9._-]', '_', p.get('name') or 'model'))
    r = I.export_ivan(p['model_dir'], out)
    if not r['standard_size']: log('Размер отличается от исходной Ivan GPT: веб-движок (web/engine.js) читает размер из config.json и работает; generate.py из репозитория ivan-gpt создаёт модель стандартного размера (Config()) — для нового размера нужна правка generate.py: GPT(Config(**json.load(open("config.json")))).')
    if r['eps_note']: log('Внимание: у расширенной модели eps нормализации пересчитан; движки Ivan GPT используют 1e-5 — разница в ответах минимальна.')
    log(f'Сохранено в формате Ivan GPT: {out}'); emit(result=r)

if __name__ == '__main__':
    kind, pf = sys.argv[1], sys.argv[2]
    try:
        globals()['t_' + kind](json.load(open(pf, encoding='utf-8')))
    except SystemExit as e:
        if e.code not in (None, 0): emit(error=str(e.code)); sys.exit(1)
    except Exception as e:
        import traceback; emit(log=traceback.format_exc()[-1500:]); emit(error=f'{type(e).__name__}: {e}'); sys.exit(1)

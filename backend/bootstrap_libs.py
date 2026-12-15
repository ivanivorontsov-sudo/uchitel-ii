# Первая установка библиотек с открытой лицензией во встроенный Python.
# Веса моделей, CUDA Toolkit NVIDIA отдельно и Llama здесь не качаются.
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import subprocess
import envcheck
from common import child_env


def main():
    gpu_list, cuda = envcheck.gpus()
    plan = envcheck.install_plan('all', bool(gpu_list), cuda)
    if not plan:
        print('Библиотеки уже на месте.', flush=True)
        return 0
    env = child_env()
    for step in plan:
        attempts = [step['cmd']] + list(step.get('fallbacks') or [])
        ok = False
        for cmd in attempts:
            print('> ' + ' '.join(cmd[3:]), flush=True)
            if subprocess.run(cmd, env=env).returncode == 0:
                ok = True
                break
            print('Этот источник не ответил, пробую следующий.', flush=True)
        if ok:
            continue
        if step.get('optional'):
            print('Необязательный пакет пропущен, без него можно учить модели на процессоре и обычным LoRA.', flush=True)
            continue
        print('Установка не удалась. Проверьте интернет и нажмите «Установить всё недостающее» ещё раз.', flush=True)
        return 1
    print('Библиотеки готовы.', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())

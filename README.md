# HiFi-GAN — ДЗ 3 по Deep Learning in Audio

Вокодер HiFi-GAN обучен на LJSpeech. Для синтеза из текста используется Tacotron2, для переноса голоса есть отдельная модель HiFi-VC. Код основан на [шаблоне курса](https://github.com/Blinorot/pytorch_project_template).

- [Логи обучения HiFi-GAN в W&B](https://forge.coreweave.com/wandb/papayka-hse/HiFiGAN)
- [Чекпоинты и файлы запусков на Hugging Face](https://huggingface.co/papayka/HifiGan/tree/main)
- [Demo.ipynb](Demo.ipynb) — запуск в Colab, синтез по датасету и по тексту, ресинтез, UTMOS22 и HiFi-VC

## Синтез и ресинтез

В окружении с Python 3.12 установите зависимости и скачайте финальную модель Bass+MR-STFT. Скрипт выгрузит генератор из `bass-stft-cont/model_best.pth` в `saved/submission/generator.pth`.

```bash
python -m pip install -r requirements.txt
python -m scripts.download_resources resources --tag bass-stft-cont
```

Для инференса в Colab ноутбук использует `requirements-inference.txt`. Чтобы выбрать свой генератор, передайте `inferencer.from_pretrained=/path/to/generator.pth`.

Для синтеза на датасете нужен каталог `transcriptions/` с файлами `<id>.txt` в UTF-8. Скрипт сохраняет `<id>.wav` с тем же идентификатором. Команды ниже скачивают курсовой датасет и запускают синтез.

```bash
dataset=$(python -m scripts.download_resources dataset \
  --url 'https://disk.360.yandex.ru/d/Mzh9T9OEZKSsww' --output data/course) &&
python synthesize.py "datasets.path=$dataset" inferencer.save_path=outputs/tts
```

Синтез одной фразы сохраняет `outputs/prompt/prompt.wav`.

```bash
python synthesize.py 'inferencer.text="Deep learning in audio is fun."' \
  inferencer.save_path=outputs/prompt
```

Для ресинтеза добавьте записи `gt_audio/<id>.wav` рядом с каталогом `transcriptions/`.

```bash
python synthesize.py "datasets.path=$dataset" inferencer.resynthesize=true \
  inferencer.save_path=outputs/resynth
```

В режиме TTS Tacotron2 строит Mel по тексту. При ресинтезе Mel вычисляется из эталонного аудио тем же преобразованием, что и при обучении. Как и в Tacotron2, используются частота 22 050 Гц, 80 полос до 8 кГц, шкала Slaney, окно 1024 и шаг 256 отсчётов.

## Обучение HiFi-GAN

Распакуйте [LJSpeech 1.1](https://keithito.com/LJ-Speech-Dataset/), укажите путь к ней и войдите в W&B. Каждый этап продолжает обучение с чекпоинта предыдущего этапа. Нумерация эпох сквозная.

```bash
export LJSPEECH_DATA_DIR=/path/to/LJSpeech-1.1
wandb login

python train.py --config-name=vocoder_submission trainer.n_epochs=320

python train.py --config-name=vocoder_bass \
  "trainer.resume_from=$PWD/saved/hifigan-hw3/model_best.pth"

python train.py --config-name=vocoder_bass_stft \
  "trainer.resume_from=$PWD/saved/hifigan-bass/checkpoint-epoch340.pth"

python train.py --config-name=vocoder_bass_stft trainer.n_epochs=400 \
  writer.run_name=hifigan-bass-stft-cont \
  "trainer.resume_from=$PWD/saved/hifigan-bass-stft/checkpoint-epoch360.pth"
```

Bass добавляет замедленные примеры из LJSpeech. На следующих двух этапах к функции потерь добавляется MR-STFT. Финальный запуск завершился на эпохе 400, лучший чекпоинт выбран с эпохи 397.

Текстовые логи можно скачать отдельно.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("papayka/HifiGan", allow_patterns="*/info.log", local_dir="saved/training-logs")'
```

## HiFi-VC

[NVIDIA Conformer CTC Large](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/stt_en_conformer_ctc_large_ls/versions/1.0.0) извлекает признаки исходной реплики, а [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) извлекает эмбеддинг целевого диктора. Оба энкодера заморожены. Генератор обучается реконструировать реплику по её ASR-признакам и эмбеддингу из другой реплики того же диктора.

### Конвертация

Передайте исходный WAV и запись целевого диктора длиной от одной секунды. На выходе получится моно WAV 16 кГц.

```bash
python -m pip install -r requirements-hifivc.txt
checkpoint=$(python -m scripts.download_resources checkpoint --tag hifivc) &&
python convert_voice.py --checkpoint "$checkpoint" --source source.wav \
  --reference target_voice.wav --output outputs/hifivc/converted.wav
```

### Обучение

После установки зависимостей скачайте [VCTK 0.92](https://datashare.ed.ac.uk/items/30e7453c-9ea8-48b4-8e18-f96d0dc62928/full) и подготовьте признаки. Скрипт загрузки оставляет только записи `mic1`.

```bash
python scripts/download_vctk.py
python prepare_hifivc.py
python train.py --config-name=hifivc trainer.n_epochs=35
```

Данные сохраняются в `data/VCTK-Corpus-0.92`. Для уже распакованного VCTK укажите `--vctk-root` при подготовке и `datasets.train.dataset_path` при обучении. Лучший чекпоинт по валидационной Mel L1 сохранён на эпохе 29.

# Bangla Voice Translator

Record spoken Bangla, edit the transcript, and translate it into English or Hindi. The web app and Expo phone app share a local Python server. Public model files are downloaded during setup. Transcription and translation run on your computer without an account or API key.

## Run the web app

Use Python 3.11 and run these commands from this repository's directory.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python prepare_models.py
.venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Record or upload up to **five minutes** of spoken Bangla. Uploads can be up to **64 MB**. Edit the transcript before translating, especially names and numbers. You can also paste Bangla text directly into the transcript box.

If the dependencies and models are already installed, run only the last command and keep the terminal open while using the app.

## Run the phone app

1. Put your phone and computer on the same trusted local network. From the repository's directory, start the backend with the LAN binding.

   ```sh
   .venv/bin/python -m uvicorn server:app --host 0.0.0.0 --port 8000
   ```

2. In a second terminal, install and start the Expo client with Node.js 22 LTS.

   ```sh
   cd mobile
   npm ci
   npm start -- --lan
   ```

3. Scan the QR code with a version of Expo Go that supports SDK 58. Enter the computer's local IP and port in the app, for example `http://192.168.1.10:8000`, and tap **Connect**.

For computer-only use, keep the backend bound to `127.0.0.1`. On the LAN binding, phone recordings travel to the computer over your local network. Use **Upload audio** if a phone browser blocks microphone access on an HTTP LAN address. The Expo client can record directly.

## Benchmark transcription

Run the local recognizer on a reproducible sample of public recordings:

```sh
.venv/bin/python evaluate.py --count 10
```

The script uses the first ten records per dataset and reports word error rate, character error rate, and local processing time. Lower error rates are better. It downloads test clips into an ignored local cache. The benchmark makes network requests for those public samples. The recognizer processes them locally.

The sample includes Bengali read speech from [FLEURS](https://huggingface.co/datasets/google/fleurs) and [Common Voice](https://arxiv.org/abs/2206.14053), and Bangladeshi spoken questions from [Simple Voice Questions](https://huggingface.co/datasets/google/svq), via [MeetKai's Bengali ASR evaluation collection](https://huggingface.co/datasets/meetkai/bengali-asr-eval). These small samples do not represent every dialect, speaker, or recording condition.

Measured on the same 30 recordings on an Apple Silicon Mac:

| Sample | Original Whisper Small WER | FastConformer WER |
| --- | ---: | ---: |
| FLEURS Bengali read speech | 38.3% | 14.4% |
| Common Voice Bengali read speech | 31.9% | 12.5% |
| Bangladeshi spoken questions | 44.4% | 27.2% |

The recognition step processed 270 seconds of audio in 2.9 seconds with FastConformer, compared with about 105 seconds in the original implementation. This excludes downloads and translation.

## Models

The app code connects existing speech and translation models. The model files, downloaded evaluation data, and any local recordings are excluded from this repository.

Speech recognition uses [SayedShaun's Bengali FastConformer CTC](https://huggingface.co/SayedShaun/stt_bn_fastconformer_ctc_large), exported and quantized to INT8 by [Sporer](https://huggingface.co/Sporer/sherpa-onnx-nemo-fastconformer-ctc-bn-int8) under CC BY 4.0. It runs with sherpa-onnx. The recognizer outputs plain transcripts, so you may want to add punctuation before translating.

Translation uses AI4Bharat IndicTrans2, with the [English ONNX export](https://huggingface.co/hari31416/indictrans2-indic-en-dist-200M-ONNX-int8) and the [Indic ONNX export](https://huggingface.co/hari31416/indictrans2-indic-indic-dist-320M-ONNX-int8) for Hindi. See the model cards for details and licensing.

# Bangla Voice Translator

Record spoken Bangla, edit the transcript, and translate it into English or Hindi. The web app and Expo phone app share a local Python server. Public model files are downloaded during setup. Transcription and translation run on your computer without an account or API key.

## Short demo

Record this sample in the web app, or generate a test clip on macOS with the
Piya voice installed and choose **Upload audio**.

```sh
say -v Piya -o /tmp/bangla-demo.aiff 'আমি আজ ঢাকায় যাচ্ছি। চায়ের দাম বিশ টাকা।'
```

1. The synthetic clip produced `আমি আজ ঢাকা আজ যা আছি চার্জ এর দাম বিশ টাকা` in a local run.
2. Edit the transcript to `আমি আজ ঢাকায় যাচ্ছি। চায়ের দাম বিশ টাকা।`
3. Select **Hindi** and click **Translate**. The local model returned
   `मैं आज ढाका जा रहा हूँ। चाय की कीमत 20 टका है।`

Check names and amounts before using the output. For the same example, the
English model omitted the amount even after the transcript was corrected.

## Run the web app

Use Python 3.11 and run these commands from this repository's directory.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python prepare_models.py
.venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. Record or upload up to **five minutes** of spoken Bangla. Uploads can be up to **64 MB**. Edit the transcript before translating, especially names and numbers. You can also paste Bangla text directly into the transcript box.

Click **Transcribe this audio again** on the web to retry the current clip.

The app can correct some rupee labels to taka. For mixed currencies, it only corrects uniquely matched numeric amounts. Review the amounts themselves against the recording.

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
.venv/bin/python evaluate.py --count 20 --offset 10
```

This command evaluates 20 recordings per dataset, skipping the first 10. It reports word error rate, character error rate, and local processing time. The benchmark downloads public samples into an ignored cache and processes them locally. Add `--max-wer 0.05` to have the command return a failing exit status if any selected dataset exceeds a 5% word error rate.

The sample includes Bengali read speech from [FLEURS](https://huggingface.co/datasets/google/fleurs) and [Common Voice](https://arxiv.org/abs/2206.14053), and Bangladeshi spoken questions from [Simple Voice Questions](https://huggingface.co/datasets/google/svq), via [MeetKai's Bengali ASR evaluation collection](https://huggingface.co/datasets/meetkai/bengali-asr-eval). These small samples do not represent every dialect, speaker, or recording condition.

Both models were measured on the same 60 recordings on an Apple Silicon Mac:

| Sample | FastConformer WER | Zipformer WER |
| --- | ---: | ---: |
| FLEURS Bengali read speech | 22.8% | 4.8% |
| Common Voice Bengali read speech | 15.4% | 5.3% |
| Bangladeshi spoken questions | 26.9% | 23.9% |

The FLEURS result corresponds to 17 word errors across 351 reference words on this sample. Noise, dialect, and code-switching can change recognition accuracy.

## Models

The app code connects existing speech and translation models. The model files, downloaded evaluation data, and any local recordings are excluded from this repository.

Speech recognition uses [SayedShaun's Bangla Zipformer INT8 ONNX export](https://huggingface.co/SayedShaun/bangla-zipformer-onnx), licensed under CC BY-SA 4.0 and run with sherpa-onnx. The setup script downloads its pinned weights separately.

Translation uses AI4Bharat IndicTrans2, with the [English ONNX export](https://huggingface.co/hari31416/indictrans2-indic-en-dist-200M-ONNX-int8) and the [Indic ONNX export](https://huggingface.co/hari31416/indictrans2-indic-indic-dist-320M-ONNX-int8) for Hindi. See the model cards for details and licensing.

# Mispronunciation detection using speech reconstruction

This project predicts the sounds (phones) in a recording using the audio and the sentence the speaker read. The detector learns from two errors: how far its phones are from the annotated phones, and how well a frozen Tacotron-style model can reconstruct the original Mel spectrogram from those predictions. [Das and Gutierrez-Osuna, 2024](https://doi.org/10.1109/TASLP.2024.3434497)

## Run the demo

In PowerShell, from the project folder:

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py pipeline.py demo
```

The demo reads `Downloads/archive.zip`, trains on two TIMIT recordings, checks the loss on a third, and prints the expected and predicted phones for a fourth. It uses small, randomly initialized models to demonstrate the pipeline. Its predictions are unreliable after one training step.

To use the saved model on a WAV file, give it the sentence you read:

```powershell
& $py pipeline.py predict --wav "my-recording.wav" --text "The cat sat down."
```

## Train with both datasets

Use Python 3.11 or later with `torch>=2.6`, `numpy`, `scipy` and `transformers>=4.48,<5`. Keep the TIMIT ZIP in Downloads and clone L2-ARCTIC into the project folder with Git LFS installed.

```powershell
git clone https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0
git -C l2-arctic-release-v5.0 lfs pull
& $py pipeline.py train
```

Training adapts wav2vec 2.0 to L2 phone labels, extracts speech and speaker features, pretrains the reconstructor, then trains the detector with the paper's 0.8 phone-loss and 0.2 reconstruction-loss weights. Use `--single-task` for the paper's CTC-only baseline. Use `predict --model runs/train/model.pt` with your WAV and text to run the trained detector.

Only the TIMIT demo was verified here. Full training requires L2-ARCTIC and public pretrained encoders from other researchers. [Acoustic encoder](https://huggingface.co/lijialudew/wav2vec_children_ASR) · [Speaker encoder](https://github.com/resemble-ai/Resemblyzer)

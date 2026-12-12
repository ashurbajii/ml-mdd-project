
# Mispronunciation detection Abdelfattah Shurbaji, Bader Nino, Jad Baqaeen
```sh
python -m pip install -r requirements.txt
```
Download https://www.kaggle.com/datasets/mfekadu/darpa-timit-acousticphonetic-continuous-speech as `archive.zip` paste in ths folder. run demo to train as such .

```sh
python pipeline.py demo --timit archive.zip
```
use saved demo on your own file and text to see it running as such 
```sh
python pipeline.py predict --wav recording.wav --txt "The cat sat down."
```
For full training download https://huggingface.co/datasets/chikingsley/l2-arctic-release-v5.0/tree/main into  folder  l2-arctic-release-v5.0

```sh
python pipeline.py train --timit archive.zip --arctic l2-arctic-release-v5.0
```
To use the full model, add `--model runs/train/model.pt` to the prediction command.

ie there are 2 ways to use it simplified quick training on native speakers only without errors or full training with the arctic dataset which contains the errors in pronunciation 
we have not tried full training as i did not have access to a sufficiently powerful computer to complete it in a realistic timeframe 
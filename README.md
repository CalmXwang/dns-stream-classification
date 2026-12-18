# DNS stream classification

An offline adaptation of a Kafka experiment comparing a fixed random forest with a logistic classifier that learns from labelled windows. The example runs without a broker, account credentials or raw DNS records.

![Accuracy before each update on synthetic data](replay.png)

## Try the synthetic replay

```sh
python -m pip install -r requirements.txt
python replay.py
```

The demo trains both models on 10,000 generated examples. It then scores 50 windows of 1,000 samples each. The generating rule changes at window 21. After scoring a window, the online model updates only if accuracy falls below 85%. The scaler stays fixed throughout the replay.

In the [recorded synthetic run](synthetic.csv), the online classifier scored 49.4% on window 21 and 94.3% on window 22 after an update. These figures illustrate adaptation to a constructed change. They do not estimate performance on live traffic.

## Replay local feature tables

```sh
python replay.py --initial data/initial.csv --stream data/stream.csv --window 1000 --threshold 0.85
```

Both files need the twelve numeric columns listed in [replay.py](replay.py) and a binary `Target Attack` label. Stream order determines window order. The script writes aggregate results to `results/windows.csv`. The original course files, domain strings and Kafka connection settings are excluded.

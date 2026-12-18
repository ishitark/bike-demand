# Bike demand forecasting

How many rentals should a bike sharing service expect tomorrow? This experiment compares gradient boosting with a forecast an operator could make without training a model. Use the rental count from the same weekday last week.

## Backtest

The final 180 days are scored in six consecutive 30-day windows. At each boundary the model retrains on all earlier examples. Within a window, yesterday’s actual count becomes available before each daily prediction. This measures **one-day-ahead** forecasting, not a 30-day forecast made all at once.

Features include weekday, month, three lagged counts and trailing statistics. Same-day weather and rider counts are excluded because they would be unknown at prediction time. MAE is the average absolute error in rentals per day. Lower is better.

## Results

~~~text
Window end | Days | Last week MAE | Boosting MAE
2012-08-03 | 30 | 937.6 | 695.5
2012-09-02 | 30 | 530.6 | 559.6
2012-10-02 | 30 | 1017.7 | 1013.0
2012-11-01 | 30 | 1374.2 | 1111.4
2012-12-01 | 30 | 1622.9 | 747.2
2012-12-31 | 30 | 1354.3 | 927.3
Overall | 180 | 1139.5 | 842.3
MAE reduction = 26.1%
~~~

Boosting reduced average error by **26.1%** and won five of six windows. The weekly baseline did better in the window ending September 2. The largest gain came in the window ending December 1, so the aggregate result depends on the evaluation period.

## Reproduce

Use Python 3.14 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest
python run.py
```

The script downloads the [UCI Bike Sharing dataset](https://doi.org/10.24432/C5W894) by Hadi Fanaee-T (CC BY 4.0), verifies the archive checksum and reads daily counts. To reuse a downloaded archive, run `python run.py /path/to/archive.zip`.

## Limits

The data covers Washington, DC in 2011–2012. The final six windows cover only part of a year. A production evaluation should span more seasons, compare errors on holidays and include archived weather forecasts available at the time of prediction.

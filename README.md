# Heart disease risk

A logistic regression model that estimates whether a patient has heart disease from ten measurements, and a page that shows what pushed each estimate up or down.

**Try it:** https://lakshmikirancm.github.io/heart-disease/

Written in December 2026.

## Results

I trained it on 303 patients from Cleveland. The Cleveland row comes from nested cross-validation, repeated ten times. The other three hospitals weren't used in training at all.

| Tested on | Patients | Accuracy | Guessing the commonest answer | Sensitivity | Specificity | AUC |
|---|---|---|---|---|---|---|
| Cleveland | 303 | 78% | 54% | 73% | 83% | 0.87 |
| Hungary | 293 | 81% | 64% | 78% | 82% | 0.88 |
| Switzerland | 123 | 76% | 93% | 77% | 50% | 0.76 |
| Long Beach | 199 | 76% | 74% | 86% | 47% | 0.73 |

At Cleveland it misses about one in four people who have the disease, which is far too many for real use.

It also does badly at Switzerland and Long Beach. Most patients there had the disease, and a lot of readings are missing, including every cholesterol value from Switzerland. Only 8 of the Swiss patients were healthy, so that 50% doesn't tell you much.

Adding the ST slope, the fluoroscopy vessel count and the thallium scan takes Cleveland to 84%. I left them out because two of them need imaging and all three have big gaps at the other hospitals.

## Running it

To open the page:

```
python3 -m http.server 4401 --bind 127.0.0.1 -d web
```

Then go to http://localhost:4401. The model runs in the browser, so nothing you type is sent anywhere.

To train it again (about 90 seconds) and run the tests, with Python 3.11 and Node 22 or newer:

```
pip install -r requirements.txt
python3 train.py
python3 -m pytest
node --test tests/*.mjs
```

## About the data

The files in `data/` are the [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease) set, unchanged, under CC BY 4.0. A blood pressure or cholesterol of 0 means it wasn't recorded, so `data.py` treats those as missing.

Everyone in the Cleveland data had already been sent for an angiogram, so the estimates don't apply to the general public. That's probably also why "no chest pain" raises the risk here. The data is from the 1980s and has about twice as many men as women.

This is a student project, not medical advice.

The data was collected by Andras Janosi, M.D. (Hungarian Institute of Cardiology, Budapest), William Steinbrunn, M.D. (University Hospital, Zurich), Matthias Pfisterer, M.D. (University Hospital, Basel) and Robert Detrano, M.D., Ph.D. (V.A. Medical Center, Long Beach and Cleveland Clinic Foundation).

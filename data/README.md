# Dataset documentation

## What the data is

| Item | Verified value |
|---|---|
| Title | Loan Prediction: Analytics Vidhya practice problem "Loan Prediction III", **training file** |
| Publisher | Analytics Vidhya (DataHack platform) |
| Problem page | https://www.analyticsvidhya.com/datahack/contest/practice-problem-loan-prediction-iii/ (login needed to see the data tab) |
| Direct file URL used | https://datahack-prod.s3.amazonaws.com/train_file/train_u6lujuX_CVtuZ9i.csv |
| Original filename | `train_u6lujuX_CVtuZ9i.csv` |
| Local filename | `data/loan_data.csv` (same bytes, renamed) |
| SHA-256 | `8c2cc67a13279ec746b15f76f14e8503154274ef7f221d2437033b4407c80ca8` |
| Size | 38,013 bytes; 614 data rows + 1 header row; 13 columns |
| Server metadata | `Last-Modified: Wed, 17 May 2017 07:08:10 GMT` (Amazon S3 response header) |
| Acquisition | Downloaded with `curl` on 21 Dec 2026 (IST); reproducible with `python download_data.py` |
| Cross-check | An independent public copy at https://raw.githubusercontent.com/shrikant-temburwar/Loan-Prediction-Dataset/master/train.csv has the **identical SHA-256**. A third copy (Paliking/ML_examples on GitHub) differs only by Windows line endings. |
| Licence | **Not stated** by the publisher. The Analytics Vidhya terms of use are general website terms and no open-data licence was found. The licence is therefore treated as **unclear**: the CSV is kept local, listed in `.gitignore`, and not redistributed. |

The Kaggle link in the assignment (https://www.kaggle.com/datasets) is only the general Kaggle directory. No Kaggle account or API key was used.

## Problem context (as published)

The published problem statement describes a housing-finance company ("Dream Housing Finance") that wants to automate a home-loan eligibility process from details customers enter in an online application form. The original task was **classification** of `Loan_Status`. This project uses the same file for a different, **regression** task: predicting the recorded `LoanAmount`.

## Data dictionary

The Analytics Vidhya data tab needs a login, so the descriptions below come from two independent reproductions of the published problem statement: the README of the GitHub mirror above, and an RPubs analysis of the same file (https://rstudio-pubs-static.s3.amazonaws.com/270415_08d6cfdc6a2242f9a4e597e63ceabd69.html). The two agree word for word. The "Observed" column was checked directly on the CSV.

| Column | Published description | Observed in the CSV | Use in this project |
|---|---|---|---|
| Loan_ID | Unique Loan ID | text such as `LP001002`; 614 unique values | not a feature (identifier) |
| Gender | Male/ Female | Male 489, Female 112, missing 13 | **excluded** (sensitive attribute) |
| Married | Applicant married (Y/N) | Yes 398, No 213, missing 3 | **excluded** (sensitive attribute) |
| Dependents | Number of dependents | `0` 345, `1` 102, `2` 101, `3+` 51, missing 15 | feature (`3+` coded as 3) |
| Education | Applicant Education (Graduate/ Under Graduate) | `Graduate` 480, `Not Graduate` 134 | feature |
| Self_Employed | Self employed (Y/N) | No 500, Yes 82, missing 32 | feature (employment category only) |
| ApplicantIncome | Applicant income | integer, 150 to 81,000; no missing values | via engineered features |
| CoapplicantIncome | Coapplicant income | 0 to 41,667; no missing values | via engineered features |
| **LoanAmount** | **Loan amount in thousands** | 9 to 700; **22 missing** | **target** |
| Loan_Amount_Term | Term of loan in months | 12 to 480 (360 in 512 rows); 14 missing | feature (months) |
| Credit_History | credit history meets guidelines | 1.0 = 475, 0.0 = 89, missing 50 | feature (categories "1"/"0") |
| Property_Area | Urban/ Semi Urban/ Rural | Semiurban 233, Urban 202, Rural 179 | feature |
| Loan_Status | Loan approved (Y/N) | Y 422, N 192 | **excluded** (approval outcome, leakage) |

### Units and meaning: what is and is not known

- **LoanAmount** is documented as "in thousands". **The currency is not stated**, so this project never adds a ₹ or $ sign and never multiplies by 1,000. Values are reported as "LoanAmount (dataset units)".
- **ApplicantIncome / CoapplicantIncome**: no unit, currency or time period (monthly or yearly) is documented. They are reported as "dataset units".
- **Loan_Amount_Term** is documented in months.
- **Credit_History** is only a yes/no flag saying whether the credit history "meets guidelines". It is not a credit score, and the file has no debt, employment-duration or detailed financial-history fields.
- **Self_Employed** is only an employment category. It says nothing about years of employment.
- It is not documented whether `LoanAmount` is the requested amount or the sanctioned amount. The model therefore predicts the *recorded* historical amount, not an eligible or approved amount.

### Personal data check

The file contains no names, addresses, phone numbers or account numbers. `Loan_ID` is an anonymised competition identifier. `Gender` and `Married` are sensitive personal attributes, so they are kept out of the model on purpose.

## Cleaning decisions (from `python train.py`)

| Step | Rows |
|---|---|
| Raw rows | 614 |
| Values that failed numeric conversion | 0 |
| Exact duplicate rows removed | 0 |
| Repeated Loan_IDs | 0 |
| Rows removed: missing LoanAmount (the target is never imputed) | 22 |
| Rows removed: LoanAmount ≤ 0 | 0 |
| **Usable rows** | **592** (train 473 / test 119) |

The 1.5 × IQR rule flags 39 LoanAmount values above 270, but they are **kept**: large loans are plausible and are not entry errors. Missing input values are imputed inside the model pipeline, using statistics learned from the training rows only.

## How to obtain the file

```bash
python download_data.py
```

The script downloads from the publisher's URL (falling back to the verified mirror), checks the SHA-256 above, and saves the result as `data/loan_data.csv`. It rejects any file whose checksum differs.

**Manual route:** log in to the Analytics Vidhya problem page, download `train_u6lujuX_CVtuZ9i.csv` from its data section, save it as `data/loan_data.csv`, and confirm the checksum:

```bash
shasum -a 256 data/loan_data.csv        # macOS / Linux
certutil -hashfile data\loan_data.csv SHA256   # Windows
```

The companion competition file `test_Y3wMUE5_7gLdaTN.csv` (367 rows, same columns minus `Loan_Status`) also contains `LoanAmount`. It was **not used**: this project keeps one documented source file and evaluates on a held-out 20% split of it. Using the companion file as an extra external test set is a possible future extension.

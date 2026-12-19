# Late Invoice Payment Prediction

A machine learning project that predicts whether a customer invoice will be paid late, using a synthetic dataset of 5,000 invoices. The goal is to flag high-risk invoices before their due date so collection effort can be prioritised.

## Dataset

All data is synthetic and generated with a fixed random seed (2026). It contains no real customer or company information.

- **Invoices:** 5,000
- **Customers:** 600
- **Customer segments:** Enterprise (15%), Mid-market (35%), SMB (50%)
- **Issue dates:** 1 January 2024 to 30 December 2025
- **Late rate:** 10.7% of invoices are paid after the due date

Files:
- `data/raw/invoices_dummy.csv` (generated dataset)
- `output/invoices_dummy.xlsx` (same data in Excel)
- `scripts/generate_invoices_dummy.py` (generator script)

### Columns

| Column | Description |
|---|---|
| invoice_id | Unique invoice identifier |
| customer_id | Customer identifier |
| customer_segment | Enterprise, Mid-market, or SMB |
| invoice_amount_idr | Invoice amount in IDR |
| issue_date | Date the invoice was issued |
| payment_terms_days | Agreed payment terms in days |
| due_date | Issue date plus payment terms |
| prior_late_count_12m | Number of late payments by the customer in the previous 12 months |
| customer_tenure_months | How long the customer has been active |
| payment_date | Date the invoice was paid |
| days_late | Days between due date and payment date (negative or zero if on time) |
| is_late | 1 if paid after the due date, otherwise 0 |

## Target and Features

- **Target:** `is_late`
- **Features:** `customer_segment`, `invoice_amount_idr`, `payment_terms_days`, `prior_late_count_12m`, `customer_tenure_months`

`days_late`, `payment_date`, and `is_late` are outcomes. They are not used as features, because they are only known after the invoice is paid.

## Planned Modelling

1. Stratified train/test split on `is_late`
2. Logistic regression as a baseline
3. Random forest
4. Evaluation with ROC-AUC, precision, recall, and F1
5. Threshold selection based on the cost of missing a late invoice versus chasing an invoice that would have been paid on time

Status: data generation is complete. Modelling has not started yet.

## Known Limitations

- Late payment risk is generated from a hidden customer risk score, so `prior_late_count_12m` is a simulated history, not real payment history.
- Enterprise customers show the highest late rate in this data, because they have larger invoices and longer payment terms. This reflects how the data was generated, not a real-world finding.
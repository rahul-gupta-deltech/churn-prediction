#!/bin/bash
PROJECT_ID="gcp-exploration-492301"
BUCKET="gs://client-data-bucket-91"

gsutil mb -l us-central1 $BUCKET
gsutil cp telco_churn.csv ${BUCKET}/raw/telco_churn.csv

bq mk --dataset --location=us-central1 ${PROJECT_ID}:churn_dataset

bq load \
  --autodetect \
  --source_format=CSV \
  --skip_leading_rows=1 \
  churn_dataset.churn_raw \
  ${BUCKET}/raw_data/telco_churn.csv
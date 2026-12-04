# 4Ps Compliance Risk Monitoring Dashboard

A Streamlit prototype based on the proposed study:
**Household Profiling and Program Compliance Risk Classification Using Random Forest Classification for 4Ps Beneficiary Monitoring in Selected Barangays of Veruela, Agusan del Sur: An Interactive Decision Support Dashboard**

## Files
- `app.py` — Streamlit dashboard application
- `data/4ps_household_sample.csv` — 300 synthetic sample household records
- `assets/logo.svg` — original project logo asset
- `requirements.txt` — Python dependencies

## Important dataset notice
The CSV contains **synthetic/demo data only**. It is not actual DSWD or 4Ps beneficiary data. Do not present the sample rows or model metrics as real research findings. Replace the file with authorized, anonymized records only after receiving formal approval and following applicable data privacy requirements.

The proposal targets at least 300 records. The final dataset size and attributes remain subject to DSWD/MSWDO approval and actual availability.

## Run locally
1. Install Python 3.10 or newer.
2. Open a terminal in this project folder.
3. Install packages:
   `pip install -r requirements.txt`
4. Run:
   `streamlit run app.py`

## Deploy with Streamlit Community Cloud
1. Upload this project folder to a GitHub repository.
2. In Streamlit Community Cloud, choose **New app**.
3. Select your repository, branch, and `app.py`.
4. Deploy.

## Dataset columns
`HH_ID`, `Barangay`, `Household_Size`, `Household_Head_Age`, `Household_Head_Education`, `Monthly_Income_PHP`, `Income_Source`, `Children_Aged_0_5`, `Children_In_School`, `Pregnant_Member`, `Years_In_4Ps`, `Monthly_Grant_PHP`, `Monthly_School_Attendance_Percent`, `Health_Center_Visits_12M`, `FDS_Attendance_12M`, `Non_Compliant_Months_12M`, `Risk_Level`.

## Model note
`Risk_Level` is the target. `Non_Compliant_Months_12M` is used only to derive the illustrative label and is excluded from predictors to avoid target leakage. The dashboard trains a Random Forest model using a stratified 70/30 train-test split.

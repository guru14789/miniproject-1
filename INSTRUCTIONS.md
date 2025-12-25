# Instructions for Multi-Disease Model Setup

I have updated `app.py` to support **Diabetic Retinopathy**, **Glaucoma**, and **Hypertension** detection.

## 1. Diabetic Retinopathy (Existing)
The app looks for these models in order:
1. `multibranch_model_1.h5`
2. `cnn_model_1.h5`
3. `Model_DiabeticV3.h5`

## 2. Glaucoma (New)
To enable Glaucoma detection, please download and place one of the following files in the `miniproject` directory:
- `glaucoma_model.h5`
- `glaucoma_v1.h5`

## 3. Hypertension (New)
To enable Hypertension detection, please download and place one of the following files in the `miniproject` directory:
- `hypertension_model.h5`
- `hypertensive_retinopathy.h5`

## Running the App
Restart the Streamlit app to see the changes:
```bash
streamlit run app.py
```

import gradio as gr
import pickle

import pandas as pd
import numpy as np

# load model

with open('Crop_Prediction_GNB_model.pkl', 'rb') as file:
    gnb_model = pickle.load(file)



# main logic
def predict_crop(N, P, K, temperature, humidity, ph, rainfall):
    input_df = pd.DataFrame(
        [[N, P, K, temperature, humidity, ph, rainfall]],
        columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
    )

    # prediction

    predict_crop_type = gnb_model.predict(input_df)[0]

    return predict_crop_type


# interface
app = gr.Interface(
    fn=predict_crop,
    inputs=[
        gr.Number(label="Nitrogen content in soil (N)"),
        gr.Number(label="Phosphorus content in soil (P)"),
        gr.Number(label="Potassium content in soil (K)"),
        gr.Number(label="Temperature (°C)"),
        gr.Number(label="Humidity (%)"),
        gr.Number(label="pH value of the soil"),
        gr.Number(label="Rainfall (mm)")
    ],
    outputs=gr.Textbox(label="Recommended Crop"),
    title="Crop Recommendation System",
    description="**Enter the soil and environmental parameters to get a crop recommendation.**"
)

# run the app
app.launch(share=True)
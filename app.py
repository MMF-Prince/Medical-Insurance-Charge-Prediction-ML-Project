import gradio as gr
import pandas as pd
import pickle
import numpy as np

# 1. Load the Model
with open("insurance_prediction_pipeline.pkl", "rb") as f:
    model = pickle.load(f)

# 2. The Logic Function
def predict_cost(age,sex,bmi,children,smoker,region):

    input_df=pd.DataFrame(
        [[age,sex,bmi,children,smoker,region]],
        columns=['age','sex','bmi','children','smoker','region']
    )

    # Predict
    prediction = model.predict(input_df)[0]
    
    # Return formatted result (Clipped 0-5)
    return f"Predicted Medical Charge: {prediction:.2f}"

# 3. The App Interface
inputs=[
    gr.Number(label="Age",value=25),
    gr.Radio(['Male','Female'],label="Sex"),
    gr.Number(label="BMI"),
    gr.Slider(0,5,step=1,label="Children"),
    gr.Radio(['Yes','No'], label="Smoker"),
    gr.Dropdown(['southwest', 'southeast', 'northwest', 'northeast'],label="Region")

]


app = gr.Interface(
    fn=predict_cost,
      inputs=inputs,
        outputs="text", 
        title="Medical Charge Predictor")

app.launch(share=True)

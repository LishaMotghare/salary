import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load the trained model
with open('random_forest_regressor_model.pkl', 'rb') as file:
    model = pickle.load(file)

# Load the label encoders
with open('label_encoders.pkl', 'rb') as file:
    label_encoders = pickle.load(file)

# Define the possible values for categorical features for the Streamlit app
# These should match the categories seen during training for proper encoding
# You might need to retrieve these from your original dataset or saved encoders
gender_options = label_encoders['Gender'].classes_.tolist()
education_options = label_encoders['Education Level'].classes_.tolist()
job_title_options = label_encoders['Job Title'].classes_.tolist()

# Streamlit App Title
st.title('Salary Prediction App')
st.write('Enter the details below to predict the salary.')

# Input fields for user
age = st.slider('Age', 18, 65, 30)
years_of_experience = st.slider('Years of Experience', 0, 40, 5)

gender = st.selectbox('Gender', gender_options)
education_level = st.selectbox('Education Level', education_options)
job_title = st.selectbox('Job Title', job_title_options)

# Preprocess input
def preprocess_input(age, gender, education_level, job_title, years_of_experience):
    # Create a DataFrame for the input
    input_df = pd.DataFrame([[age, gender, education_level, job_title, years_of_experience]],
                            columns=['Age', 'Gender', 'Education Level', 'Job Title', 'Years of Experience'])

    # Apply Label Encoding using the loaded encoders
    for col in ['Gender', 'Education Level', 'Job Title']:
        # Handle unseen labels: if a label is not in the encoder's classes, assign a default or raise an error.
        # For simplicity, we'll try to transform. If an error occurs, it means an unseen label was provided.
        try:
            input_df[col] = label_encoders[col].transform(input_df[col])
        except ValueError:
            st.error(f"Unseen category in '{col}'. Please choose from available options.")
            return None

    return input_df

if st.button('Predict Salary'):
    processed_input = preprocess_input(age, gender, education_level, job_title, years_of_experience)
    
    if processed_input is not None:
        # Make prediction
        prediction = model.predict(processed_input)
        st.success(f'Predicted Salary: ${prediction[0]:,.2f}')

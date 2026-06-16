import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download and load the model
model_path = hf_hub_download(repo_id="Raj2809/Tourism-Package-Prediction", filename="best_tourism_package_prediction_model_v1.joblib")
model = joblib.load(model_path)

# Streamlit UI for Machine Failure Prediction
st.title("Tourist Packagae Purchase Prediction App")
st.write("""
This application predicts the likelihood of a customer purchasing the newly introduced Wellness Tourism Package.
By analysing key customer attributes such as demographics, travel behaviour, and interaction details,
the model provides a data-driven prediction to help prioritise outreach efforts before contacting customers.
Please enter the customer details below to get a prediction

""")

# User input
# Numeric features
age = st.number_input("Age", min_value=18, max_value=80, value=35)
duration_pitch = st.number_input("Duration of Pitch", min_value=0, max_value=120, value=10)
num_persons = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=2)
num_followups = st.number_input("Number of Followups", min_value=0, max_value=10, value=3)
pref_star = st.number_input("Preferred Property Star", min_value=1, max_value=5, value=3)
num_trips = st.number_input("Number of Trips", min_value=0, max_value=50, value=5)
pitch_score = st.number_input("Pitch Satisfaction Score", min_value=0, max_value=10, value=5)
num_children = st.number_input("Number of Children Visiting", min_value=0, max_value=10, value=0)
monthly_income = st.number_input("Monthly Income", min_value=1000, max_value=200000, value=25000)

# Categorical features
typeof_contact = st.selectbox("Type of Contact", ["Company Invited", "Self Enquiry"])
city_tier = st.selectbox("City Tier", [1, 2, 3])
occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
gender = st.selectbox("Gender", ["Male", "Female"])
product_pitched = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "King", "Super Deluxe"])
marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])

# Binary features
passport = st.selectbox("Passport", [0, 1])
own_car = st.selectbox("Own Car", [0, 1])


# Assemble input into DataFrame
input_data = pd.DataFrame([{
     'Age': age,
     'DurationOfPitch': duration_pitch,
     'NumberOfPersonVisiting': num_persons,
     'NumberOfFollowups': num_followups,
     'PreferredPropertyStar': pref_star,
     'NumberOfTrips': num_trips,
     'PitchSatisfactionScore': pitch_score,
     'NumberOfChildrenVisiting': num_children,
     'MonthlyIncome': monthly_income,
     'TypeofContact': typeof_contact,
     'CityTier': city_tier,
     'Occupation': occupation,
     'Gender': gender,
     'ProductPitched': product_pitched,
     'MaritalStatus': marital_status,
     'Designation': designation,
     'Passport': passport,
     'OwnCar': own_car
}])



#Prediction
if st.button("Predict Purchase"):
    prediction = model.predict(input_data)[0]
    result = "Customer WILL Purchase" if prediction == 1 else "Customer will NOT Purchase"
    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}**")

import streamlit as st
import pandas as pd
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# --- 1. Load the Model and Data ---
@st.cache_resource
def load_resources():
    try:
        with open('tuned_logistic_regression_model.pkl', 'rb') as file:
            model = pickle.load(file)
        with open('X_train.pkl', 'rb') as file:
            X_train_data = pickle.load(file)
        
        # Recreate scaler using X_train for consistency in scaling new inputs
        # In a real-world scenario, you would save and load the fitted scaler.
        scaler = StandardScaler()
        scaler.fit(X_train_data[['tenure', 'MonthlyCharges', 'TotalCharges']])
        
        return model, X_train_data, scaler
    except FileNotFoundError:
        st.error("Error: PKL files not found. Please ensure 'tuned_logistic_regression_model.pkl', 'X_train.pkl' are in the same directory.")
        st.stop()

model, X_train_data, scaler = load_resources()

# --- 2. Streamlit App Layout ---
st.set_page_config(page_title='Customer Churn Prediction', layout='wide')
st.title('Customer Churn Prediction App')
st.write('Enter customer details to predict churn likelihood.')

# --- 3. Feature Input Widgets ---

# Categorical Features mapping for display
GENDER_OPTIONS = {'Female': 0, 'Male': 1}
YES_NO_OPTIONS = {'No': 0, 'Yes': 1}
CONTRACT_OPTIONS = {'Month-to-month': 'Contract_Month-to-month', 'One year': 'Contract_One year', 'Two year': 'Contract_Two year'}
INTERNET_SERVICE_OPTIONS = {'DSL': 'InternetService_DSL', 'Fiber optic': 'InternetService_Fiber optic', 'No': 'InternetService_No'}
PAYMENT_METHOD_OPTIONS = {
    'Bank transfer (automatic)': 'PaymentMethod_Bank transfer (automatic)',
    'Credit card (automatic)': 'PaymentMethod_Credit card (automatic)',
    'Electronic check': 'PaymentMethod_Electronic check',
    'Mailed check': 'PaymentMethod_Mailed check'
}

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.header('Customer Demographics & Services')
    gender = st.radio('Gender', list(GENDER_OPTIONS.keys()))
    senior_citizen = st.radio('Senior Citizen', list(YES_NO_OPTIONS.keys()))
    partner = st.radio('Partner', list(YES_NO_OPTIONS.keys()))
    dependents = st.radio('Dependents', list(YES_NO_OPTIONS.keys()))
    phone_service = st.radio('Phone Service', list(YES_NO_OPTIONS.keys()))
    multiple_lines = st.radio('Multiple Lines', ['No phone service', 'No', 'Yes'])
    internet_service = st.selectbox('Internet Service', list(INTERNET_SERVICE_OPTIONS.keys()))
    online_security = st.radio('Online Security', ['No internet service', 'No', 'Yes'])
    online_backup = st.radio('Online Backup', ['No internet service', 'No', 'Yes'])

with col2:
    st.header('Contract & Billing Information')
    device_protection = st.radio('Device Protection', ['No internet service', 'No', 'Yes'])
    tech_support = st.radio('Tech Support', ['No internet service', 'No', 'Yes'])
    streaming_tv = st.radio('Streaming TV', ['No internet service', 'No', 'Yes'])
    streaming_movies = st.radio('Streaming Movies', ['No internet service', 'No', 'Yes'])
    contract = st.selectbox('Contract Type', list(CONTRACT_OPTIONS.keys()))
    paperless_billing = st.radio('Paperless Billing', list(YES_NO_OPTIONS.keys()))
    payment_method = st.selectbox('Payment Method', list(PAYMENT_METHOD_OPTIONS.keys()))
    
    # Numerical Inputs
    tenure = st.slider('Tenure (Months)', 0, 72, 24)
    monthly_charges = st.slider('Monthly Charges ($)', 18.0, 120.0, 50.0)
    # TotalCharges will be calculated, but for simplicity we can use it as input as well,
    # or infer it from tenure * monthly_charges. For now, let's assume it's also input.
    # In a real scenario, you'd calculate it or save the original feature before scaling.
    total_charges = st.slider('Total Charges ($)', 18.0, 80.0, 100.0)

# --- 4. Preprocess Input & Make Prediction ---
if st.button('Predict Churn'):
    input_data = {
        'gender': GENDER_OPTIONS[gender],
        'SeniorCitizen': YES_NO_OPTIONS[senior_citizen],
        'Partner': YES_NO_OPTIONS[partner],
        'Dependents': YES_NO_OPTIONS[dependents],
        'tenure': tenure,
        'PhoneService': YES_NO_OPTIONS[phone_service],
        'PaperlessBilling': YES_NO_OPTIONS[paperless_billing],
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
    }
    
    # Handle 'No phone service' and 'No internet service' consistently
    input_data['MultipleLines_Yes'] = 1 if multiple_lines == 'Yes' else 0
    if multiple_lines == 'No phone service': # Default for `No` in original code was `0`
        input_data['MultipleLines_Yes'] = 0

    # For internet service related features, convert 'No internet service' to 'No'
    for feature_name, val in [('OnlineSecurity_Yes', online_security), 
                              ('OnlineBackup_Yes', online_backup), 
                              ('DeviceProtection_Yes', device_protection), 
                              ('TechSupport_Yes', tech_support), 
                              ('StreamingTV_Yes', streaming_tv), 
                              ('StreamingMovies_Yes', streaming_movies)]:
        if val == 'No internet service':
            input_data[feature_name] = 0
        else:
            input_data[feature_name] = YES_NO_OPTIONS[val]

    # One-hot encode internet service, contract, and payment method
    # Initialize all one-hot columns to 0
    for opt in INTERNET_SERVICE_OPTIONS.values():
        if opt != 'InternetService_DSL': # 'DSL' is baseline from drop_first=True, if exists
             input_data[opt] = 0
    for opt in CONTRACT_OPTIONS.values():
        if opt != 'Contract_Month-to-month': # 'Month-to-month' is baseline from drop_first=True
            input_data[opt] = 0
    for opt in PAYMENT_METHOD_OPTIONS.values():
         if opt != 'PaymentMethod_Electronic check': # 'Electronic check' is baseline from drop_first=True, if exists
            input_data[opt] = 0

    # Set selected one-hot encoded columns to 1
    if internet_service in INTERNET_SERVICE_OPTIONS and internet_service != 'DSL':
        input_data[INTERNET_SERVICE_OPTIONS[internet_service]] = 1
    if contract in CONTRACT_OPTIONS and contract != 'Month-to-month':
        input_data[CONTRACT_OPTIONS[contract]] = 1
    if payment_method in PAYMENT_METHOD_OPTIONS and payment_method != 'Electronic check':
        input_data[PAYMENT_METHOD_OPTIONS[payment_method]] = 1

    # Create a DataFrame from the input features, ensuring all columns from X_train are present
    input_df = pd.DataFrame([input_data])
    
    # Align columns with X_train - essential for correct prediction
    # Fill missing columns (e.g., those not explicitly set above) with 0
    missing_cols = set(X_train_data.columns) - set(input_df.columns)
    for c in missing_cols:
        input_df[c] = 0
    # Ensure the order of columns is the same as in X_train_data
    input_df = input_df[X_train_data.columns]

    # Scale numerical features
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    input_df[numerical_cols] = scaler.transform(input_df[numerical_cols])
    
    # Make prediction
    prediction = model.predict(input_df)
    prediction_proba = model.predict_proba(input_df)[:, 1]
    
    st.subheader('Prediction Result:')
    if prediction[0] == 1:
        st.error(f'The customer is predicted to **CHURN** with a probability of {prediction_proba[0]:.2f}')
    else:
        st.success(f'The customer is predicted **NOT to churn** with a probability of {1 - prediction_proba[0]:.2f}')
    
    st.write("Raw input data:")
    st.write(pd.DataFrame([input_data]))
    st.write("Preprocessed input data for prediction:")
    st.write(input_df)

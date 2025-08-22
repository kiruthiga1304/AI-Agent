import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def load_diabetes_data(csv_path="./data/diabetes.csv"):
    """Loads the diabetes dataset specifically for analytics."""
    try:
        df = pd.read_csv(csv_path)
        print(f"Successfully loaded diabetes data with {len(df)} records")
        return df
    except Exception as e:
        print(f"Error loading diabetes data: {e}")
        # Return sample data for demo purposes
        return pd.DataFrame({
            'Pregnancies': [1, 2, 3, 4, 5],
            'Glucose': [148, 85, 183, 89, 137],
            'BloodPressure': [72, 66, 64, 66, 40],
            'SkinThickness': [35, 29, 0, 23, 35],
            'Insulin': [0, 0, 0, 94, 168],
            'BMI': [33.6, 26.6, 23.3, 28.1, 43.1],
            'DiabetesPedigreeFunction': [0.627, 0.351, 0.672, 0.167, 2.288],
            'Age': [50, 31, 32, 21, 33],
            'Outcome': [1, 0, 1, 0, 1]
        })

def create_diabetes_dashboard(data):
    """Creates diabetes-specific visualizations."""
    figures = {}
    
    # Outcome distribution
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    outcome_counts = data['Outcome'].value_counts()
    colors = ['lightcoral', 'lightgreen']
    ax1.bar(['No Diabetes', 'Diabetes'], outcome_counts.values, color=colors)
    ax1.set_title('Diabetes Diagnosis Distribution')
    ax1.set_ylabel('Number of Patients')
    for i, v in enumerate(outcome_counts.values):
        ax1.text(i, v + 0.5, str(v), ha='center', va='bottom')
    figures['outcome_dist'] = fig1
    
    # Glucose levels by outcome
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    diabetic_glucose = data[data['Outcome'] == 1]['Glucose']
    non_diabetic_glucose = data[data['Outcome'] == 0]['Glucose']
    
    ax2.boxplot([non_diabetic_glucose, diabetic_glucose], 
                labels=['No Diabetes', 'Diabetes'])
    ax2.set_title('Glucose Levels by Diabetes Outcome')
    ax2.set_ylabel('Glucose (mg/dL)')
    figures['glucose_boxplot'] = fig2
    
    return figures

def get_diabetes_insights(data):
    """Generates text insights from the diabetes data."""
    insights = []
    
    total_patients = len(data)
    diabetic_patients = data['Outcome'].sum()
    diabetes_rate = (diabetic_patients / total_patients) * 100
    
    insights.append(f"**Dataset Overview**: {total_patients} patients, {diabetes_rate:.1f}% diagnosed with diabetes.")
    
    # Glucose insights
    avg_glucose_diabetic = data[data['Outcome'] == 1]['Glucose'].mean()
    avg_glucose_non_diabetic = data[data['Outcome'] == 0]['Glucose'].mean()
    insights.append(f"**Glucose Levels**: Diabetic patients average {avg_glucose_diabetic:.1f} mg/dL vs {avg_glucose_non_diabetic:.1f} mg/dL for non-diabetic patients.")
    
    # BMI insights
    avg_bmi_diabetic = data[data['Outcome'] == 1]['BMI'].mean()
    avg_bmi_non_diabetic = data[data['Outcome'] == 0]['BMI'].mean()
    insights.append(f"**BMI**: Diabetic patients average {avg_bmi_diabetic:.1f} vs {avg_bmi_non_diabetic:.1f} for non-diabetic patients.")
    
    return insights
def load_sample_data():
    """Loads or creates sample patient data."""
    # In a real scenario, you would load from data/patient_data.csv
    # For demo purposes, we create sample data
    data = pd.DataFrame({
        'patient_id': range(1, 101),
        'age': [20 + i % 60 for i in range(100)],
        'condition': ['Diabetes']*40 + ['Hypertension']*35 + ['Heart Disease']*25,
        'admissions': [1, 2, 1, 3, 1, 2, 1, 4, 1, 2] * 10,
        'risk_score': [i/100 for i in range(100)]
    })
    return data

def create_analytics_dashboard(data):
    """Creates matplotlib figures for the dashboard."""
    figures = {}
    
    # Condition Distribution
    fig1, ax1 = plt.subplots(figsize=(8, 6))
    data['condition'].value_counts().plot(kind='bar', ax=ax1, color='skyblue')
    ax1.set_title('Patient Condition Distribution')
    ax1.set_ylabel('Number of Patients')
    figures['condition_dist'] = fig1
    
    # Age vs Risk Score
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    sns.scatterplot(data=data, x='age', y='risk_score', hue='condition', ax=ax2, alpha=0.7)
    ax2.set_title('Age vs Risk Score by Condition')
    figures['age_risk'] = fig2
    
    # Admissions Distribution
    fig3, ax3 = plt.subplots(figsize=(8, 6))
    data['admissions'].value_counts().sort_index().plot(kind='bar', ax=ax3, color='lightgreen')
    ax3.set_title('Number of Admissions Distribution')
    ax3.set_xlabel('Admissions')
    ax3.set_ylabel('Number of Patients')
    figures['admissions_dist'] = fig3
    
    return figures
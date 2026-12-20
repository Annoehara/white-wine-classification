# Student ID: 13890282
# Student Name: 阮世國寶-Jeff

import streamlit as st  # Create the web application
import pandas as pd  # Handle the dataset
import matplotlib.pyplot as plt  # Create charts
from pathlib import Path  # Manage file paths
from sklearn.model_selection import train_test_split  # Split the dataset
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier  # Import ensemble models
from sklearn.linear_model import LogisticRegression  # Import logistic regression
from sklearn.preprocessing import StandardScaler  # Standardize features
from sklearn.pipeline import make_pipeline  # Create preprocessing pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, ConfusionMatrixDisplay, classification_report  # Import evaluation metrics

st.set_page_config(page_title="White Wine Classifier", layout="wide")  # Configure the page

st.title("White Wine Quality Classification")  # Display the application title
st.caption("Machine Learning Assignment Two | 13890282 | Nguyen The Quoc Bao")  # Display student information

@st.cache_data  # Cache the dataset
def load_data():  # Define the data loading function
    path = Path(__file__).parent / "winequality-white.csv"  # Locate the CSV file
    data = pd.read_csv(path, sep=";")  # Read the semicolon-separated dataset
    return data.drop_duplicates().dropna()  # Remove duplicate and missing records

df = load_data()  # Load the cleaned dataset
X = df.drop(columns=["quality"])  # Select the eleven input features
y = df["quality"]  # Select the target variable

@st.cache_resource  # Cache the trained models
def train_models(X, y):  # Define the model training function
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)  # Create an 80/20 stratified split

    models = {  # Define three classification models
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),  # Train multiple decision trees
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, random_state=42, n_jobs=-1),  # Train randomized decision trees
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))  # Scale data and classify quality
    }  # Finish defining models

    results = []  # Store evaluation results

    for name, model in models.items():  # Loop through all classifiers
        model.fit(X_train, y_train)  # Train the classifier
        pred = model.predict(X_test)  # Predict the test labels
        results.append({  # Store model evaluation metrics
            "Model": name,  # Store the model name
            "Accuracy": accuracy_score(y_test, pred),  # Calculate accuracy
            "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),  # Calculate weighted precision
            "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),  # Calculate weighted recall
            "F1-score": f1_score(y_test, pred, average="weighted", zero_division=0),  # Calculate weighted F1-score
            "Macro F1": f1_score(y_test, pred, average="macro", zero_division=0)  # Evaluate performance across all classes
        })  # Finish recording the metrics

    return models, pd.DataFrame(results), X_test, y_test  # Return trained models and test results

models, results, X_test, y_test = train_models(X, y)  # Train and evaluate all models

st.sidebar.header("Navigation")  # Create the sidebar heading

page = st.sidebar.radio("Select a page", ["Dataset Overview", "Model Evaluation", "Wine Prediction"])  # Create navigation options

if page == "Dataset Overview":  # Display the dataset section
    st.header("Dataset Overview")  # Display the section heading

    c1, c2, c3 = st.columns(3)  # Create three statistic cards
    c1.metric("Cleaned Samples", len(df))  # Show the number of samples
    c2.metric("Input Features", X.shape[1])  # Show the number of features
    c3.metric("Quality Classes", y.nunique())  # Show the number of classes

    st.subheader("Dataset Preview")  # Display the preview heading
    st.dataframe(df.head(20), use_container_width=True)  # Display sample records

    st.subheader("Wine Quality Distribution")  # Display the distribution heading
    st.bar_chart(y.value_counts().sort_index())  # Plot the target distribution

    st.subheader("Descriptive Statistics")  # Display statistics heading
    st.dataframe(df.describe(), use_container_width=True)  # Display descriptive statistics

elif page == "Model Evaluation":  # Display model evaluation
    st.header("Model Performance Comparison")  # Display the section heading

    st.dataframe(results.style.format(precision=4, subset=results.columns[1:]), use_container_width=True)  # Display the evaluation table

    st.bar_chart(results.set_index("Model"))  # Compare the evaluation metrics

    best = results.loc[results["Macro F1"].idxmax()]  # Identify the best model by macro F1
    st.success(f"Highest test-set Macro F1: {best['Model']} ({best['Macro F1']:.4f})")  # Display the best observed result

    selected = st.selectbox("Select classifier", list(models.keys()))  # Select a classifier
    prediction = models[selected].predict(X_test)  # Generate test predictions

    st.subheader("Confusion Matrix")  # Display the matrix heading
    labels = sorted(y.unique())  # Get all quality classes
    cm = confusion_matrix(y_test, prediction, labels=labels)  # Calculate the confusion matrix
    fig, ax = plt.subplots(figsize=(7, 5))  # Create a figure
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, cmap="Blues")  # Plot the confusion matrix
    st.pyplot(fig)  # Display the figure
    plt.close(fig)  # Release figure resources

    st.subheader("Classification Report")  # Display the classification report heading
    report = classification_report(y_test, prediction, labels=labels, output_dict=True, zero_division=0)  # Generate the report
    st.dataframe(pd.DataFrame(report).transpose(), use_container_width=True)  # Display per-class evaluation

elif page == "Wine Prediction":  # Display the prediction section
    st.header("Predict White Wine Quality")  # Display the heading
    selected = st.selectbox("Machine Learning Model", list(models.keys()))  # Select a prediction model

    with st.form("prediction_form"):  # Create the prediction form
        inputs = {}  # Store the feature values
        columns = st.columns(3)  # Create three input columns

        for i, feature in enumerate(X.columns):  # Loop through all input features
            with columns[i % 3]:  # Select the appropriate column
                inputs[feature] = st.number_input(feature.title(), min_value=float(X[feature].min()), max_value=float(X[feature].max()), value=float(X[feature].median()), format="%.5f")  # Create a numeric input

        submitted = st.form_submit_button("Predict Wine Quality")  # Create the prediction button

    if submitted:  # Run prediction after form submission
        sample = pd.DataFrame([inputs], columns=X.columns)  # Convert the inputs into a dataframe
        model = models[selected]  # Access the selected model
        quality = int(model.predict(sample)[0])  # Predict the quality score
        probabilities = model.predict_proba(sample)[0]  # Calculate class probabilities

        st.success(f"Predicted Wine Quality: {quality}/10")  # Display the predicted quality
        st.metric("Predicted Class Probability", f"{max(probabilities):.2%}")  # Display the estimated probability

        probability_df = pd.DataFrame({"Quality": model.classes_.astype(str), "Probability": probabilities})  # Prepare probability data
        st.bar_chart(probability_df.set_index("Quality"))  # Display prediction probabilities
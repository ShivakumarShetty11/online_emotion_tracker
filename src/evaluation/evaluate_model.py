from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import shap
import lime
import lime.lime_tabular
import matplotlib.pyplot as plt

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
    print(f"Precision: {precision_score(y_test, y_pred, average='weighted')}")
    print(f"Recall: {recall_score(y_test, y_pred, average='weighted')}")
    print(f"F1-Score: {f1_score(y_test, y_pred, average='weighted')}")
    # For AUC-ROC, assuming binary or multi-class
    if len(set(y_test)) == 2:
        y_prob = model.predict_proba(X_test)[:, 1]
        print(f"AUC-ROC: {roc_auc_score(y_test, y_prob)}")

def explain_with_shap(model, X_train, X_test):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    shap.summary_plot(shap_values, X_test)

def explain_with_lime(model, X_train, X_test, instance):
    explainer = lime.lime_tabular.LimeTabularExplainer(X_train.values, feature_names=X_train.columns, class_names=['Positive', 'Negative', 'Neutral', 'Sarcasm'], discretize_continuous=True)
    exp = explainer.explain_instance(instance, model.predict_proba, num_features=10)
    exp.show_in_notebook()

if __name__ == "__main__":
    # Example
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np
    model = RandomForestClassifier()
    X_train = np.random.rand(100, 10)
    X_test = np.random.rand(20, 10)
    y_train = np.random.randint(0, 4, 100)
    y_test = np.random.randint(0, 4, 20)
    model.fit(X_train, y_train)
    evaluate_model(model, X_test, y_test)
# ===========================
#          models.py
# ===========================

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def split_and_scale(df):
    X = df.drop(columns=['Plant_Health_Status_Encoded'])
    y = df['Plant_Health_Status_Encoded']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=123
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_and_evaluate(X_train_scaled, X_test_scaled, y_train, y_test, scaler):
    sample = [[11.253877038455188,25.908461334752452,20.074510968416348,44.331572397224676,508.5615622927657,7.117488157513776,14.649991544009936,42.20148351930747,47.40343219369773,26.040145161724297,0.708491557155444]]
    sample_scaled = scaler.transform(sample)

    dtree = DecisionTreeClassifier(max_depth=5)
    dtree.fit(X_train_scaled, y_train)
    predictions = dtree.predict(X_test_scaled)
    print("Decision Tree Classification Report:")
    print(classification_report(y_test, predictions))
    cm = confusion_matrix(y_test, predictions)
    print("Decision Tree Confusion Matrix:\n", cm)
    print("Decision Tree Test Accuracy:", accuracy_score(y_test, predictions))
    train_predictions = dtree.predict(X_train_scaled)
    print("Decision Tree Train Accuracy:", accuracy_score(y_train, train_predictions))
    pred_class = dtree.predict(sample_scaled)
    print("Decision Tree Prediction for Sample:", pred_class)

    rfc = RandomForestClassifier(n_estimators=200)
    rfc.fit(X_train_scaled, y_train)
    rfc_predictions = rfc.predict(X_test_scaled)
    print("\nRandom Forest Classification Report:")
    print(classification_report(y_test, rfc_predictions))
    rfc_cm = confusion_matrix(y_test, rfc_predictions)
    print("Random Forest Confusion Matrix:\n", rfc_cm)
    print("Random Forest Test Accuracy:", accuracy_score(y_test, rfc_predictions))
    train_predictions2 = rfc.predict(X_train_scaled)
    print("Random Forest Train Accuracy:", accuracy_score(y_train, train_predictions2))
    pred_class2 = rfc.predict(sample_scaled)
    print("Random Forest Prediction for Sample:", pred_class2)

    knn = KNeighborsClassifier(n_neighbors=6)
    knn.fit(X_train_scaled, y_train)
    knn_predictions = knn.predict(X_test_scaled)
    print("\nKNN Classification Report:")
    print(classification_report(y_test, knn_predictions))
    knn_cm = confusion_matrix(y_test, knn_predictions)
    print("KNN Confusion Matrix:\n", knn_cm)
    print("KNN Test Accuracy:", accuracy_score(y_test, knn_predictions))
    train_predictions3 = knn.predict(X_train_scaled)
    print("KNN Train Accuracy:", accuracy_score(y_train, train_predictions3))
    pred_class3 = knn.predict(sample_scaled)
    print("KNN Prediction for Sample:", pred_class3)
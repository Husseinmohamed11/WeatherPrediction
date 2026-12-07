import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ---------------------------------------------------------
# 1. تحميل البيانات
# ---------------------------------------------------------
df = pd.read_csv('weather_data.csv')
print("أول 5 صفوف من البيانات:")
print(df.head())

# ---------------------------------------------------------
# 2. التحليل البصري (Visualization)
# ---------------------------------------------------------
# توزيع الحالة الجوية (Sunny vs Rainy)
plt.figure(figsize=(6, 4))
sns.countplot(x='Weather_Condition', data=df)
plt.title('Distribution of Sunny vs Rainy Days')
plt.show()

# ---------------------------------------------------------
# 3. تجهيز البيانات (Preprocessing)
# ---------------------------------------------------------
# تحويل الكلام (Sunny, Rainy) إلى أرقام (0, 1)
le = LabelEncoder()
df['Weather_Condition'] = le.fit_transform(df['Weather_Condition'])
# حفظ الـ Encoder لاستخدامه لاحقاً
joblib.dump(le, 'label_encoder.pkl')

print("\nMapping:", dict(zip(le.classes_, le.transform(le.classes_))))

# تحديد المدخلات (Features) والمخرجات (Target)
X = df[['Temperature', 'Humidity', 'Pressure', 'Wind_Speed', 'Cloud_Cover']]
y = df['Weather_Condition']

# تقسيم البيانات (80% تدريب - 20% اختبار)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# توحيد المقاييس (Scaling) - مهم جداً للـ Logistic Regression
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
# حفظ الـ Scaler
joblib.dump(scaler, 'scaler.pkl')

# ---------------------------------------------------------
# 4. بناء الموديل (Modeling)
# ---------------------------------------------------------
# سنستخدم Random Forest كما هو مقترح في الـ Related Works لدقته العالية
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ---------------------------------------------------------
# 5. التقييم (Evaluation)
# ---------------------------------------------------------
y_pred = model.predict(X_test)

print("\n--- Model Evaluation ---")
print("Accuracy Score:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------------------------------------------------
# 6. حفظ الموديل النهائي
# ---------------------------------------------------------
joblib.dump(model, 'weather_model.pkl')
print("\nتم حفظ الموديل بنجاح باسم weather_model.pkl")
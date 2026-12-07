import pandas as pd
import numpy as np

# إعداد عدد العينات
num_samples = 1000

# إنشاء بيانات عشوائية تحاكي الطقس
np.random.seed(42)
data = {
    'Temperature': np.random.uniform(15, 45, num_samples), # درجة الحرارة
    'Humidity': np.random.uniform(20, 100, num_samples),   # الرطوبة
    'Pressure': np.random.uniform(990, 1030, num_samples), # الضغط
    'Wind_Speed': np.random.uniform(0, 30, num_samples),   # سرعة الرياح
    'Cloud_Cover': np.random.uniform(0, 10, num_samples),  # تغطية السحب
}

df = pd.DataFrame(data)

# إنشاء العمود المستهدف (Target) بناءً على منطق بسيط (للتجربة)
# إذا كانت الرطوبة عالية والسحب كثيرة -> ممطر، غير ذلك -> مشمس
def get_weather(row):
    if row['Humidity'] > 70 and row['Cloud_Cover'] > 6:
        return 'Rainy'
    else:
        return 'Sunny'

df['Weather_Condition'] = df.apply(get_weather, axis=1)

# حفظ الملف
df.to_csv('weather_data.csv', index=False)
print("تم إنشاء ملف البيانات: weather_data.csv بنجاح")
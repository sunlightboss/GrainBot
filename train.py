# Файл: train.py
import pandas as pd
from ml_model import SmartIrrigationModel  # Импортируем класс

if __name__ == "__main__":
    df_history = pd.read_csv('/home/nursss/Загрузки/Smart_irrigation_dataset.csv')

    ai_model = SmartIrrigationModel()
    ai_model.train(df_history)
    ai_model.save('production_model_v1.pkl')
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import __main__

# Импортируем твою модель
from ml_model import SmartIrrigationModel


# Загружаем обученную модель
model = SmartIrrigationModel.load('production_model_v1.pkl')

app = FastAPI(title="Smart Irrigation API", description="API для предсказания полива")


# Описываем структуру данных с учетом знаков '%' через Field(alias=...)
class FieldData(BaseModel):
    crop_name: str
    soil_type: str
    crop_age_days: int
    day_of_year: int
    temperature_C: float
    humidity_percent: float = Field(alias="humidity_%")
    rainfall_mm: float
    effective_rainfall_mm: float
    solar_radiation_MJ_m2_day: float
    wind_speed_m_s: float
    field_capacity_percent: float = Field(alias="field_capacity_%")
    wilting_point_percent: float = Field(alias="wilting_point_%")
    soil_moisture_percent: float = Field(alias="soil_moisture_%")
    reference_evapotranspiration_ET0_mm_day: float
    crop_coefficient_Kc: float
    application_efficiency_percent: float = Field(alias="application_efficiency_%")
    root_zone_depth_m: float
    available_water_content_mm_per_m: float
    irrigation_interval_days: int
    p_fraction: float


@app.post("/predict")
async def get_irrigation_recommendation(data: FieldData):
    try:
        # ВАЖНО: by_alias=True вернет ключи со знаками '%', как ждет Pandas!
        input_dict = data.model_dump(by_alias=True)

        # Передаем словарь в ML-модель
        result = model.predict(input_dict)

        # Возвращаем результат
        return {
            "status": "success",
            "prediction": result
        }
    except Exception as e:
        # Если что-то сломается, FastAPI выдаст понятную ошибку
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    # Запуск сервера (reload убрали, чтобы не мешал ML-модели)
    uvicorn.run("api:app", host="127.0.0.1", port=8000)
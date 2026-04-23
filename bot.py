import asyncio
import os
import aiohttp
from dotenv import load_dotenv
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import StatesGroup, State
from aiogram.types import Message, CallbackQuery, InlineKeyboardMarkup, InlineKeyboardButton

# --- НАСТРОЙКИ ---
load_dotenv()
BOT_TOKEN = os.getenv("BOT_TOKEN")
API_URL = "http://127.0.0.1:8000/predict"

bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


# --- 1. ОПРЕДЕЛЯЕМ ШАГИ (FSM) ---
class Form(StatesGroup):
    crop_name = State()  # Кнопки (Культура)
    soil_type = State()  # Кнопки (Почва)
    crop_age = State()  # Текст (число)
    temperature = State()  # Текст (число)
    humidity = State()  # Текст (число)
    soil_moisture = State()  # Текст (число)


# --- 2. КЛАВИАТУРЫ ---
def get_crop_kb():
    # 'Tomato', 'Wheat', 'Maize', 'Rice'
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="🍅 Томат", callback_data="crop_Tomato")],
        [InlineKeyboardButton(text="🌾 Пшеница", callback_data="crop_Wheat")],
        [InlineKeyboardButton(text="🌽 Кукуруза (Maize)", callback_data="crop_Maize")],
        [InlineKeyboardButton(text="🍚 Рис", callback_data="crop_Rice")]
    ])


def get_soil_kb():
    # 'Sandy', 'Silty', 'Clayey', 'Loamy'
    return InlineKeyboardMarkup(inline_keyboard=[
        [InlineKeyboardButton(text="🟡 Песчаная (Sandy)", callback_data="soil_Sandy")],
        [InlineKeyboardButton(text="🌫 Пылеватая (Silty)", callback_data="soil_Silty")],
        [InlineKeyboardButton(text="🟠 Глинистая (Clayey)", callback_data="soil_Clayey")],
        [InlineKeyboardButton(text="🟤 Суглинистая (Loamy)", callback_data="soil_Loamy")]
    ])


# --- 3. ЛОГИКА БОТА ---

# Шаг 1: Старт
@dp.message(Command("start"))
async def cmd_start(message: Message, state: FSMContext):
    await state.clear()
    await message.answer(
        "👋 Привет! Давайте рассчитаем полив.\n\n<b>Шаг 1/6:</b> Выберите вид культуры:",
        reply_markup=get_crop_kb(), parse_mode="HTML"
    )
    await state.set_state(Form.crop_name)


# Шаг 2: Ловим культуру, спрашиваем почву
@dp.callback_query(Form.crop_name, F.data.startswith("crop_"))
async def process_crop(callback: CallbackQuery, state: FSMContext):
    crop = callback.data.split("_")[1]  # Достаем 'Tomato', 'Wheat' и т.д.
    await state.update_data(crop_name=crop)

    await callback.message.edit_text(
        f"✅ Культура: <b>{crop}</b>\n\n<b>Шаг 2/6:</b> Выберите тип почвы:",
        reply_markup=get_soil_kb(), parse_mode="HTML"
    )
    await state.set_state(Form.soil_type)


# Шаг 3: Ловим почву, спрашиваем возраст
@dp.callback_query(Form.soil_type, F.data.startswith("soil_"))
async def process_soil(callback: CallbackQuery, state: FSMContext):
    soil = callback.data.split("_")[1]  # Достаем 'Sandy', 'Silty' и т.д.
    await state.update_data(soil_type=soil)

    await callback.message.edit_text(
        f"✅ Почва: <b>{soil}</b>\n\n<b>Шаг 3/6:</b> Введите возраст культуры (в днях от посадки):",
        parse_mode="HTML"
    )
    await state.set_state(Form.crop_age)


# Шаг 4: Ловим возраст, спрашиваем температуру
@dp.message(Form.crop_age)
async def process_age(message: Message, state: FSMContext):
    if not message.text.isdigit():
        return await message.answer("❌ Пожалуйста, введите целое число (например, 58).")

    await state.update_data(crop_age_days=int(message.text))
    await message.answer("<b>Шаг 4/6:</b> Какая сейчас температура воздуха (°C)?\n<i>Пример: 32.5</i>",
                         parse_mode="HTML")
    await state.set_state(Form.temperature)


# Шаг 5: Ловим температуру, спрашиваем влажность воздуха
@dp.message(Form.temperature)
async def process_temp(message: Message, state: FSMContext):
    try:
        temp = float(message.text.replace(',', '.'))
        await state.update_data(temperature_C=temp)
    except ValueError:
        return await message.answer("❌ Введите число (например, 32.5).")

    await message.answer("<b>Шаг 5/6:</b> Введите влажность воздуха (%)?\n<i>Пример: 65</i>", parse_mode="HTML")
    await state.set_state(Form.humidity)


# Шаг 6: Ловим влажность воздуха, спрашиваем влажность почвы
@dp.message(Form.humidity)
async def process_humidity(message: Message, state: FSMContext):
    try:
        hum = float(message.text.replace(',', '.'))
        await state.update_data(humidity_percent=hum)
    except ValueError:
        return await message.answer("❌ Введите число (например, 65).")

    await message.answer("<b>Шаг 6/6:</b> Введите текущую влажность почвы (%) по датчикам?\n<i>Пример: 20.1</i>",
                         parse_mode="HTML")
    await state.set_state(Form.soil_moisture)


# ФИНАЛ: Ловим влажность почвы, отправляем в API
@dp.message(Form.soil_moisture)
async def process_soil_moisture_and_predict(message: Message, state: FSMContext):
    try:
        soil_moist = float(message.text.replace(',', '.'))
        await state.update_data(soil_moisture_percent=soil_moist)
    except ValueError:
        return await message.answer("❌ Введите число (например, 20.1).")

    user_data = await state.get_data()

    await message.answer("⏳ Все данные собраны! Анализирую с помощью ИИ...")

    # СОБИРАЕМ ИТОГОВЫЙ JSON
    final_payload = {
        'crop_name': user_data['crop_name'],
        'soil_type': user_data['soil_type'],
        'crop_age_days': user_data['crop_age_days'],
        'temperature_C': user_data['temperature_C'],
        'humidity_%': user_data['humidity_percent'],
        'soil_moisture_%': user_data['soil_moisture_percent'],

        # --- Статичные агрономические параметры для модели ---
        'day_of_year': 176,
        'rainfall_mm': 0.0,
        'effective_rainfall_mm': 0.0,
        'solar_radiation_MJ_m2_day': 18.35,
        'wind_speed_m_s': 1.53,
        'field_capacity_%': 30.25,
        'wilting_point_%': 19.59,
        'reference_evapotranspiration_ET0_mm_day': 3.061,
        'crop_coefficient_Kc': 1.027,
        'application_efficiency_%': 78.36,
        'root_zone_depth_m': 0.63,
        'available_water_content_mm_per_m': 176.37,
        'irrigation_interval_days': 7,
        'p_fraction': 0.477
    }

    # Отправляем в FastAPI
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(API_URL, json=final_payload) as response:
                if response.status == 200:
                    data = await response.json()
                    prediction = data["prediction"]
                    needs_water = prediction["needs_irrigation"]
                    volume = prediction["irrigation_volume_m3"]

                    if needs_water:
                        ans = (
                            f"🚨 <b>Нужен полив!</b>\n\n"
                            f"🌱 Культура: <b>{user_data['crop_name']}</b>\n"
                            f"🌍 Почва: <b>{user_data['soil_type']}</b>\n"
                            f"💧 Рекомендуемый объем: <b>{volume} м³ на гектар</b>"
                        )
                    else:
                        ans = (
                            f"✅ <b>Полив не требуется.</b>\n\n"
                            f"🌱 Культура: <b>{user_data['crop_name']}</b>\n"
                            f"Влажности почвы ({user_data['soil_moisture_percent']}%) пока достаточно."
                        )

                    await message.answer(ans, parse_mode="HTML")
                else:
                    await message.answer(f"❌ Ошибка API: {response.status}")
        except Exception as e:
            await message.answer(f"❌ Ошибка связи с сервером ИИ: {e}")

    await state.clear()


async def main():
    print("🤖 Бот запущен!")
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
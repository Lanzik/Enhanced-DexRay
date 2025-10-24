"""
Configuration file for DexRay Telegram Bot
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for the bot"""
    
    # Telegram Bot Token (set in .env file)
    BOT_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')
    
    # Paths
    BASE_DIR = Path(__file__).parent
    MODELS_DIR = BASE_DIR / "models"
    TEMP_DIR = BASE_DIR / "temp"
    
    # Model paths
    BINARY_MODEL_PATH = MODELS_DIR / "best_binary_model.h5"
    FAMILY_MODEL_PATH = MODELS_DIR / "best_family_model.keras"
    FAMILY_ENCODER_PATH = MODELS_DIR / "family_label_encoder.pkl"
    
    # Processing settings
    MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
    SUPPORTED_EXTENSIONS = ['.apk']
    
    # Feature extraction settings
    IMG_SIZE = 224
    SEQUENCE_LENGTH = 4096
    
    # Bot settings
    MAX_CONCURRENT_USERS = 10
    ANALYSIS_TIMEOUT = 300  # 5 minutes
    
    # Messages
    WELCOME_MESSAGE = """
🤖 **سلام! به ربات DexRay خوش آمدید**

من می‌تونم فایل‌های APK شما رو تحلیل کنم و بگم که:

🔍 **مالور هست یا نه** (دقت 83%)
🏷️ **اگه مالوره، چه نوعیه** (12 نوع مختلف)
📱 **اطلاعات کامل APK** (نام، نسخه، مجوزها و...)

🚀 **چطور استفاده کنم؟**
خیلی ساده! فقط فایل APK رو برام بفرست!

⚠️ **نکات مهم:**
• حداکثر حجم: 100MB
• فقط فایل .apk قبوله
• فایلت پس از تحلیل حذف میشه (امن هست)

📤 **الان فایل APK رو بفرست تا شروع کنیم!**
"""
    
    PROCESSING_MESSAGE = """
⏳ **دارم فایل APK رو تحلیل می‌کنم...**

🔄 **مراحل:**
• بررسی فایل ✓
• استخراج ویژگی‌ها...
• تحلیل با هوش مصنوعی...
• آماده‌سازی نتیجه...

⏱️ **کمی صبر کن، تا 1 دقیقه طول میکشه**
"""
    
    ERROR_MESSAGES = {
        'file_too_large': '❌ **فایل خیلی بزرگه!**\n\nحداکثر حجم مجاز: 100MB\nلطفاً فایل کوچکتری بفرست.',
        'invalid_format': '❌ **فرمت فایل اشتباهه!**\n\nفقط فایل‌های .apk رو قبول می‌کنم.\nلطفاً یه فایل APK بفرست.',
        'processing_error': '❌ **مشکلی پیش اومد!**\n\nنتونستم فایل رو تحلیل کنم.\nیه بار دیگه امتحان کن.',
        'model_error': '❌ **خطای سیستم!**\n\nمدل‌های هوش مصنوعی مشکل دارن.\nلطفاً بعداً تلاش کن.',
        'timeout': '⏰ **زمان تموم شد!**\n\nتحلیل خیلی طول کشید.\nدوباره امتحان کن.',
        'concurrent_limit': '⚠️ **خیلی شلوغه!**\n\nالان کاربرای زیادی دارن استفاده می‌کنن.\nکمی صبر کن و دوباره تلاش کن.'
    }

# Validate configuration
def validate_config():
    """Validate configuration settings"""
    if not Config.BOT_TOKEN:
        raise ValueError("TELEGRAM_BOT_TOKEN not found in environment variables")
    
    # Create directories if they don't exist
    Config.MODELS_DIR.mkdir(exist_ok=True)
    Config.TEMP_DIR.mkdir(exist_ok=True)
    
    return True

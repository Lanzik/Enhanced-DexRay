"""
Result Formatter for DexRay Telegram Bot
Handles formatting analysis results for beautiful display
"""
import logging
from typing import Dict, Any, List
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ResultFormatter:
    """Formats analysis results for Telegram display"""
    
    def __init__(self):
        self.emojis = {
            'malware': '🦠',
            'goodware': '✅',
            'family': '🏷️',
            'info': 'ℹ️',
            'warning': '⚠️',
            'error': '❌',
            'success': '✅',
            'processing': '⏳',
            'security': '🔒',
            'stats': '📊',
            'time': '⏱️',
            'file': '📱',
            'shield': '🛡️'
        }
    
    def format_binary_result(self, binary_result: Dict[str, Any]) -> str:
        """Format binary classification result"""
        try:
            class_name = binary_result['class']
            confidence = binary_result['confidence']
            is_malware = binary_result['is_malware']
            
            # Choose emoji and status
            emoji = self.emojis['malware'] if is_malware else self.emojis['goodware']
            status = "**مخرب (Malware)**" if is_malware else "**سالم (Goodware)**"
            
            # Confidence level description
            if confidence >= 0.9:
                conf_desc = "بسیار بالا"
            elif confidence >= 0.8:
                conf_desc = "بالا"
            elif confidence >= 0.7:
                conf_desc = "متوسط"
            elif confidence >= 0.6:
                conf_desc = "پایین"
            else:
                conf_desc = "بسیار پایین"
            
            result = f"""
{emoji} **تحلیل باینری**
━━━━━━━━━━━━━━━━━━━━━
📊 **وضعیت:** {status}
🎯 **اطمینان:** {confidence:.1%} ({conf_desc})
"""
            
            return result.strip()
            
        except Exception as e:
            logger.error(f"Error formatting binary result: {str(e)}")
            return f"{self.emojis['error']} خطا در فرمت‌بندی نتیجه باینری"
    
    def format_family_result(self, family_result: Dict[str, Any]) -> str:
        """Format family classification result"""
        try:
            predicted_family = family_result['predicted_family']
            confidence = family_result['confidence']
            top_predictions = family_result['top_predictions']
            
            # Main prediction
            result = f"""
{self.emojis['family']} **تحلیل خانواده مالور**
━━━━━━━━━━━━━━━━━━━━━
🏆 **خانواده اصلی:** `{predicted_family}`
🎯 **اطمینان:** {confidence:.1%}

📋 **سه پیش‌بینی برتر:**
"""
            
            # Top 3 predictions
            for pred in top_predictions:
                rank_emoji = ['🥇', '🥈', '🥉'][pred['rank'] - 1]
                result += f"{rank_emoji} `{pred['family']}` - {pred['confidence']:.1%}\n"
            
            return result.strip()
            
        except Exception as e:
            logger.error(f"Error formatting family result: {str(e)}")
            return f"{self.emojis['error']} خطا در فرمت‌بندی نتیجه خانواده"
    
    def format_apk_info(self, apk_info: Dict[str, Any]) -> str:
        """Format APK information"""
        try:
            if not apk_info:
                return f"{self.emojis['warning']} اطلاعات APK در دسترس نیست"
            
            # Basic info
            result = f"""
{self.emojis['file']} **اطلاعات APK**
━━━━━━━━━━━━━━━━━━━━━
📱 **نام برنامه:** `{apk_info.get('app_name', 'نامشخص')}`
📦 **نام بسته:** `{apk_info.get('package_name', 'نامشخص')}`
🔢 **نسخه:** `{apk_info.get('version_name', 'نامشخص')} ({apk_info.get('version_code', 'نامشخص')})`
📏 **حجم فایل:** {self._format_file_size(apk_info.get('file_size', 0))}
"""
            
            # SDK versions
            min_sdk = apk_info.get('min_sdk')
            target_sdk = apk_info.get('target_sdk')
            if min_sdk or target_sdk:
                result += f"\n🎯 **SDK:** حداقل {min_sdk or 'نامشخص'} - هدف {target_sdk or 'نامشخص'}"
            
            # Permissions count
            permissions = apk_info.get('permissions', [])
            if permissions:
                result += f"\n🔐 **مجوزها:** {len(permissions)} مجوز"
            
            # Components count
            activities = apk_info.get('activities', [])
            services = apk_info.get('services', [])
            receivers = apk_info.get('receivers', [])
            
            if activities or services or receivers:
                result += f"\n🧩 **اجزا:** {len(activities)} Activity, {len(services)} Service, {len(receivers)} Receiver"
            
            return result.strip()
            
        except Exception as e:
            logger.error(f"Error formatting APK info: {str(e)}")
            return f"{self.emojis['error']} خطا در فرمت‌بندی اطلاعات APK"
    
    def format_complete_result(self, analysis_result: Dict[str, Any], apk_info: Dict[str, Any] = None) -> str:
        """Format complete analysis result"""
        try:
            result_parts = []
            
            # Header
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            header = f"""
🤖 **گزارش تحلیل DexRay**
{self.emojis['time']} {timestamp}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""
            result_parts.append(header.strip())
            
            # Binary analysis
            binary_result = analysis_result.get('binary')
            if binary_result:
                result_parts.append(self.format_binary_result(binary_result))
            
            # Family analysis (if available)
            family_result = analysis_result.get('family')
            if family_result:
                result_parts.append(self.format_family_result(family_result))
            
            # APK information
            if apk_info:
                result_parts.append(self.format_apk_info(apk_info))
            
            # Security recommendation
            if binary_result and binary_result.get('is_malware'):
                recommendation = f"""
{self.emojis['warning']} **توصیه امنیتی**
━━━━━━━━━━━━━━━━━━━━━
{self.emojis['shield']} این فایل به عنوان مالور شناسایی شده است
{self.emojis['warning']} از نصب و اجرای آن خودداری کنید
{self.emojis['security']} فایل را از دستگاه خود حذف کنید
"""
                result_parts.append(recommendation.strip())
            else:
                safe_note = f"""
{self.emojis['success']} **وضعیت امنیت**
━━━━━━━━━━━━━━━━━━━━━
{self.emojis['shield']} این فایل سالم تشخیص داده شده است
{self.emojis['info']} با این حال همیشه از منابع معتبر دانلود کنید
"""
                result_parts.append(safe_note.strip())
            
            # Footer
            footer = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
{self.emojis['info']} **نکته:** این تحلیل بر اساس الگوریتم‌های یادگیری ماشین انجام شده است
{self.emojis['security']} **امنیت:** فایل شما پس از تحلیل حذف شده است
"""
            result_parts.append(footer.strip())
            
            return "\n\n".join(result_parts)
            
        except Exception as e:
            logger.error(f"Error formatting complete result: {str(e)}")
            return f"{self.emojis['error']} خطا در فرمت‌بندی نتایج"
    
    def format_error_message(self, error_message: str) -> str:
        """Format error message"""
        return f"{self.emojis['error']} **خطا در تحلیل**\n\n{error_message}"
    
    def format_processing_status(self, step: str) -> str:
        """Format processing status message"""
        steps = {
            'upload': f"{self.emojis['processing']} دریافت فایل...",
            'validation': f"{self.emojis['processing']} بررسی اعتبار فایل...",
            'extraction': f"{self.emojis['processing']} استخراج ویژگی‌ها...",
            'binary_analysis': f"{self.emojis['processing']} تحلیل باینری...",
            'family_analysis': f"{self.emojis['processing']} تحلیل خانواده...",
            'formatting': f"{self.emojis['processing']} آماده‌سازی نتایج...",
            'cleanup': f"{self.emojis['processing']} پاک‌سازی فایل‌های موقت..."
        }
        
        return steps.get(step, f"{self.emojis['processing']} در حال پردازش...")
    
    def _format_file_size(self, size_bytes: int) -> str:
        """Format file size in human readable format"""
        if size_bytes == 0:
            return "0 B"
        
        size_names = ["B", "KB", "MB", "GB"]
        i = 0
        while size_bytes >= 1024 and i < len(size_names) - 1:
            size_bytes /= 1024.0
            i += 1
        
        return f"{size_bytes:.1f} {size_names[i]}"
    
    def format_help_message(self) -> str:
        """Format help message"""
        return f"""
{self.emojis['info']} **راهنمای استفاده از ربات DexRay**

🎯 **قابلیت‌ها:**
• تشخیص مالور از فایل‌های APK
• شناسایی نوع و خانواده مالور
• ارائه اطلاعات کامل APK

📤 **نحوه استفاده:**
1. فایل APK خود را ارسال کنید
2. منتظر تحلیل بمانید (معمولاً کمتر از 1 دقیقه)
3. نتایج تحلیل را دریافت کنید

⚠️ **محدودیت‌ها:**
• حداکثر حجم فایل: 100MB
• فقط فایل‌های APK پشتیبانی می‌شوند
• حداکثر 10 کاربر همزمان

🔒 **امنیت:**
• فایل‌های شما پس از تحلیل حذف می‌شوند
• هیچ اطلاعاتی ذخیره نمی‌شود
• تمام ارتباطات رمزگذاری شده است

📞 **پشتیبانی:**
در صورت بروز مشکل، با پشتیبانی تماس بگیرید.
"""

# Global formatter instance
result_formatter = ResultFormatter()

def get_result_formatter() -> ResultFormatter:
    """Get the global result formatter instance"""
    return result_formatter

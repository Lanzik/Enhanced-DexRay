"""
Telegram Bot Handlers for DexRay
Handles all bot interactions and message processing
"""
import os
import asyncio
import logging
from typing import Dict, Set
from datetime import datetime, timedelta

from telegram import Update, Document
from telegram.ext import (
    Application, CommandHandler, MessageHandler, 
    filters, ContextTypes, CallbackContext
)
from telegram.constants import ParseMode

from config import Config, validate_config
from model_loader import get_model_loader
from apk_processor import get_apk_processor
from result_formatter import get_result_formatter

# Configure logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)

class DexRayBot:
    """Main bot class handling all interactions"""
    
    def __init__(self):
        self.model_loader = get_model_loader()
        self.apk_processor = get_apk_processor()
        self.result_formatter = get_result_formatter()
        
        # User management
        self.active_users: Set[int] = set()
        self.user_last_activity: Dict[int, datetime] = {}
        
        # Rate limiting
        self.user_request_count: Dict[int, int] = {}
        self.user_request_reset: Dict[int, datetime] = {}
        
    async def start_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /start command"""
        try:
            user_id = update.effective_user.id
            logger.info(f"User {user_id} started the bot")
            
            await update.message.reply_text(
                Config.WELCOME_MESSAGE,
                parse_mode=ParseMode.MARKDOWN
            )
            
        except Exception as e:
            logger.error(f"Error in start command: {str(e)}")
            await update.message.reply_text("❌ خطا در راه‌اندازی ربات")
    
    async def help_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /help command"""
        try:
            help_message = self.result_formatter.format_help_message()
            await update.message.reply_text(
                help_message,
                parse_mode=ParseMode.MARKDOWN
            )
            
        except Exception as e:
            logger.error(f"Error in help command: {str(e)}")
            await update.message.reply_text("❌ خطا در نمایش راهنما")
    
    async def status_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle /status command"""
        try:
            model_info = self.model_loader.get_model_info()
            active_users = len(self.active_users)
            
            status_message = f"""
🤖 **وضعیت ربات DexRay**
━━━━━━━━━━━━━━━━━━━━━

📊 **مدل‌ها:**
• باینری: {'✅ بارگذاری شده' if model_info['loaded'] else '❌ بارگذاری نشده'}
• خانواده: {'✅ بارگذاری شده' if model_info['loaded'] else '❌ بارگذاری نشده'}

👥 **کاربران:**
• فعال: {active_users}/{Config.MAX_CONCURRENT_USERS}

⏱️ **آخرین بروزرسانی:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
            
            await update.message.reply_text(
                status_message,
                parse_mode=ParseMode.MARKDOWN
            )
            
        except Exception as e:
            logger.error(f"Error in status command: {str(e)}")
            await update.message.reply_text("❌ خطا در نمایش وضعیت")
    
    async def handle_document(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle document uploads (APK files)"""
        try:
            user_id = update.effective_user.id
            document: Document = update.message.document
            
            logger.info(f"User {user_id} uploaded document: {document.file_name}")
            
            # Check concurrent users limit
            if not await self._check_user_limits(update, user_id):
                return
            
            # Add user to active users
            self.active_users.add(user_id)
            self.user_last_activity[user_id] = datetime.now()
            
            try:
                # Send processing message
                processing_msg = await update.message.reply_text(
                    Config.PROCESSING_MESSAGE,
                    parse_mode=ParseMode.MARKDOWN
                )
                
                # Process the APK file
                result = await self._process_apk_document(document, user_id, processing_msg)
                
                if result['success']:
                    # Format and send results
                    formatted_result = self.result_formatter.format_complete_result(
                        result['analysis'], 
                        result['apk_info']
                    )
                    
                    await processing_msg.edit_text(
                        formatted_result,
                        parse_mode=ParseMode.MARKDOWN
                    )
                    
                    logger.info(f"✅ Successfully processed APK for user {user_id}")
                    
                else:
                    # Send error message
                    error_message = self.result_formatter.format_error_message(result['error'])
                    await processing_msg.edit_text(error_message)
                    
                    logger.warning(f"❌ Failed to process APK for user {user_id}: {result['error']}")
                
            finally:
                # Clean up user session
                self.active_users.discard(user_id)
                self.apk_processor.cleanup_temp_files(user_id)
                
        except Exception as e:
            logger.error(f"Error handling document: {str(e)}")
            await update.message.reply_text(
                self.result_formatter.format_error_message(Config.ERROR_MESSAGES['processing_error'])
            )
    
    async def _process_apk_document(self, document: Document, user_id: int, processing_msg) -> Dict:
        """Process APK document"""
        try:
            # Update status
            await processing_msg.edit_text(
                self.result_formatter.format_processing_status('upload')
            )
            
            # Download file
            file = await document.get_file()
            temp_file_path = self.apk_processor.get_temp_file_path(user_id, document.file_name)
            
            await file.download_to_drive(temp_file_path)
            
            # Update status
            await processing_msg.edit_text(
                self.result_formatter.format_processing_status('validation')
            )
            
            # Process APK
            processing_result = self.apk_processor.process_apk_file(temp_file_path, user_id)
            
            if not processing_result['success']:
                return {
                    'success': False,
                    'error': processing_result['error']
                }
            
            # Update status
            await processing_msg.edit_text(
                self.result_formatter.format_processing_status('binary_analysis')
            )
            
            # Run ML analysis
            binary_features = processing_result['binary_features']
            family_features = processing_result['family_features']
            analysis_result = self.model_loader.predict_complete(binary_features, family_features)
            
            return {
                'success': True,
                'analysis': analysis_result,
                'apk_info': processing_result['apk_info']
            }
            
        except Exception as e:
            logger.error(f"Error processing APK document: {str(e)}")
            return {
                'success': False,
                'error': Config.ERROR_MESSAGES['processing_error']
            }
    
    async def _check_user_limits(self, update: Update, user_id: int) -> bool:
        """Check user limits and rate limiting"""
        try:
            # Check concurrent users
            if len(self.active_users) >= Config.MAX_CONCURRENT_USERS:
                if user_id not in self.active_users:
                    await update.message.reply_text(Config.ERROR_MESSAGES['concurrent_limit'])
                    return False
            
            # Check rate limiting (max 5 requests per hour)
            now = datetime.now()
            
            # Reset counter if needed
            if user_id in self.user_request_reset:
                if now > self.user_request_reset[user_id]:
                    self.user_request_count[user_id] = 0
                    self.user_request_reset[user_id] = now + timedelta(hours=1)
            else:
                self.user_request_count[user_id] = 0
                self.user_request_reset[user_id] = now + timedelta(hours=1)
            
            # Check request count
            if self.user_request_count[user_id] >= 5:
                await update.message.reply_text(
                    "⚠️ شما به حد مجاز درخواست رسیده‌اید. لطفاً یک ساعت صبر کنید."
                )
                return False
            
            # Increment counter
            self.user_request_count[user_id] += 1
            
            return True
            
        except Exception as e:
            logger.error(f"Error checking user limits: {str(e)}")
            return True  # Allow on error
    
    async def handle_text_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle text messages"""
        try:
            message_text = update.message.text.lower()
            
            if any(word in message_text for word in ['سلام', 'hello', 'hi', 'start']):
                await self.start_command(update, context)
            elif any(word in message_text for word in ['راهنما', 'help', 'کمک']):
                await self.help_command(update, context)
            elif any(word in message_text for word in ['وضعیت', 'status']):
                await self.status_command(update, context)
            else:
                await update.message.reply_text(
                    "🤔 **متوجه نشدم چی می‌خوای!**\n\n"
                    "📤 **فایل APK بفرست** تا تحلیلش کنم\n\n"
                    "یا از این دستورات استفاده کن:\n"
                    "• /start - شروع مجدد\n"
                    "• /help - راهنمای کامل\n"
                    "• /status - وضعیت ربات",
                    parse_mode=ParseMode.MARKDOWN
                )
                
        except Exception as e:
            logger.error(f"Error handling text message: {str(e)}")
    
    async def error_handler(self, update: Update, context: ContextTypes.DEFAULT_TYPE):
        """Handle errors"""
        logger.error(f"Update {update} caused error {context.error}")
        
        if update and update.message:
            await update.message.reply_text(
                "❌ خطای غیرمنتظره‌ای رخ داد. لطفاً دوباره تلاش کنید."
            )
    
    def setup_handlers(self, application: Application):
        """Setup bot handlers"""
        # Command handlers
        application.add_handler(CommandHandler("start", self.start_command))
        application.add_handler(CommandHandler("help", self.help_command))
        application.add_handler(CommandHandler("status", self.status_command))
        
        # Document handler (for APK files)
        application.add_handler(MessageHandler(filters.Document.ALL, self.handle_document))
        
        # Text message handler
        application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, self.handle_text_message))
        
        # Error handler
        application.add_error_handler(self.error_handler)
        
        logger.info("✅ Bot handlers setup complete")

async def initialize_bot() -> bool:
    """Initialize bot components"""
    try:
        logger.info("🚀 Initializing DexRay Telegram Bot...")
        
        # Validate configuration
        validate_config()
        logger.info("✅ Configuration validated")
        
        # Initialize models
        if not get_model_loader().load_models():
            logger.error("❌ Failed to load models")
            return False
        
        logger.info("✅ Models loaded successfully")
        return True
        
    except Exception as e:
        logger.error(f"❌ Failed to initialize bot: {str(e)}")
        return False

async def main():
    """Main function to run the bot"""
    try:
        # Initialize bot
        if not await initialize_bot():
            logger.error("❌ Bot initialization failed")
            return
        
        # Create application
        application = Application.builder().token(Config.BOT_TOKEN).build()
        
        # Setup bot handlers
        bot = DexRayBot()
        bot.setup_handlers(application)
        
        logger.info("🤖 DexRay Telegram Bot is starting...")
        logger.info(f"🔧 Max concurrent users: {Config.MAX_CONCURRENT_USERS}")
        logger.info(f"📁 Temp directory: {Config.TEMP_DIR}")
        
        # Run bot
        async with application:
            await application.start()
            await application.updater.start_polling(allowed_updates=Update.ALL_TYPES)
            logger.info("✅ Bot is now running and listening for messages...")
            
            # Keep the bot running
            try:
                await asyncio.Event().wait()
            except KeyboardInterrupt:
                logger.info("🛑 Received stop signal")
            finally:
                await application.updater.stop()
                await application.stop()
        
    except KeyboardInterrupt:
        logger.info("🛑 Bot stopped by user")
    except Exception as e:
        logger.error(f"❌ Bot error: {str(e)}")

if __name__ == "__main__":
    asyncio.run(main())

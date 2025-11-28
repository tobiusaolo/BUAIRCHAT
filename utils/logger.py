import logging
import sys
from typing import Optional
from loguru import logger
from config import settings

class InterceptHandler(logging.Handler):
    """Intercept standard logging messages and redirect them to loguru."""
    
    def emit(self, record):
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno

        frame, depth = logging.currentframe(), 2
        while frame.f_code.co_filename == logging.__file__:
            frame = frame.f_back
            depth += 1

        logger.opt(depth=depth, exception=record.exc_info).log(
            level, record.getMessage()
        )

def setup_logging(
    log_level: Optional[str] = None,
    log_format: Optional[str] = None,
    enable_console: bool = True,
    enable_file: bool = False,  # Disable file logging for now
    log_file: str = "logs/app.log"
):
    """Setup application logging configuration."""
    
    # Remove default loguru handler
    logger.remove()
    
    # Set log level
    level = log_level or settings.log_level
    format_str = log_format or "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
    
    # Console logging
    if enable_console:
        logger.add(
            sys.stdout,
            format=format_str,
            level=level,
            colorize=True,
            backtrace=True,
            diagnose=True
        )
    
    # File logging (disabled for debugging)
    if enable_file:
        # Ensure log directory exists
        import os
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        logger.add(
            log_file,
            format=format_str,
            level=level,
            rotation="10 MB",
            retention="30 days",
            compression="zip",
            backtrace=True,
            diagnose=True
        )
    
    # Intercept standard logging
    logging.basicConfig(handlers=[InterceptHandler()], level=0, force=True)
    
    # Set loguru as the default logger for the application
    logging.getLogger().handlers = [InterceptHandler()]
    
    return logger

# Initialize logger
app_logger = setup_logging()

def get_logger(name: str) -> "logger":
    """Get a logger instance with the specified name."""
    return app_logger.bind(name=name)

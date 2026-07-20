"""
monitor.py - Directory Watcher (Component A)

Uses the watchdog library to monitor the KIRO PHOTO folder for new image files.
When a new valid image is detected, triggers the processing pipeline after a
debounce delay to ensure the file has finished copying.
"""

import os
import sys
import time
import json
import logging
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from processor import process_images

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def load_config(config_path="config.json"):
    """Load configuration from config.json."""
    with open(config_path, "r") as f:
        return json.load(f)


class ImageCreatedHandler(FileSystemEventHandler):
    """
    Handles file system events for newly created image files.
    Implements debounce logic to ensure files are fully written before processing.
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.valid_extensions = tuple(
            ext.lower() for ext in config["valid_extensions"]
        )
        self.debounce_seconds = config["debounce_seconds"]
        self.watch_folder = os.path.abspath(config["watch_folder"])
        self.output_folder = os.path.abspath(config["output_folder"])
        self._processing = False

    def on_created(self, event):
        """Called when a file or directory is created."""
        # Ignore directory creation events
        if event.is_directory:
            return

        file_path = os.path.abspath(event.src_path)

        # Ignore files created in the outputs subfolder to prevent recursive loops
        if file_path.startswith(self.output_folder):
            logger.debug(f"Ignoring output file: {file_path}")
            return

        # Filter: only process valid image extensions
        _, ext = os.path.splitext(file_path)
        if ext.lower() not in self.valid_extensions:
            logger.debug(f"Ignoring non-image file: {file_path}")
            return

        logger.info(f"New image detected: {os.path.basename(file_path)}")

        # Prevent concurrent processing
        if self._processing:
            logger.info("Processing already in progress, skipping trigger.")
            return

        self._processing = True
        try:
            # Debounce: wait for the file to finish copying
            logger.info(
                f"Waiting {self.debounce_seconds}s for file copy to complete..."
            )
            time.sleep(self.debounce_seconds)

            # Trigger the processing pipeline
            logger.info("Triggering image processing pipeline...")
            process_images(self.config)
            logger.info("Processing complete.")
        except Exception as e:
            logger.error(f"Error during processing: {e}", exc_info=True)
        finally:
            self._processing = False


def main():
    """Main entry point: start the directory watcher."""
    # Determine config path
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.json"

    if not os.path.exists(config_path):
        logger.error(f"Configuration file not found: {config_path}")
        sys.exit(1)

    config = load_config(config_path)
    watch_folder = config["watch_folder"]

    # Ensure the watch folder exists
    if not os.path.isdir(watch_folder):
        logger.info(f"Creating watch folder: {watch_folder}")
        os.makedirs(watch_folder, exist_ok=True)

    # Ensure the output folder exists
    output_folder = config["output_folder"]
    if not os.path.isdir(output_folder):
        os.makedirs(output_folder, exist_ok=True)

    logger.info(f"Monitoring folder: {os.path.abspath(watch_folder)}")
    logger.info(f"Valid extensions: {config['valid_extensions']}")
    logger.info(f"Debounce delay: {config['debounce_seconds']}s")
    logger.info("Press Ctrl+C to stop.\n")

    # Set up the observer
    event_handler = ImageCreatedHandler(config)
    observer = Observer()
    observer.schedule(event_handler, watch_folder, recursive=False)
    observer.start()

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("\nStopping watcher...")
        observer.stop()

    observer.join()
    logger.info("Watcher stopped.")


if __name__ == "__main__":
    main()

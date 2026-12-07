import os
import sys
import logging
from config_loader import CFG
from db.repository import Repository
from utils.notifier import Notifier
from utils.video_pipeline import VideoPipeline

logging.basicConfig(level=logging.DEBUG)

repo = Repository("data/ppe_monitor.db")
notifier = Notifier(cooldown_seconds=60)
pipeline = VideoPipeline(repo=repo, notifier=notifier)
pipeline.start(source="data/videos/8964731-uhd_3840_2160_25fps.mp4", name="Test")

import time
time.sleep(3)
print("Running:", pipeline.is_running)
frame = pipeline.latest_frame()
print("Frame type:", type(frame), "Size:", len(frame) if frame else 0)
pipeline.stop()

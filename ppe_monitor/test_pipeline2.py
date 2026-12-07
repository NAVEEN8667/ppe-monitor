import logging
from db.repository import Repository
from utils.notifier import Notifier
from utils.video_pipeline import VideoPipeline

logging.basicConfig(level=logging.DEBUG)
pipeline = VideoPipeline(repo=Repository("data/ppe_monitor.db"), notifier=Notifier(cooldown_seconds=60))
pipeline.start(source="data/videos/8964731-uhd_3840_2160_25fps.mp4", name="Test")

import time
start_t = time.time()
while time.time() - start_t < 15:
    frame = pipeline.latest_frame()
    if frame is not None:
        print("GOT FRAME OF SIZE", len(frame))
        break
    time.sleep(0.5)
else:
    print("NO FRAME AFTER 15 SECONDS")
pipeline.stop()

"""
app.py
------
Main Flask application entry point for the Smart Construction Site Safety
Monitoring system.

Run with:
    .venv\\Scripts\\python.exe app.py

Environment Variables:
    YOLO_MODEL_PATH          — Path to a trained best.pt file.
    FLASK_DEBUG              — "true" / "false"
    TELEGRAM_BOT_TOKEN       — optional alerting
    TELEGRAM_CHAT_ID         — optional alerting

Routes (original image pipeline — unchanged):
    GET  /                   — Home page (upload form)
    POST /analyse            — Process uploaded image, redirect to dashboard
    GET  /dashboard/<id>     — Show analysis results and charts
    GET  /report/<id>        — View printable HTML report
    GET  /download/<id>      — Download HTML report file
    GET  /uploads/<filename> — Serve uploaded images

Routes (new video pipeline — Phase 1–4):
    GET  /live               — Live monitoring dashboard
    POST /session/start      — Start a new monitoring session
    POST /session/stop       — Stop the running session
    GET  /stream             — MJPEG stream of annotated frames
    GET  /events             — SSE endpoint pushing violation toasts
    GET  /history            — Session history list
    GET  /history/<sid>      — Per-session analytics + violation table
    GET  /snapshots/<fname>  — Serve snapshot images
    GET  /api/status         — JSON pipeline status
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from datetime import datetime
from typing import Any, Dict

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    stream_with_context,
    url_for,
)
from werkzeug.utils import secure_filename

from config_loader import CFG
from db.repository import Repository
from utils.compliance import analyse_compliance, build_recommendations
from utils.detector import PPEDetector
from utils.notifier import Notifier
from utils.report_generator import generate_report, save_report
from utils.score import calculate_safety_score, score_colour
from utils.video_pipeline import VideoPipeline


# ---------------------------------------------------------------------------
# Application Configuration
# ---------------------------------------------------------------------------

class Config:
    """Central configuration class."""
    BASE_DIR:           str  = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_FOLDER:      str  = CFG.get("uploads_dir",   os.path.join(BASE_DIR, "uploads"))
    REPORTS_FOLDER:     str  = CFG.get("reports_dir",   os.path.join(BASE_DIR, "reports"))
    SNAPSHOTS_FOLDER:   str  = CFG.get("snapshots_dir", os.path.join(BASE_DIR, "data", "snapshots"))
    VIDEOS_DIR:         str  = CFG.get("videos_dir",    os.path.join(BASE_DIR, "data", "videos"))
    ALLOWED_EXTENSIONS: set  = {"jpg", "jpeg", "png"}
    ALLOWED_VIDEO_EXT:  set  = {"mp4", "avi", "mov", "mkv", "webm"}
    MAX_CONTENT_LENGTH: int  = 200 * 1024 * 1024   # 200 MB
    SECRET_KEY:         str  = os.environ.get("SECRET_KEY", "ppe-monitor-secret-2025")
    DEBUG:              bool = os.environ.get("FLASK_DEBUG", "true").lower() == "true"


# ---------------------------------------------------------------------------
# Detector Factory  (unchanged)
# ---------------------------------------------------------------------------

def _build_detector() -> PPEDetector:
    model_path = (
        os.environ.get("YOLO_MODEL_PATH", "").strip()
        or CFG.get("model_path", "")
    )

    if not model_path:
        candidates = [
            os.path.join(Config.BASE_DIR, "runs", "detect", "ppe_training", "weights", "best.pt"),
            os.path.join(Config.BASE_DIR, "yolo11s.pt"),
        ]
        for c in candidates:
            if os.path.exists(c):
                model_path = c
                break

    if model_path and os.path.exists(model_path):
        try:
            from utils.yolo_backend import YOLOv11Backend
            logging.info("YOLOv11Backend loaded from: %s", model_path)
            return PPEDetector(backend=YOLOv11Backend(model_path))
        except Exception as exc:
            logging.error("Failed to load YOLOv11Backend (%s). Falling back.", exc)

    logging.info("Using DummyBackend (placeholder detector).")
    return PPEDetector()


# ---------------------------------------------------------------------------
# App Initialisation
# ---------------------------------------------------------------------------

def create_app() -> Flask:
    """Application factory."""
    app = Flask(__name__)
    app.config.from_object(Config)

    # Ensure required directories exist
    db_dir = os.path.dirname(CFG.get("db_path", os.path.join(Config.BASE_DIR, "data", "ppe_monitor.db")))
    for d in (
        app.config["UPLOAD_FOLDER"],
        app.config["REPORTS_FOLDER"],
        app.config["SNAPSHOTS_FOLDER"],
        app.config["VIDEOS_DIR"],
        db_dir,
    ):
        os.makedirs(d, exist_ok=True)

    # In-memory store for image analysis results (unchanged)
    app.analysis_store: Dict[str, Any] = {}

    # Image detector (unchanged)
    app.detector = _build_detector()

    # Video pipeline dependencies (new)
    db_path       = CFG.get("db_path", os.path.join(Config.BASE_DIR, "data", "ppe_monitor.db"))
    app.repo      = Repository(db_path)
    app.notifier  = Notifier(cooldown_seconds=float(CFG.get("telegram_cooldown_seconds", 60)))
    app.pipeline  = VideoPipeline(repo=app.repo, notifier=app.notifier)

    _configure_logging(app)
    _register_routes(app)

    # Jinja2 custom filters
    import os as _os
    app.jinja_env.filters["basename"] = lambda p: _os.path.basename(p or "")

    @app.context_processor
    def _inject_globals():
        return {"now": datetime.now(), "pipeline_status": app.pipeline.status()}

    return app


def _configure_logging(app: Flask) -> None:
    logging.basicConfig(
        level=logging.DEBUG if app.config["DEBUG"] else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def _allowed_video(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_VIDEO_EXT


# ---------------------------------------------------------------------------
# Route Definitions
# ---------------------------------------------------------------------------

def _register_routes(app: Flask) -> None:

    # ==================================================================
    # ORIGINAL IMAGE PIPELINE  (zero changes to existing behaviour)
    # ==================================================================

    @app.route("/", methods=["GET"])
    def index():
        return render_template("index.html")

    @app.route("/analyse", methods=["POST"])
    def analyse():
        if "image" not in request.files:
            return render_template("index.html", error="No file part in the request.")

        file = request.files["image"]
        project_name = request.form.get("project_name", "Construction Site Alpha").strip()

        if not file or file.filename == "":
            return render_template("index.html", error="No file selected.")
        if not _allowed_file(file.filename):
            return render_template(
                "index.html",
                error="Invalid file type. Please upload a JPG, JPEG, or PNG image.",
            )

        original_name  = secure_filename(file.filename)
        unique_id      = str(uuid.uuid4())
        timestamp      = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_name     = f"{timestamp}_{unique_id[:8]}_{original_name}"
        annotated_name = f"annotated_{saved_name}"
        image_path     = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
        annotated_path = os.path.join(app.config["UPLOAD_FOLDER"], annotated_name)
        file.save(image_path)
        app.logger.info("Image saved: %s", image_path)

        try:
            detections      = app.detector.detect(image_path, save_annotated_path=annotated_path)
            compliance_data = analyse_compliance(detections)
            score_result    = calculate_safety_score(detections)
            recommendations = build_recommendations(compliance_data)
            report_html     = generate_report(
                compliance_data=compliance_data,
                score_result=score_result,
                recommendations=recommendations,
                project_name=project_name,
                image_filename=original_name,
            )
            report_filename = f"report_{unique_id[:8]}.html"
            save_report(
                html_content=report_html,
                reports_dir=app.config["REPORTS_FOLDER"],
                filename=report_filename,
            )
            chart_data    = _build_chart_data(compliance_data, score_result)
            display_image = annotated_name if os.path.exists(annotated_path) else saved_name

            result_payload: Dict[str, Any] = {
                "id":               unique_id,
                "project_name":     project_name,
                "image_filename":   original_name,
                "saved_image":      saved_name,
                "annotated_image":  display_image,
                "timestamp":        datetime.now().isoformat(),
                "compliance_data":  compliance_data,
                "score":            score_result.to_dict(),
                "score_colour":     score_colour(score_result.status),
                "recommendations":  recommendations,
                "report_filename":  report_filename,
                "report_html":      report_html,
                "chart_data":       chart_data,
            }
            app.analysis_store[unique_id] = result_payload
            app.logger.info("Analysis complete for session %s", unique_id[:8])
            return redirect(url_for("dashboard", analysis_id=unique_id))

        except Exception as exc:
            app.logger.exception("Analysis pipeline failed: %s", exc)
            return render_template(
                "index.html",
                error=f"Analysis failed: {exc}. Please try again.",
            )

    @app.route("/dashboard/<analysis_id>")
    def dashboard(analysis_id: str):
        result = app.analysis_store.get(analysis_id)
        if result is None:
            abort(404)
        return render_template("dashboard.html", data=result)

    @app.route("/report/<analysis_id>")
    def report(analysis_id: str):
        result = app.analysis_store.get(analysis_id)
        if result is None:
            abort(404)
        return render_template("report.html", report_html=result["report_html"], data=result)

    @app.route("/download/<analysis_id>")
    def download_report(analysis_id: str):
        result = app.analysis_store.get(analysis_id)
        if result is None:
            abort(404)
        report_path = os.path.join(Config.REPORTS_FOLDER, result["report_filename"])
        if not os.path.exists(report_path):
            abort(404)
        download_name = (
            f"PPE_Safety_Report_{result['project_name'].replace(' ', '_')}.html"
        )
        return send_file(
            report_path,
            as_attachment=True,
            download_name=download_name,
            mimetype="text/html",
        )

    @app.route("/uploads/<filename>")
    def uploaded_file(filename: str):
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

    @app.route("/api/analysis/<analysis_id>")
    def api_analysis(analysis_id: str):
        result = app.analysis_store.get(analysis_id)
        if result is None:
            return jsonify({"error": "Analysis not found"}), 404
        return jsonify({k: v for k, v in result.items() if k != "report_html"})

    # ==================================================================
    # NEW VIDEO PIPELINE  (Phase 1–4)
    # ==================================================================

    @app.route("/live", methods=["GET"])
    def live():
        """Live monitoring dashboard — choose source, see stream, get toast alerts."""
        videos = _list_videos()
        status = app.pipeline.status()
        return render_template("live.html", videos=videos, status=status)

    @app.route("/session/start", methods=["POST"])
    def session_start():
        """Start a new video monitoring session."""
        if app.pipeline.is_running:
            return jsonify({"error": "Session already running. Stop it first."}), 400

        source = request.form.get("source", "").strip()
        name   = request.form.get("name",   "Unnamed Session").strip()

        if not source:
            return jsonify({"error": "No source specified."}), 400

        # Resolve relative filenames → videos_dir
        if (
            not os.path.isabs(source)
            and not source.strip().isdigit()
            and not source.lower().startswith("rtsp")
        ):
            source = os.path.join(app.config["VIDEOS_DIR"], source)

        if (
            not source.strip().isdigit()
            and not source.lower().startswith("rtsp")
            and not os.path.exists(source)
        ):
            return jsonify({"error": f"Video file not found: {source}"}), 404

        try:
            sid = app.pipeline.start(source=source, name=name)
            return jsonify({"session_id": sid, "name": name, "source": str(source)})
        except Exception as exc:
            app.logger.exception("Failed to start session")
            return jsonify({"error": str(exc)}), 500

    @app.route("/session/stop", methods=["POST"])
    def session_stop():
        """Stop the running monitoring session."""
        if not app.pipeline.is_running:
            return jsonify({"message": "No session running."}), 200
        sid = app.pipeline.session_id
        app.pipeline.stop()
        return jsonify({"message": "Session stopped.", "session_id": sid})

    @app.route("/stream")
    def stream():
        """MJPEG stream of latest annotated frames (for <img> tag)."""
        def _generate():
            while True:
                frame_bytes = app.pipeline.latest_frame()
                if frame_bytes:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n"
                        + frame_bytes
                        + b"\r\n"
                    )
                time.sleep(1.0 / 15)   # cap at 15 FPS push rate

        return Response(
            stream_with_context(_generate()),
            mimetype="multipart/x-mixed-replace; boundary=frame",
        )

    @app.route("/events")
    def events():
        """
        Server-Sent Events endpoint.
        Pushes JSON objects with type "violation_open" | "violation_close" | "error".
        """
        def _generate():
            yield "retry: 2000\n\n"
            while True:
                for evt in app.pipeline.drain_events():
                    yield f"data: {json.dumps(evt)}\n\n"
                yield ": heartbeat\n\n"    # keeps connection alive through proxies
                time.sleep(3)

        return Response(
            stream_with_context(_generate()),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.route("/history")
    def history():
        """All past monitoring sessions."""
        sessions = app.repo.list_sessions()
        return render_template("history.html", sessions=sessions)

    @app.route("/history/<session_id>")
    def history_detail(session_id: str):
        """Detailed analytics for a single session."""
        session = app.repo.get_session(session_id)
        if session is None:
            abort(404)
        return render_template(
            "history_detail.html",
            session=session,
            violations=app.repo.get_violations(session_id),
            by_item=app.repo.count_violations_by_item(session_id),
            over_time=app.repo.violations_over_time(session_id, bucket_seconds=10.0),
            by_worker=app.repo.violations_by_worker(session_id),
        )

    @app.route("/snapshots/<filename>")
    def snapshot_file(filename: str):
        """Serve violation snapshot JPEG files."""
        return send_from_directory(app.config["SNAPSHOTS_FOLDER"], filename)

    @app.route("/api/status")
    def api_status():
        """JSON status of the live pipeline."""
        return jsonify(app.pipeline.status())

    # ------------------------------------------------------------------
    # Error handlers
    # ------------------------------------------------------------------

    @app.errorhandler(404)
    def not_found(error):
        return render_template("index.html", error="Page not found."), 404

    @app.errorhandler(500)
    def server_error(error):
        return render_template("index.html", error="An internal error occurred."), 500


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_chart_data(
    compliance_data: Dict[str, Any],
    score_result,
) -> Dict[str, Any]:
    rates  = compliance_data["compliance_rates"]
    labels = list(rates.keys())
    values = list(rates.values())
    bar_bg = []
    for val in values:
        if val >= 85:
            bar_bg.append("rgba(34, 197, 94, 0.85)")
        elif val >= 60:
            bar_bg.append("rgba(245, 158, 11, 0.85)")
        else:
            bar_bg.append("rgba(239, 68, 68, 0.85)")
    return {
        "bar":      {"labels": labels, "values": values, "bg_colours": bar_bg},
        "doughnut": {
            "compliant":     compliance_data["compliant_workers"],
            "non_compliant": compliance_data["non_compliant_workers"],
        },
        "score": score_result.score,
    }


def _list_videos() -> list:
    """Return filenames of videos in the configured videos directory."""
    vdir = Config.VIDEOS_DIR
    if not os.path.isdir(vdir):
        return []
    return [f for f in os.listdir(vdir) if _allowed_video(f)]


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

app = create_app()

if __name__ == "__main__":
    try:
        app.run(host="0.0.0.0", port=5000, debug=Config.DEBUG, threaded=True)
    finally:
        # Graceful shutdown: stop the pipeline if it is still running
        if app.pipeline.is_running:
            app.pipeline.stop()

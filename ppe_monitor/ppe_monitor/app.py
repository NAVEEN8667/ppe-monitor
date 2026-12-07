"""
app.py
------
Main Flask application entry point for the Smart Construction Site Safety
Monitoring system.

Run with:
    python app.py

Environment Variables:
    YOLO_MODEL_PATH  — Path to a trained best.pt file.
                       If set, the app uses real YOLOv11 inference.
                       If unset, the placeholder DummyBackend is used.

    Example (Windows PowerShell):
        $env:YOLO_MODEL_PATH = "runs\\detect\\ppe_training\\weights\\best.pt"
        python app.py

    Example (Windows CMD):
        set YOLO_MODEL_PATH=runs\\detect\\ppe_training\\weights\\best.pt
        python app.py

Routes:
    GET  /                  — Home page (upload form)
    POST /analyse           — Process uploaded image, redirect to dashboard
    GET  /dashboard/<id>    — Show analysis results and charts
    GET  /report/<id>       — View printable HTML report
    GET  /download/<id>     — Download HTML report file
"""

import os
import uuid
import json
import logging
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_file,
    send_from_directory,
    jsonify,
    session,
    abort,
)
from werkzeug.utils import secure_filename

from utils.detector import PPEDetector
from utils.compliance import analyse_compliance, build_recommendations
from utils.score import calculate_safety_score, score_colour
from utils.report_generator import generate_report, save_report


# ---------------------------------------------------------------------------
# Application Configuration
# ---------------------------------------------------------------------------

class Config:
    """Central configuration class — edit here, not scattered across the app."""

    BASE_DIR:        str  = os.path.dirname(os.path.abspath(__file__))
    UPLOAD_FOLDER:   str  = os.path.join(BASE_DIR, "uploads")
    REPORTS_FOLDER:  str  = os.path.join(BASE_DIR, "reports")
    ALLOWED_EXTENSIONS: set = {"jpg", "jpeg", "png"}
    MAX_CONTENT_LENGTH: int = 16 * 1024 * 1024  # 16 MB
    SECRET_KEY: str = os.environ.get("SECRET_KEY", "ppe-monitor-secret-2025")
    DEBUG: bool = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    UPLOAD_RETENTION_DAYS: int = int(os.environ.get("UPLOAD_RETENTION_DAYS", "30"))


# ---------------------------------------------------------------------------
# Detector Factory
# ---------------------------------------------------------------------------

def _build_detector() -> PPEDetector:
    """
    Build and return the appropriate PPEDetector based on configuration.

    Checks:
      1. YOLO_MODEL_PATH env variable if explicitly provided.
      2. runs/detect/ppe_training/weights/best.pt (fine-tuned model).
      3. yolo11s.pt (base pretrained model).
      4. DummyBackend (placeholder).

    Returns:
        A configured PPEDetector instance.
    """
    model_path = os.environ.get("YOLO_MODEL_PATH", "").strip()

    if not model_path:
        fine_tuned_model = os.path.join(
            Config.BASE_DIR, "runs", "detect", "ppe_training", "weights", "best.pt"
        )
        if os.path.exists(fine_tuned_model):
            model_path = fine_tuned_model
        else:
            default_model = os.path.join(Config.BASE_DIR, "yolo11s.pt")
            if os.path.exists(default_model):
                model_path = default_model

    if model_path:
        if not os.path.exists(model_path):
            logging.warning(
                "Specified YOLO model path '%s' was not found. "
                "Falling back to DummyBackend.",
                model_path,
            )
        else:
            try:
                from utils.yolo_backend import YOLOv11Backend
                logging.info("YOLOv11Backend loaded from: %s", model_path)
                return PPEDetector(backend=YOLOv11Backend(model_path))
            except Exception as exc:
                logging.error(
                    "Failed to load YOLOv11Backend (%s). "
                    "Falling back to DummyBackend.",
                    exc,
                )

    logging.info("Using DummyBackend (placeholder detector).")
    return PPEDetector()


# ---------------------------------------------------------------------------
# App Initialisation
# ---------------------------------------------------------------------------

def create_app() -> Flask:
    """
    Application factory — creates and configures the Flask app.

    Returns:
        Configured Flask application instance.
    """
    app = Flask(__name__)
    app.config.from_object(Config)

    # Ensure required directories exist
    os.makedirs(app.config["UPLOAD_FOLDER"],  exist_ok=True)
    os.makedirs(app.config["REPORTS_FOLDER"], exist_ok=True)
    _cleanup_old_files(app.config["UPLOAD_FOLDER"], app.config["UPLOAD_RETENTION_DAYS"])

    # In-memory session store for analysis results (keyed by UUID)
    # In production, replace with Redis or a database-backed session.
    app.analysis_store: Dict[str, Any] = {}

    # Build detector — automatically uses YOLOv11 when YOLO_MODEL_PATH is set
    app.detector = _build_detector()

    _register_routes(app)
    _configure_logging(app)

    @app.context_processor
    def inject_globals():
        """Inject common template variables available in every template."""
        return {"now": datetime.now()}

    return app


def _cleanup_old_files(folder: str, retention_days: int) -> int:
    """Remove files older than the configured retention window."""
    if retention_days <= 0:
        return 0
    cutoff = time.time() - retention_days * 86400
    removed = 0
    for path in Path(folder).iterdir():
        if path.is_file() and path.stat().st_mtime < cutoff:
            path.unlink()
            removed += 1
    return removed


def _configure_logging(app: Flask) -> None:
    """Set up basic logging for the application."""
    logging.basicConfig(
        level=logging.DEBUG if app.config["DEBUG"] else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )


def _allowed_file(filename: str) -> bool:
    """Return True if the filename has an allowed extension."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS
    )


# ---------------------------------------------------------------------------
# Route Definitions
# ---------------------------------------------------------------------------

def _register_routes(app: Flask) -> None:
    """Register all URL routes on the application."""

    # ------------------------------------------------------------------ HOME
    @app.route("/", methods=["GET"])
    def index():
        """Render the home/upload page."""
        return render_template("index.html")

    # --------------------------------------------------------------- ANALYSE
    @app.route("/analyse", methods=["POST"])
    def analyse():
        """
        Handle image upload and run the full analysis pipeline.

        Steps:
            1. Validate and save the uploaded file.
            2. Run PPE detection (placeholder).
            3. Compute compliance metrics.
            4. Calculate safety score.
            5. Generate recommendations.
            6. Save HTML report to disk.
            7. Store results in the session store.
            8. Redirect to the dashboard.
        """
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

        # Save uploaded file
        original_name = secure_filename(file.filename)
        unique_id     = str(uuid.uuid4())
        timestamp     = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_name    = f"{timestamp}_{unique_id[:8]}_{original_name}"
        annotated_name = f"annotated_{saved_name}"
        image_path    = os.path.join(app.config["UPLOAD_FOLDER"], saved_name)
        annotated_path = os.path.join(app.config["UPLOAD_FOLDER"], annotated_name)
        file.save(image_path)

        app.logger.info("Image saved: %s", image_path)

        try:
            # Detection (with annotated image saving)
            detections = app.detector.detect(image_path, save_annotated_path=annotated_path)

            # Compliance analysis
            compliance_data = analyse_compliance(detections)

            # Safety score
            score_result = calculate_safety_score(detections)

            # Recommendations
            recommendations = build_recommendations(compliance_data)

            # Generate & persist HTML report
            report_html = generate_report(
                compliance_data=compliance_data,
                score_result=score_result,
                recommendations=recommendations,
                project_name=project_name,
                image_filename=original_name,
            )
            report_filename = f"report_{unique_id[:8]}.html"
            report_path = save_report(
                html_content=report_html,
                reports_dir=app.config["REPORTS_FOLDER"],
                filename=report_filename,
            )

            # Build chart data (serialisable)
            chart_data = _build_chart_data(compliance_data, score_result)

            display_image = annotated_name if os.path.exists(annotated_path) else saved_name

            # Store results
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
                error=f"Analysis failed: {str(exc)}. Please try again.",
            )

    # ------------------------------------------------------------- DASHBOARD
    @app.route("/dashboard/<analysis_id>")
    def dashboard(analysis_id: str):
        """Render the analytics dashboard for a completed analysis."""
        result = app.analysis_store.get(analysis_id)
        if result is None:
            abort(404)
        return render_template("dashboard.html", data=result)

    # ---------------------------------------------------------------- REPORT
    @app.route("/report/<analysis_id>")
    def report(analysis_id: str):
        """Render the printable HTML safety report inline."""
        result = app.analysis_store.get(analysis_id)
        if result is None:
            abort(404)
        return render_template(
            "report.html",
            report_html=result["report_html"],
            data=result,
        )

    # -------------------------------------------------------------- DOWNLOAD
    @app.route("/download/<analysis_id>")
    def download_report(analysis_id: str):
        """Serve the saved HTML report as a downloadable file."""
        result = app.analysis_store.get(analysis_id)
        if result is None:
            abort(404)

        report_path = os.path.join(
            Config.REPORTS_FOLDER, result["report_filename"]
        )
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

    # ------------------------------------------------------------- UPLOADS
    @app.route("/uploads/<filename>")
    def uploaded_file(filename: str):
        """Serve uploaded and annotated detection images."""
        return send_from_directory(app.config["UPLOAD_FOLDER"], filename)

    # ------------------------------------------------------------- API / JSON
    @app.route("/api/analysis/<analysis_id>")
    def api_analysis(analysis_id: str):
        """
        JSON endpoint for analysis results.

        Returns the full analysis payload as JSON.
        Useful for future integration with a frontend framework or mobile app.
        """
        result = app.analysis_store.get(analysis_id)
        if result is None:
            return jsonify({"error": "Analysis not found"}), 404

        # Return a JSON-safe subset (exclude raw HTML)
        safe_payload = {k: v for k, v in result.items() if k != "report_html"}
        return jsonify(safe_payload)

    # -------------------------------------------------------------- 404 / 500
    @app.errorhandler(404)
    def not_found(error):
        return render_template("index.html", error="Page not found. Please start a new analysis."), 404

    @app.errorhandler(500)
    def server_error(error):
        return render_template("index.html", error="An internal error occurred. Please try again."), 500


# ---------------------------------------------------------------------------
# Chart Data Builder
# ---------------------------------------------------------------------------

def _build_chart_data(
    compliance_data: Dict[str, Any],
    score_result,
) -> Dict[str, Any]:
    """
    Prepare Chart.js-ready data structures from compliance and score results.

    Args:
        compliance_data: Output of `analyse_compliance`.
        score_result:    SafetyScoreResult instance.

    Returns:
        Dictionary with 'bar' and 'doughnut' sub-dictionaries.
    """
    rates = compliance_data["compliance_rates"]
    labels = list(rates.keys())
    values = list(rates.values())

    bar_bg_colours = []
    for val in values:
        if val >= 85:
            bar_bg_colours.append("rgba(34, 197, 94, 0.85)")
        elif val >= 60:
            bar_bg_colours.append("rgba(245, 158, 11, 0.85)")
        else:
            bar_bg_colours.append("rgba(239, 68, 68, 0.85)")

    return {
        "bar": {
            "labels": labels,
            "values": values,
            "bg_colours": bar_bg_colours,
        },
        "doughnut": {
            "compliant":     compliance_data["compliant_workers"],
            "non_compliant": compliance_data["non_compliant_workers"],
        },
        "score": score_result.score,
    }


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

app = create_app()

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=Config.DEBUG,
    )

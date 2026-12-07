/**
 * upload.js
 * ----------
 * Handles all image upload interactions on the home page:
 *  - Drag-and-drop support
 *  - File input change
 *  - Image preview rendering
 *  - Form validation & submission guard
 *  - Loading overlay during analysis
 */

"use strict";

(function () {
    /* ── DOM References ──────────────────────────────────────────── */
    const dropZone      = document.getElementById("drop-zone");
    const dropContent   = document.getElementById("drop-zone-content");
    const previewArea   = document.getElementById("preview-area");
    const previewImg    = document.getElementById("preview-img");
    const previewInfo   = document.getElementById("preview-info");
    const fileInput     = document.getElementById("image-input");
    const removeBtn     = document.getElementById("remove-image");
    const analyseBtn    = document.getElementById("analyse-btn");
    const btnText       = document.getElementById("btn-text");
    const btnSpinner    = document.getElementById("btn-spinner");
    const uploadForm    = document.getElementById("upload-form");

    /* Allowed MIME types mirroring server-side validation */
    const ALLOWED_TYPES = ["image/jpeg", "image/jpg", "image/png"];
    const MAX_SIZE_MB   = 16;
    const MAX_SIZE_B    = MAX_SIZE_MB * 1024 * 1024;

    /* ── Drag-and-Drop Events ────────────────────────────────────── */

    ["dragenter", "dragover"].forEach((evt) => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add("dragover");
        });
    });

    ["dragleave", "dragend", "drop"].forEach((evt) => {
        dropZone.addEventListener(evt, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove("dragover");
        });
    });

    dropZone.addEventListener("drop", (e) => {
        const files = e.dataTransfer?.files;
        if (files && files.length > 0) {
            handleFile(files[0]);
        }
    });

    /* ── Click to Open File Dialog ───────────────────────────────── */
    dropZone.addEventListener("click", (e) => {
        /* Prevent double-trigger if user clicked the browse label */
        if (e.target.closest("label")) return;
        fileInput.click();
    });

    dropZone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            fileInput.click();
        }
    });

    /* ── File Input Change ───────────────────────────────────────── */
    fileInput.addEventListener("change", () => {
        if (fileInput.files && fileInput.files.length > 0) {
            handleFile(fileInput.files[0]);
        }
    });

    /* ── Remove Selected Image ───────────────────────────────────── */
    removeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        clearSelection();
    });

    /* ── Form Submit Guard ───────────────────────────────────────── */
    uploadForm.addEventListener("submit", (e) => {
        if (!fileInput.files || fileInput.files.length === 0) {
            e.preventDefault();
            showToast("Please select an image before analysing.", "warning");
            return;
        }
        /* Show loading overlay */
        setButtonLoading(true);
        showLoading("Running PPE detection… please wait.");
    });

    /* ── Core Handler ────────────────────────────────────────────── */

    /**
     * Validate and load a selected File object into the preview area.
     * @param {File} file - The selected image file.
     */
    function handleFile(file) {
        /* Type check */
        if (!ALLOWED_TYPES.includes(file.type)) {
            showToast("Invalid file type. Please upload a JPG or PNG image.", "danger");
            return;
        }

        /* Size check */
        if (file.size > MAX_SIZE_B) {
            showToast(`File too large. Maximum size is ${MAX_SIZE_MB} MB.`, "danger");
            return;
        }

        /* Update the actual file input via DataTransfer so it submits correctly */
        try {
            const dt = new DataTransfer();
            dt.items.add(file);
            fileInput.files = dt.files;
        } catch (_) {
            /* DataTransfer not supported in some legacy browsers — silently ignore;
               the drag-and-drop path already won't work in such environments. */
        }

        /* Render preview */
        const reader = new FileReader();
        reader.onload = (e) => {
            previewImg.src   = e.target.result;
            previewImg.alt   = `Preview of ${file.name}`;
            previewInfo.textContent = `${file.name}  •  ${_formatBytes(file.size)}`;

            dropContent.classList.add("d-none");
            previewArea.classList.remove("d-none");

            /* Unlock submit button */
            analyseBtn.disabled = false;
            btnText.textContent = "Analyse Image Now";
        };
        reader.readAsDataURL(file);
    }

    /**
     * Reset the drop zone to its initial state.
     */
    function clearSelection() {
        fileInput.value    = "";
        previewImg.src     = "#";
        previewInfo.textContent = "";

        previewArea.classList.add("d-none");
        dropContent.classList.remove("d-none");

        analyseBtn.disabled = true;
        btnText.textContent = "Select an image to continue";
    }

    /**
     * Toggle the submit button into/out of a loading state.
     * @param {boolean} isLoading
     */
    function setButtonLoading(isLoading) {
        analyseBtn.disabled = isLoading;
        if (isLoading) {
            btnText.textContent = "Analysing…";
            btnSpinner.classList.remove("d-none");
        } else {
            btnText.textContent = "Analyse Image Now";
            btnSpinner.classList.add("d-none");
        }
    }

    /**
     * Format bytes into a human-readable string.
     * @param {number} bytes
     * @returns {string}
     */
    function _formatBytes(bytes) {
        if (bytes < 1024)       return `${bytes} B`;
        if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    }
})();

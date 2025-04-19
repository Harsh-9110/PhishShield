// PhishGuard - Client-side JavaScript

document.addEventListener('DOMContentLoaded', function() {
    // Add a loading indicator for form submission
    const analyzeForm = document.getElementById('analyze-form');
    const checkButton = document.getElementById('check-button');
    
    if (analyzeForm) {
        analyzeForm.addEventListener('submit', function() {
            // Update button with loading indicator
            if (checkButton) {
                checkButton.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Analyzing...';
                checkButton.disabled = true;
            }
        });
    }
    
    // Initialize tooltips if any
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function(tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
    
    // Auto-dismiss alerts after 5 seconds
    const alerts = document.querySelectorAll('.alert');
    alerts.forEach(function(alert) {
        setTimeout(function() {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        }, 5000);
    });
    
    // Validate URL input
    const urlInput = document.getElementById('url');
    if (urlInput) {
        urlInput.addEventListener('blur', function() {
            const url = urlInput.value.trim();
            if (url && !url.match(/^(http:\/\/|https:\/\/)/i)) {
                urlInput.value = 'http://' + url;
            }
        });
    }
});

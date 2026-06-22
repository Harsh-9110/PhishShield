document.addEventListener('DOMContentLoaded', function () {
    const analyzeForm = document.getElementById('analyze-form');
    const checkButton = document.getElementById('check-button');
    const urlInput = document.getElementById('url');

    if (analyzeForm) {
        analyzeForm.addEventListener('submit', function () {
            if (checkButton) {
                checkButton.innerHTML = '<span class="spinner-border spinner-border-sm me-2" role="status" aria-hidden="true"></span>Analyzing...';
                checkButton.disabled = true;
            }
        });
    }

    if (urlInput) {
        urlInput.addEventListener('blur', function () {
            const value = urlInput.value.trim();
            if (value && !/^https?:\/\//i.test(value)) {
                urlInput.value = 'https://' + value;
            }
        });
    }

    document.querySelectorAll('[data-bs-toggle="tooltip"]').forEach(function (element) {
        new bootstrap.Tooltip(element);
    });

    document.querySelectorAll('.alert').forEach(function (alert) {
        setTimeout(function () {
            if (document.body.contains(alert)) {
                bootstrap.Alert.getOrCreateInstance(alert).close();
            }
        }, 5000);
    });
});

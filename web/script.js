// ============================================================
// Bank Loan Risk Segmentation Dashboard
// ============================================================
//
// This frontend is designed for the German Credit / borrower-segmentation
// version of the PCA + KMeans demo. It collects key borrower attributes,
// sends them to API Gateway / Lambda, and renders the returned cluster.
//
// The payload includes both a named-object format and an ordered legacy
// numeric array to make Lambda integration easier.
// ============================================================


// ============================================================
// CLUSTER PROFILES
// ============================================================
// Update these values from your notebook's cluster profile summary once you
// have final numbers. The placeholders below assume K=2 and a lower-risk vs
// higher-risk segmentation.
// ============================================================

var CLUSTER_PROFILES = {
    "0": {
        "name": "Lower-Risk Segment",
        "description": "Borrowers in this cluster typically request smaller loans over shorter durations and show stronger financial buffers such as better savings or checking profiles.",
        "color": "var(--tier-safe, #2E7D32)",
        "avgRiskProxy": "42.0 / 100",
        "avgCreditAmount": "2,400",
        "avgDuration": "17 months",
        "avgSavingsScore": "1.7",
        "avgCheckingScore": "1.5",
        "dominantHousing": "Own",
        "dominantPurpose": "Radio / TV"
    },
    "1": {
        "name": "Higher-Risk Segment",
        "description": "Borrowers in this cluster tend to carry larger credit amounts, longer repayment windows, and weaker account buffers, making them a stronger candidate for manual review.",
        "color": "var(--tier-risk, #B02A37)",
        "avgRiskProxy": "64.0 / 100",
        "avgCreditAmount": "5,900",
        "avgDuration": "31 months",
        "avgSavingsScore": "0.9",
        "avgCheckingScore": "0.8",
        "dominantHousing": "Rent",
        "dominantPurpose": "Car"
    }
};


// ============================================================
// EXAMPLE BORROWERS
// ============================================================

var EXAMPLES = {
    "conservative": {
        "age": 55,
        "job": "3",
        "creditAmount": 1500,
        "duration": 12,
        "sex": "male",
        "housing": "own",
        "savingAccounts": "rich",
        "checkingAccount": "moderate",
        "purpose": "radio/TV"
    },
    "midtier": {
        "age": 35,
        "job": "2",
        "creditAmount": 3500,
        "duration": 24,
        "sex": "male",
        "housing": "own",
        "savingAccounts": "moderate",
        "checkingAccount": "moderate",
        "purpose": "furniture/equipment"
    },
    "stretched": {
        "age": 23,
        "job": "1",
        "creditAmount": 9000,
        "duration": 48,
        "sex": "female",
        "housing": "rent",
        "savingAccounts": "little",
        "checkingAccount": "little",
        "purpose": "car"
    }
};

var FIELD_CONFIG = {
    age: { label: "Age", min: 18, max: 80, type: "number" },
    job: { label: "Job Level", min: 0, max: 3, type: "number" },
    creditAmount: { label: "Credit Amount", min: 250, max: 20000, type: "number" },
    duration: { label: "Loan Duration", min: 4, max: 72, type: "number" },
    sex: { label: "Sex", type: "select" },
    housing: { label: "Housing", type: "select" },
    savingAccounts: { label: "Saving Accounts", type: "select" },
    checkingAccount: { label: "Checking Account", type: "select" },
    purpose: { label: "Purpose", type: "select" }
};

function titleCase(text) {
    return String(text)
        .split(/[\s/]+/)
        .map(function(part) {
            if (!part) { return part; }
            return part.charAt(0).toUpperCase() + part.slice(1);
        })
        .join(" ");
}

function collectInputs() {
    var values = {};

    Object.keys(FIELD_CONFIG).forEach(function(fieldId) {
        var config = FIELD_CONFIG[fieldId];
        var el = document.getElementById(fieldId);
        var raw = el.value.trim();

        if (!raw) {
            throw new Error("Please enter a value for " + config.label + ".");
        }

        if (config.type === "number") {
            var num = parseFloat(raw);
            if (isNaN(num)) {
                throw new Error(config.label + " must be a number.");
            }
            if (num < config.min || num > config.max) {
                throw new Error(config.label + " must be between " + config.min + " and " + config.max + ".");
            }
            values[fieldId] = num;
        } else {
            values[fieldId] = raw;
        }
    });

    var borrower = {
        "Age": values.age,
        "Job": values.job,
        "Credit amount": values.creditAmount,
        "Duration": values.duration,
        "Sex": values.sex,
        "Housing": values.housing,
        "Saving accounts": values.savingAccounts,
        "Checking account": values.checkingAccount,
        "Purpose": values.purpose
    };

    var orderedValues = [
        values.age,
        values.job,
        values.creditAmount,
        values.duration,
        values.sex,
        values.housing,
        values.savingAccounts,
        values.checkingAccount,
        values.purpose
    ];

    return {
        borrower: borrower,
        features: borrower,
        instances: [[values.age, values.job, values.creditAmount, values.duration]],
        ordered_inputs: [orderedValues],
        ui_version: "bank-risk-demo-v1"
    };
}

async function postData(url, data) {
    var controller = new AbortController();
    var timeoutId = setTimeout(function() { controller.abort(); }, 30000);

    try {
        var response = await fetch(url, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(data),
            signal: controller.signal
        });

        if (!response.ok) {
            throw new Error("HTTP error! Status: " + response.status);
        }

        return response.json();
    } finally {
        clearTimeout(timeoutId);
    }
}

function escapeHtml(text) {
    var div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

function getBorrowerSummaryHtml(payload) {
    var borrower = payload.borrower;
    return ''
        + '<div class="submitted-card">'
        + '  <h3 class="stats-title">Submitted Borrower Profile</h3>'
        + '  <div class="chips">'
        + '    <span class="chip">Age: ' + escapeHtml(String(borrower["Age"])) + '</span>'
        + '    <span class="chip">Job: ' + escapeHtml(String(borrower["Job"])) + '</span>'
        + '    <span class="chip">Credit: ' + escapeHtml(String(borrower["Credit amount"])) + '</span>'
        + '    <span class="chip">Duration: ' + escapeHtml(String(borrower["Duration"])) + ' months</span>'
        + '    <span class="chip">Sex: ' + escapeHtml(titleCase(borrower["Sex"])) + '</span>'
        + '    <span class="chip">Housing: ' + escapeHtml(titleCase(borrower["Housing"])) + '</span>'
        + '    <span class="chip">Savings: ' + escapeHtml(titleCase(borrower["Saving accounts"])) + '</span>'
        + '    <span class="chip">Checking: ' + escapeHtml(titleCase(borrower["Checking account"])) + '</span>'
        + '    <span class="chip">Purpose: ' + escapeHtml(titleCase(borrower["Purpose"])) + '</span>'
        + '  </div>'
        + '</div>';
}

function extractPrediction(response) {
    var data = response;

    if (response.body && typeof response.body === "string") {
        data = JSON.parse(response.body);
    }

    var prediction = null;

    if (data.predictions) {
        var predictions = data.predictions;
        if (predictions.predictions && Array.isArray(predictions.predictions)) {
            predictions = predictions.predictions;
        }
        if (Array.isArray(predictions) && predictions.length > 0) {
            prediction = predictions[0];
        }
    }

    if (!prediction && data.closest_cluster !== undefined) {
        prediction = data;
    }

    if (!prediction || prediction.closest_cluster === undefined) {
        throw new Error(
            "Could not extract a cluster assignment from the response. Raw response: "
            + JSON.stringify(response).substring(0, 250)
        );
    }

    return prediction;
}

function renderResult(clusterData, submittedPayload) {
    var container = document.getElementById("classificationResult");
    var cluster = String(clusterData.closest_cluster);
    var distance = typeof clusterData.distance_to_cluster === "number"
        ? clusterData.distance_to_cluster
        : null;

    var profile = CLUSTER_PROFILES[cluster];
    var pca1 = clusterData.pc1;
    var pca2 = clusterData.pc2;

    if (!profile) {
        container.innerHTML =
            getBorrowerSummaryHtml(submittedPayload)
            + '<div class="tier-display">'
            + '  <div class="tier-badge" style="background-color: #666;">Cluster ' + escapeHtml(cluster) + '</div>'
            + '  <div class="tier-description">This cluster is not configured in <code>CLUSTER_PROFILES</code>. '
            + 'Add an entry for cluster "' + escapeHtml(cluster) + '" after checking your notebook output.</div>'
            + '</div>';
        return;
    }

    var html = ''
        + getBorrowerSummaryHtml(submittedPayload)
        + '<div class="tier-display">'
        + '  <div class="tier-badge" style="background-color: ' + profile.color + ';">'
        + escapeHtml(profile.name)
        + '  </div>'
        + '  <div class="tier-description">' + escapeHtml(profile.description) + '</div>'
        + '</div>'
        + '<div class="profile-stats">'
        + '  <h3 class="stats-title">Cluster Profile (Average Values)</h3>'
        + '  <div class="stats-grid">'
        + '    <div class="stat-item">'
        + '      <span class="stat-label">Avg Risk Proxy</span>'
        + '      <span class="stat-value risk-stat">' + escapeHtml(profile.avgRiskProxy) + '</span>'
        + '    </div>'
        + '    <div class="stat-item">'
        + '      <span class="stat-label">Avg Credit Amount</span>'
        + '      <span class="stat-value">' + escapeHtml(profile.avgCreditAmount) + '</span>'
        + '    </div>'
        + '    <div class="stat-item">'
        + '      <span class="stat-label">Avg Duration</span>'
        + '      <span class="stat-value">' + escapeHtml(profile.avgDuration) + '</span>'
        + '    </div>'
        + '    <div class="stat-item">'
        + '      <span class="stat-label">Avg Savings Score</span>'
        + '      <span class="stat-value">' + escapeHtml(profile.avgSavingsScore) + '</span>'
        + '    </div>'
        + '    <div class="stat-item">'
        + '      <span class="stat-label">Avg Checking Score</span>'
        + '      <span class="stat-value">' + escapeHtml(profile.avgCheckingScore) + '</span>'
        + '    </div>'
        + '    <div class="stat-item">'
        + '      <span class="stat-label">Dominant Housing</span>'
        + '      <span class="stat-value">' + escapeHtml(profile.dominantHousing) + '</span>'
        + '    </div>'
        + '    <div class="stat-item">'
        + '      <span class="stat-label">Dominant Purpose</span>'
        + '      <span class="stat-value">' + escapeHtml(profile.dominantPurpose) + '</span>'
        + '    </div>'
        + '  </div>'
        + '</div>'
        + '<div class="result-details">'
        + '  <div class="detail-item">'
        + '    <span class="detail-label">Cluster Number</span>'
        + '    <span class="detail-value">' + escapeHtml(cluster) + '</span>'
        + '  </div>';

    if (distance !== null) {
        html += ''
        + '  <div class="detail-item">'
        + '    <span class="detail-label">Distance to Centroid</span>'
        + '    <span class="detail-value">' + escapeHtml(distance.toFixed(4)) + '</span>'
        + '    <span class="detail-hint">Lower means the borrower is more typical of this segment.</span>'
        + '  </div>';
    }

    if (typeof pca1 === "number" && typeof pca2 === "number") {
        html += ''
        + '  <div class="detail-item">'
        + '    <span class="detail-label">PCA Coordinates</span>'
        + '    <span class="detail-value">PC1 ' + escapeHtml(pca1.toFixed(3)) + ' · PC2 ' + escapeHtml(pca2.toFixed(3)) + '</span>'
        + '  </div>';
    }

    html += ''
        + '  <div class="detail-item">'
        + '    <span class="detail-label">Model</span>'
        + '    <span class="detail-value">KMeans on PCA-reduced borrower features</span>'
        + '  </div>'
        + '</div>';

    container.innerHTML = html;
}

function updateProgress(step, state) {
    var indicator = document.getElementById("progressIndicator");
    var step1 = document.getElementById("progressStep1");
    var step2 = document.getElementById("progressStep2");
    var connector = document.querySelector(".progress-connector");

    if (state === "hide") {
        indicator.style.display = "none";
        return;
    }

    indicator.style.display = "flex";

    if (step === 1 && state === "active") {
        step1.className = "progress-step active";
        step2.className = "progress-step";
        connector.className = "progress-connector";
    } else if (step === 1 && state === "completed") {
        step1.className = "progress-step completed";
        connector.className = "progress-connector filled";
    } else if (step === 2 && state === "active") {
        step1.className = "progress-step completed";
        step2.className = "progress-step active";
        connector.className = "progress-connector filled";
    } else if (step === 2 && state === "completed") {
        step1.className = "progress-step completed";
        step2.className = "progress-step completed";
        connector.className = "progress-connector filled";
    }
}

async function predictSegment() {
    var btn = document.getElementById("classifyBtn");
    var classifyUrl = document.getElementById("classifyUrl").value.trim();

    if (!classifyUrl) {
        alert("Please configure the Classification API URL in the Settings section below.");
        return;
    }

    var payload;
    try {
        payload = collectInputs();
    } catch (error) {
        document.getElementById("resultsArea").style.display = "block";
        document.getElementById("classificationResult").innerHTML =
            '<p class="error-message">' + escapeHtml(error.message) + '</p>';
        return;
    }

    btn.disabled = true;
    btn.textContent = "Classifying...";

    document.getElementById("resultsArea").style.display = "block";
    document.getElementById("classificationResult").innerHTML =
        '<p class="loading">Sending borrower profile to the classification API...</p>';

    updateProgress(1, "active");

    try {
        updateProgress(1, "completed");
        updateProgress(2, "active");

        var response = await postData(classifyUrl, payload);
        var prediction = extractPrediction(response);

        renderResult(prediction, payload);
        updateProgress(2, "completed");

    } catch (error) {
        var errorMsg = error.message;

        if (error.name === "AbortError") {
            errorMsg = "Request timed out after 30 seconds. Common causes: "
                + "(1) the SageMaker endpoint is cold or still starting, "
                + "(2) the Lambda function timed out, or "
                + "(3) the API URL is incorrect.";
        } else if (errorMsg === "Failed to fetch") {
            errorMsg = "Could not reach the API. Check the URL, deployment status, and CORS configuration.";
        }

        document.getElementById("classificationResult").innerHTML =
            '<p class="error-message">Classification failed: ' + escapeHtml(errorMsg) + '</p>';
        updateProgress(0, "hide");
    } finally {
        btn.disabled = false;
        btn.textContent = "Classify Borrower";
    }
}

function loadExample(exampleId) {
    var data = EXAMPLES[exampleId];
    if (!data) { return; }

    Object.keys(data).forEach(function(key) {
        document.getElementById(key).value = data[key];
    });
}

function clearResults() {
    Object.keys(FIELD_CONFIG).forEach(function(fieldId) {
        document.getElementById(fieldId).value = "";
    });
    document.getElementById("resultsArea").style.display = "none";
    document.getElementById("classificationResult").innerHTML = "";
    updateProgress(0, "hide");
}

function loadSettings() {
    var classifyUrl = localStorage.getItem("bankRisk_classifyUrl") || "";
    document.getElementById("classifyUrl").value = classifyUrl;
}

function saveSettings() {
    var classifyUrl = document.getElementById("classifyUrl").value.trim();
    localStorage.setItem("bankRisk_classifyUrl", classifyUrl);

    var btn = document.getElementById("saveSettingsBtn");
    var originalText = btn.textContent;
    btn.textContent = "Saved!";
    btn.classList.add("btn-saved");

    setTimeout(function() {
        btn.textContent = originalText;
        btn.classList.remove("btn-saved");
    }, 1800);
}

document.addEventListener("DOMContentLoaded", function() {
    loadSettings();

    document.getElementById("classifyBtn").addEventListener("click", predictSegment);
    document.getElementById("clearBtn").addEventListener("click", clearResults);
    document.getElementById("saveSettingsBtn").addEventListener("click", saveSettings);

    var inputs = document.querySelectorAll(".form-grid input, .form-grid select");
    inputs.forEach(function(input) {
        input.addEventListener("keydown", function(e) {
            if (e.key === "Enter") {
                e.preventDefault();
                predictSegment();
            }
        });
    });

    var exampleButtons = document.querySelectorAll(".btn-example");
    exampleButtons.forEach(function(btn) {
        btn.addEventListener("click", function() {
            loadExample(this.getAttribute("data-example"));
        });
    });
});

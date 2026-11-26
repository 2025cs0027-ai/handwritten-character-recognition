
const canvas = document.getElementById("drawingCanvas");
const ctx = canvas.getContext("2d");

const colorPicker = document.getElementById("brushColor");

// CLASSIC MS PAINT COLOR PALETTE

const paintColors = [
    "#000000", "#FFFFFF", "#808080", "#C0C0C0",
    "#800000", "#FF0000", "#808000", "#FFFF00",
    "#008000", "#00FF00", "#008080", "#00FFFF",
    "#000080", "#0000FF",

    "#800080", "#FF00FF", "#808040", "#FFFF80",
    "#004000", "#80FF80", "#004040", "#80FFFF",
    "#000040", "#8080FF", "#400040", "#FF80FF",
    "#804000", "#FF8040"
];

const palette = document.getElementById("colorPalette");

paintColors.forEach((color, index) => {

    const swatch = document.createElement("button");

    swatch.className = "color-swatch";
    swatch.style.backgroundColor = color;
    swatch.title = color;

    if (color === colorPicker.value.toUpperCase()) {
        swatch.classList.add("selected");
    }

    swatch.addEventListener("click", () => {

        // Change the active drawing color
        colorPicker.value = color;

        // Remove previous selection
        document.querySelectorAll(".color-swatch").forEach(button => {
            button.classList.remove("selected");
        });

        // Highlight selected color
        swatch.classList.add("selected");

        // Automatically switch back to pencil
        erasing = false;

        document.getElementById("pencil").classList.add("active");
        document.getElementById("eraser").classList.remove("active");
    });

    palette.appendChild(swatch);
});

const brushSize = document.getElementById("brushSize");

let drawing = false;
let erasing = false;

// Initialize white canvas
function resetCanvas() {
    ctx.fillStyle = "#FFFFFF";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
}

resetCanvas();

function getPosition(event) {
    const rect = canvas.getBoundingClientRect();

    return {
        x: (event.clientX - rect.left) * canvas.width / rect.width,
        y: (event.clientY - rect.top) * canvas.height / rect.height
    };
}

// Start drawing
canvas.addEventListener("pointerdown", (event) => {
    drawing = true;
    canvas.setPointerCapture(event.pointerId);

    const pos = getPosition(event);

    ctx.beginPath();
    ctx.moveTo(pos.x, pos.y);
});

// Draw continuously
canvas.addEventListener("pointermove", (event) => {
    if (!drawing) return;

    const pos = getPosition(event);

    ctx.lineWidth = Number(brushSize.value);
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    ctx.strokeStyle = erasing ? "#FFFFFF" : colorPicker.value;

    ctx.lineTo(pos.x, pos.y);
    ctx.stroke();
});

function stopDrawing() {
    drawing = false;
    ctx.beginPath();
}

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);
canvas.addEventListener("lostpointercapture", stopDrawing);

// Pencil
document.getElementById("pencil").onclick = () => {
    erasing = false;
    document.getElementById("pencil").classList.add("active");
    document.getElementById("eraser").classList.remove("active");
};

// Eraser
document.getElementById("eraser").onclick = () => {
    erasing = true;
    document.getElementById("eraser").classList.add("active");
    document.getElementById("pencil").classList.remove("active");
};

// Clear
document.getElementById("clearButton").onclick = () => {
    resetCanvas();
    document.getElementById("prediction").textContent = "?";
    document.getElementById("confidence").textContent =
        "Your prediction will appear here.";
    document.getElementById("errorMessage").textContent = "";
    document.getElementById("processedPreview").classList.remove("visible");
};

// Open Paint
document.getElementById("startButton").onclick = () => {
    document.getElementById("welcomeWindow").classList.add("hidden");
    document.getElementById("paintWindow").classList.remove("hidden");
};

// Open Paint from desktop icon
document.getElementById("paintIcon").onclick = () => {
    document.getElementById("welcomeWindow").classList.add("hidden");
    document.getElementById("paintWindow").classList.remove("hidden");
};

// Close Paint
document.getElementById("closeButton").onclick = () => {
    document.getElementById("paintWindow").classList.add("hidden");
    document.getElementById("welcomeWindow").classList.remove("hidden");
};

// Upload image
document.getElementById("upload").addEventListener("change", (event) => {
    const file = event.target.files[0];
    if (!file) return;

    const image = new Image();

    image.onload = () => {
        resetCanvas();

        const scale = Math.min(
            canvas.width / image.width,
            canvas.height / image.height
        );

        const width = image.width * scale;
        const height = image.height * scale;

        ctx.drawImage(
            image,
            (canvas.width - width) / 2,
            (canvas.height - height) / 2,
            width,
            height
        );

        URL.revokeObjectURL(image.src);
    };

    image.src = URL.createObjectURL(file);
});

// Recognition
document.getElementById("recognizeButton").onclick = async () => {
    const predictionElement = document.getElementById("prediction");
    const confidenceElement = document.getElementById("confidence");
    const errorElement = document.getElementById("errorMessage");
    const previewElement = document.getElementById("processedPreview");

    errorElement.textContent = "";
    predictionElement.textContent = "...";
    confidenceElement.textContent = "Recognizing...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                image: canvas.toDataURL("image/png"),
                mode: document.getElementById("mode").value
            })
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.error || "Recognition failed.");
        }

        predictionElement.textContent = result.prediction;
        confidenceElement.textContent =
            `Confidence: ${result.confidence.toFixed(2)}%`;

        // Display the processed 28x28 image
        const processed = document.createElement("canvas");
        processed.width = 28;
        processed.height = 28;

        const processedCtx = processed.getContext("2d");
        const sourceImage = new Image();

        // The server can optionally return the processed image later.
        previewElement.classList.remove("visible");

    } catch (error) {
        predictionElement.textContent = "?";
        confidenceElement.textContent = "Recognition unsuccessful.";
        errorElement.textContent = error.message;
    }
};

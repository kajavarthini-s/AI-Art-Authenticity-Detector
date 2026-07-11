#  AI ART AUTHENTICITY DETECTOR

A dual-model machine learning application that classifies whether an artwork is authentic or AI-generated in real time. The application integrates two independently deployed Hugging Face Spaces through an interactive web interface, enabling users to analyze both general artwork and Ghibli-style artwork with a single interface.

--------------------------------------------------------------

## FEATURES

- General AI Artwork Detection
- Real vs AI-Generated Ghibli Artwork Detection
- Real-time inference through Hugging Face Spaces
- Interactive browser-based interface
- Confidence score visualization
- Dual-model architecture

--------------------------------------------------------------

##  TECH STACK

### Frontend
- HTML5
- CSS3
- JavaScript

### Machine Learning
- Python
- PyTorch
- EfficientNet-B4
- ONNX

### Deployment
- Gradio
- Hugging Face Spaces
- Gradio JavaScript Client

---------------------------------------------------------------

## MODELS

### General AI Art Detector
Detects whether an artwork is authentic or AI-generated.

### Ghibli Art Detector
Classifies Ghibli-style artwork as either authentic Studio Ghibli artwork or AI-generated artwork.

---------------------------------------------------------------

## HOW IT WORKS

1. Upload an artwork (From the testimage in assets or from one of your own).
2. Select the desired detector.
3. The web application communicates with the corresponding Hugging Face Space using the Gradio JavaScript Client.
4. The deployed machine learning model performs inference.
5. The prediction along with confidence scores is displayed instantly.

--------------------------------------------------------------

## RUNNING THE PROJECT

Clone the repository

```bash
git clone https://github.com/kajavarthini-s/AI-Art-Authenticity-Detector.git
```

Navigate into the project

```bash
cd AI-Art-Authenticity-Detector
```

Start a local server

```bash
python -m http.server 8000
```

Open your browser

```
http://localhost:8000
```

-----------------------------------------------------------------

##  PROJECT STRUCTURE

```text
AI-Art-Authenticity-Detector/
│
├── index.html
├── deployment/
│   └── app.py
│
├── models/
│   ├── ai_image_detector.onnx
│   └── ghibli_model.onnx
│
└── assets/
```

-------------------------------------------------------------------

## SCREENSHOTS

###  Homepage

![Homepage](assets/Screenshots/Homepage.png)

###  General Art Detection

![Authentic Artwork](assets/Screenshots/general-art.png)

![AI-Generated Artwork](assets/Screenshots/general-ai.png)

###  Ghibli Art Detection

![Authentic Ghibli](assets/Screenshots/ghibli-real.png)

![AI-Generated Ghibli](assets/Screenshots/ghibli-ai.png)

----------------------------------------------------------------------

##  TEAM CONTRIBUTIONS

This project was developed collaboratively, with each member contributing to different aspects of the system.

### Kajavarthini S

- Designed and developed the interactive frontend using HTML, CSS, and JavaScript.
- Integrated the frontend with the deployed Hugging Face Spaces using the Gradio JavaScript Client.
- Implemented the end-to-end inference workflow, enabling seamless communication between the web application and both deployed machine learning models for real-time predictions.
- Integrated the dual-model architecture into a unified user experience.

### Kamalashree

- Trained the **Real vs AI-Generated Ghibli Art** classification model using EfficientNet-B4.
- Evaluated and optimized the model for inference.
- Deployed the trained model as a Hugging Face Space.

### Padmapriya

- Developed and trained the **General AI Art vs Authentic Artwork** classification model.
- Evaluated the model for artwork authenticity detection.
- Deployed the trained model as a Hugging Face Space.

-------------------------------------------------------------------------

## Note

The web application communicates with two publicly deployed Hugging Face Spaces for inference. The repository includes the exported ONNX models along with the deployment script for the Ghibli classifier.

-------------------------------------------------------------------------

## License

This project is licensed under the MIT License.
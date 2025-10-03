# 🎬 Emotional Storyboard Generator

An AI-powered mini-project that generates **emotional storyboards** from text.  
It detects the **emotion of each sentence** in a story and creates storyboard panels either as **colored text boxes** or as **AI-generated images** using Stable Diffusion.

---

## 🚀 Features
- 📝 Enter any story → automatically split into scenes.  
- 🎭 Emotion detection using **DistilBERT** (joy, sadness, anger, fear, disgust, surprise, neutral).  
- 🎨 Two storyboard generation modes:
  - **Text Panels** → colored panels with sentences + emotions (fast).  
  - **AI Image Panels** → real image panels using Stable Diffusion (slower, GPU recommended).  
- 📐 Multiple layouts: vertical strip, 2x2 grid, 3x3 grid.  
- 📥 Download storyboard as PNG.

---

## 🛠️ Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/your-username/emotional-storyboard-generator.git
cd emotional-storyboard-generator

2. Install Python

Use Python 3.10.x

Download from python.org

During install: ✅ Add Python to PATH.

3. Create Virtual Environment
python -m venv venv

Activate:

Windows:

venv\Scripts\activate


Linux/Mac:

source venv/bin/activate

4. Install Requirements
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt

📦 Requirements

Create a file requirements.txt in the project root with:
torch==2.2.2
torchvision==0.17.2
torchaudio==2.2.2
transformers==4.44.2
datasets==2.21.0
evaluate==0.4.2
diffusers==0.30.2
accelerate==0.33.0
safetensors==0.4.4
scikit-learn==1.5.0
pandas==2.2.2
numpy==1.26.4
matplotlib==3.9.0
Pillow==10.4.0
tqdm==4.66.5
joblib==1.4.2
streamlit==1.37.1

📚 Training the Emotion Classifier

Run once to train and save the model:

python src/training/train_emotion.py
This creates:

saved_model/
  ├── config.json
  ├── pytorch_model.bin
  ├── tokenizer.json
  ├── label_encoder.pkl

🎨 Running the Streamlit 
streamlit run src/app/streamlit_app.py

🎭 Example Story to Test:
In the dark alleys of Mumbai, a boy named Rocky was born in poverty. 
His mother, though weak, always dreamed that her son would become powerful. 
Rocky grew up fighting on the streets, filled with anger and determination. 
When his mother died, his sadness turned into a burning rage. 
He set out on a journey to KGF, a place of fear and blood. 
With courage in his heart, he fought ruthless enemies and rose to power. 
Finally, Rocky stood tall, surprising everyone as the king of KGF.


📂 Project Structure

emotional-storyboard-generator/
│── data/                     # Dataset folder (CSV if needed)
│── saved_model/              # Trained emotion classifier
│── storyboard_outputs/       # Generated storyboards
│── src/
│   ├── training/
│   │   └── train_emotion.py  # Train emotion classifier
│   ├── models/
│   │   └── infer_pipeline.py # Inference / storyboard logic
│   └── app/
│       └── streamlit_app.py  # Streamlit UI
│── requirements.txt
│── README.md

⚠️ Notes

Text Panels mode runs on any laptop (no GPU needed).

AI Image Panels mode requires Stable Diffusion (needs GPU for speed, but can run on CPU slowly).

Make sure to train the model (train_emotion.py) at least once before using the app.

👨‍💻 Authors

Aditya M — MAlnad college of engineering, Information Science and engineering

# AI Music Generation

An end-to-end Deep Learning project that generates completely original, royalty-free piano compositions using a Long Short-Term Memory (LSTM) neural network. It includes a sleek, modern, glassmorphism web interface where users can generate, visualize, and download AI-composed tracks.

## Features
* **Custom LSTM Model**: Trained on hundreds of hours of classical piano performances from the MAESTRO dataset.
* **Modern Web UI**: A beautiful dark-themed interface built with Vanilla JS, HTML, and CSS (glassmorphism).
* **Dynamic Piano Roll**: A custom-built, glowing canvas visualizer that dynamically syncs with the audio playback, highlighting notes as they are played.
* **Advanced Controls**: Users can adjust the 'Creativity' (temperature) and the desired length of the generated music.
* **Export Options**: Download generated compositions instantly as `.mid` or `.wav` files.

## Tech Stack
* **Machine Learning**: Python, TensorFlow/Keras, numpy
* **Backend**: Flask (Python)
* **Audio Processing**: `music21`, `pretty_midi`, FluidSynth
* **Frontend**: HTML5, CSS3, Vanilla JavaScript, `@magenta/music` for MIDI parsing

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/ai-music-generation.git
   cd ai-music-generation
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install FluidSynth (Required for WAV conversion):**
   * **Windows:** Download from the [FluidSynth releases page](https://github.com/FluidSynth/fluidsynth/releases) and add it to your PATH.
   * **Mac:** `brew install fluidsynth`
   * **Linux:** `sudo apt-get install fluidsynth`

4. **Run the web application:**
   ```bash
   python app.py
   ```
   Open `http://localhost:5000` in your browser.

## Training the Model (Optional)
If you wish to train the model from scratch on your own machine or Google Colab:
1. Download the dataset: `python main.py download`
2. Preprocess the MIDI files: `python main.py preprocess`
3. Train the model: `python main.py train`

## License
MIT License

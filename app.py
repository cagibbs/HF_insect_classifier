import gradio as gr
import onnxruntime as ort
import numpy as np
import librosa
import io

# Class labels
CLASS_LABELS = [
    "Pterophylla_camellifolia", "Phaneroptera_nana", "Roeseliana_roeselii",
    "Chorthippus_brunneus", "Neotibicen_tibicen", "Neotibicen_pruinosus",
    "Neotibicen_robinsonianus", "Magicicada_cassini", "Neotibicen_lyricen",
    "Gryllotalpa_gryllotalpa", "Microcentrum_rhombifolium", "Neotibicen_canicularis",
    "Magicicada_septendecim", "Neocicada_hieroglyphica", "Neotibicen_linnei",
    "Quesada_gigas", "Gryllus_pennsylvanicus", "Neotibicen_superbus",
    "Acheta_domesticus", "Neoconocephalus_ensiger", "Hapithus_saltator",
    "Magicicada_tredecassini", "Oecanthus_fultoni", "Velarifictorus_micado",
    "Magicicada_septendecula", "Neocurtilla_hexadactyla", "Megatibicen_pronotalis",
    "Eunemobius_carolinus", "Orchelimum_nigripes", "Magicicada_tredecim",
    "Gryllus_veletis", "Diceroprocta_grossa", "Allonemobius_fasciatus",
    "Gryllus_assimilis", "Neoconocephalus_nebrascensis", "Megatibicen_dealbatus",
    "Magicicada_neotredecim", "Oecanthus_quadripunctatus", "Gryllodes_sigillatus",
    "Amblycorypha_oblongifolia", "Oecanthus_nigricornis", "Neotibicen_davisi",
    "Allonemobius_allardi", "Neoconocephalus_retusus", "Conocephalus_brevipennis",
    "Neoxabea_bipunctata", "Oecanthus_latipennis", "Paracyrtophyllus_robustus",
    "Okanagana_canadensis", "Neotibicen_winnemanna", "Diceroprocta_vitripennis",
    "Okanagana_rimosa", "Orchelimum_gladiator", "Neoconocephalus_triops",
    "Magicicada_tredecula", "Oecanthus_niveus", "Neotibicen_latifasciatus",
    "Scudderia_septentrionalis", "Megatibicen_resh", "Oecanthus_californicus",
    "Cyrtoxipha_columbiana", "Glaucopsaltria_viridis", "Cyrtoxipha_gundlachi",
    "Phyllopalpus_pulchellus", "Orchelimum_silvaticum", "Hadoa_texana",
    "Megatibicen_dorsatus", "Oecanthus_argentinus", "Allonemobius_tinnulus",
    "Diceroprocta_viridifascia", "Anaxipha_vernalis", "Miogryllus_verticalis",
    "Conocephalus_fasciatus", "Gryllus_rubens", "Microcentrum_retinerve",
    "Anabrus_simplex", "Neotibicen_similaris", "Anaxipha_tinnulenta",
    "Trimerotropis_verruculata", "Lea_floridensis", "Orchelimum_pulchellum"
]

# Load model once at startup
try:
    session = ort.InferenceSession("insect_classifier.onnx")
    print("✓ Model loaded successfully")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    session = None

def preprocess_audio(audio_path):
    audio_data, sr = librosa.load(audio_path, sr=48000)

    n_mels = 128
    fmax = 20000
    cutoff = 1000

    mel_spec = librosa.feature.melspectrogram(
        y=audio_data, sr=sr, n_mels=n_mels, fmax=fmax
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # High-pass filter
    cutoff_bin = int(n_mels * cutoff / fmax)
    mel_spec_db[:cutoff_bin, :] = 0

    # Normalize to [-1, 1]
    mel_spec_normalized = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
    mel_spec_normalized = 2 * mel_spec_normalized - 1

    return np.expand_dims(mel_spec_normalized, axis=0).astype(np.float32)

def predict(audio_path):
    if session is None:
        return "Model failed to load.", ""
    
    try:
        processed = preprocess_audio(audio_path)
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        result = session.run([output_name], {input_name: processed})[0]

        # Get top 3 predictions
        top3_indices = np.argsort(result[0])[::-1][:3]
        output = ""
        for i, idx in enumerate(top3_indices):
            species = CLASS_LABELS[idx].replace("_", " ")
            confidence = result[0][idx] * 100
            output += f"{i+1}. {species}: {confidence:.1f}%\n"

        top_species = CLASS_LABELS[top3_indices[0]].replace("_", " ")
        return top_species, output

    except Exception as e:
        return f"Error: {str(e)}", ""

# Gradio UI
demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath", label="Upload insect song (.wav)"),
    outputs=[
        gr.Text(label="Top Prediction"),
        gr.Text(label="Top 3 Predictions")
    ],
    title="Insect Song Classifier",
    description="Upload a .wav recording of an insect song to identify the species.",
)

if __name__ == "__main__":
    demo.launch()
```

Add this to your GitHub repo alongside your `insect_classifier.onnx` and `requirements.txt`. Also make sure `requirements.txt` includes:
```
gradio
onnxruntime
librosa
numpy
import os
import re
import numpy as np
from PIL import Image
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

SPECTROGRAM_DIR = './DementiaBank/spectrograms'
TEXT_DIR = './DementiaBank/text'
IMAGE_SIZE = (64, 64)

def extract_cha_features(cha_file_path):
    try:
        with open(cha_file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # Extract participant's speech lines
        par_lines = re.findall(r'\*PAR:\s*(.*?)\n', content)
        full_text = ' '.join(par_lines)
        
        # Basic text features
        words = re.findall(r'\b[a-zA-Z]+\b', full_text.lower())
        word_count = len(words)
        unique_words = len(set(words))
        
        if word_count == 0:
            return None
            
        # Calculate basic linguistic features
        avg_word_length = sum(len(word) for word in words) / word_count
        lexical_diversity = unique_words / word_count
        
        # Count filled pauses (ums, uhs, etc.)
        filled_pauses = len(re.findall(r'\b(um|uh|ah|er|mm|hm)\b', full_text.lower()))
        
        # Count repetitions (words repeated consecutively)
        repetitions = 0
        for i in range(1, len(words)):
            if words[i] == words[i-1]:
                repetitions += 1
                
        return np.array([word_count, unique_words, avg_word_length, 
                        lexical_diversity, filled_pauses, repetitions])
    except:
        return None

def load_and_process_data():
    image_features = []
    text_features = []
    labels = []
    participant_data = {}
    
    for group in ['Control', 'Dementia']:
        spec_dir = os.path.join(SPECTROGRAM_DIR, group)
        if os.path.exists(spec_dir):
            for file in os.listdir(spec_dir):
                if file.endswith('.png'):
                    match = re.match(r'(\d+)-(\d+)\.png', file)
                    if match:
                        participant_id = match.group(1)
                        session_id = match.group(2)
                        
                        img_path = os.path.join(spec_dir, file)
                        try:
                            img = Image.open(img_path).convert('L')
                            img = img.resize(IMAGE_SIZE)
                            img_array = np.array(img).flatten() / 255.0 
                            
                            if participant_id not in participant_data:
                                participant_data[participant_id] = {
                                    'group': group,
                                    'spec_features': [],
                                    'text_features': []
                                }
                            
                            participant_data[participant_id]['spec_features'].append(img_array)
                        except:
                            continue
        
        text_dir = os.path.join(TEXT_DIR, group, 'cookie')
        if os.path.exists(text_dir):
            for file in os.listdir(text_dir):
                if file.endswith('.cha'):
                    match = re.match(r'(\d+)-(\d+)\.cha', file)
                    if match:
                        participant_id = match.group(1)
                        session_id = match.group(2)
                        
                        cha_path = os.path.join(text_dir, file)
                        text_feats = extract_cha_features(cha_path)
                        
                        if text_feats is not None:
                            if participant_id not in participant_data:
                                participant_data[participant_id] = {
                                    'group': group,
                                    'spec_features': [],
                                    'text_features': []
                                }
                            
                            participant_data[participant_id]['text_features'].append(text_feats)
    
    for participant_id, data in participant_data.items():
        if len(data['spec_features']) == 0 and len(data['text_features']) == 0:
            continue
            
        spec_feat = np.mean(data['spec_features'], axis=0) if data['spec_features'] else np.zeros(IMAGE_SIZE[0] * IMAGE_SIZE[1])
    
        text_feat = np.mean(data['text_features'], axis=0) if data['text_features'] else np.zeros(6)
        
        combined_features = np.concatenate([spec_feat, text_feat])
        
        image_features.append(spec_feat)
        text_features.append(text_feat)
        labels.append(0 if data['group'] == 'Control' else 1)  # 0=Control, 1=Dementia
    
    return np.array(image_features), np.array(text_features), np.array(labels)

def main():
    print("Loading and processing data...")
    image_features, text_features, labels = load_and_process_data()
    
    print(f"Loaded data for {len(labels)} participants")
    print(f"Image features shape: {image_features.shape}")
    print(f"Text features shape: {text_features.shape}")
    
    combined_features = np.concatenate([image_features, text_features], axis=1)
    
    X_train, X_test, y_train, y_test = train_test_split(
        combined_features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("Training classifier...")
    mlp = MLPClassifier(
        hidden_layer_sizes=(200, 100),
        activation='relu',
        solver='adam',
        max_iter=500,
        random_state=42
    )
    
    mlp.fit(X_train_scaled, y_train)
    
    y_pred = mlp.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Accuracy: {accuracy:.2f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Control', 'Dementia']))
    
    X_train_img, X_test_img, y_train_img, y_test_img = train_test_split(
        image_features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    scaler_img = StandardScaler()
    X_train_img_scaled = scaler_img.fit_transform(X_train_img)
    X_test_img_scaled = scaler_img.transform(X_test_img)
    
    mlp_img = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
    mlp_img.fit(X_train_img_scaled, y_train_img)
    y_pred_img = mlp_img.predict(X_test_img_scaled)
    accuracy_img = accuracy_score(y_test_img, y_pred_img)
    
    print(f"\nImage-only accuracy: {accuracy_img:.2f}")
    
    X_train_txt, X_test_txt, y_train_txt, y_test_txt = train_test_split(
        text_features, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    scaler_txt = StandardScaler()
    X_train_txt_scaled = scaler_txt.fit_transform(X_train_txt)
    X_test_txt_scaled = scaler_txt.transform(X_test_txt)
    
    mlp_txt = MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500, random_state=42)
    mlp_txt.fit(X_train_txt_scaled, y_train_txt)
    y_pred_txt = mlp_txt.predict(X_test_txt_scaled)
    accuracy_txt = accuracy_score(y_test_txt, y_pred_txt)
    
    print(f"Text-only accuracy: {accuracy_txt:.2f}")

if __name__ == "__main__":
    main()
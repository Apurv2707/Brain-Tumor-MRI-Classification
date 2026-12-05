import streamlit as st
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import os

# Load label encoder and model
label_names = ['glioma', 'meningioma', 'no_tumor', 'pituitary']
model = models.resnet18(weights='DEFAULT')
model.fc = torch.nn.Linear(model.fc.in_features, len(label_names))
model.load_state_dict(torch.load("best_model.pth", map_location=torch.device('cpu')))
model.eval()

# Define transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

st.title("Brain Tumor MRI Classification")

mode = st.radio("Choose mode:", ["Single Image", "Batch Folder"])

if mode == "Single Image":
    uploaded_file = st.file_uploader("Upload an MRI Image", type=["jpg", "png", "jpeg"])

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded MRI Image", use_column_width=True)

        input_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            outputs = model(input_tensor)
            probs = F.softmax(outputs, dim=1)
            conf, preds = torch.max(probs, 1)

        st.write(f"### Prediction: {label_names[preds.item()].capitalize()}")
        st.write(f"Confidence: {conf.item()*100:.2f}%")

        st.bar_chart(probs.flatten().numpy())

elif mode == "Batch Folder":
    folder_path = st.text_input("Enter the folder path containing MRI images:")

    if folder_path and os.path.isdir(folder_path):
        results = []
        for fname in os.listdir(folder_path):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                try:
                    img_path = os.path.join(folder_path, fname)
                    image = Image.open(img_path).convert("RGB")
                    input_tensor = transform(image).unsqueeze(0)
                    with torch.no_grad():
                        outputs = model(input_tensor)
                        probs = F.softmax(outputs, dim=1)
                        conf, preds = torch.max(probs, 1)

                    results.append({
                        "filename": fname,
                        "prediction": label_names[preds.item()],
                        "confidence": round(conf.item() * 100, 2)
                    })
                except Exception as e:
                    results.append({"filename": fname, "prediction": "Error", "confidence": str(e)})

        if results:
            st.write("## Batch Predictions")
            st.dataframe(results)
    elif folder_path:
        st.error("Invalid folder path. Please check the path and try again.")

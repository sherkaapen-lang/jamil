import gradio as gr
import torch
import torch.nn.functional as F
from torchvision import transforms
import timm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
classes = ['airport_inside', 'artstudio', 'auditorium', 'bakery', 'bar']

# Modelni yuklash
model = timm.create_model('resnet34', pretrained=False, num_classes=5)
try:
    model.load_state_dict(torch.load('best_model_5.pth', map_location=device))
except:
    print("best_model_5.pth topilmadi, pretrained weights ishlatiladi.")
model = model.to(device)
model.eval()

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict(img):
    if img is None:
        return "Rasm yuklang"
    img_tensor = val_transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)[0]
    return {classes[i]: float(probs[i]) for i in range(5)}

interface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(num_top_classes=5),
    title="MIT Indoor 5 Classifier"
)

if __name__ == '__main__':
    interface.launch()

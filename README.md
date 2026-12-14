# MIT Indoor 5 Classifier

Bu proyekt MIT Indoor datasetidan 5 ta klassni (airport_inside, artstudio, auditorium, bakery, bar) klassifikatsiya qiladi.

## Ishga tushirish
1. Kutubxonalarni o'rnating:
```bash
pip install torch torchvision timm gradio kagglehub
```
2. Datasetni yuklang:
```bash
python prepare_dataset.py
```
3. Modelni o'qiting:
```bash
python train.py
```
4. Gradio interfeysini ishga tushiring:
```bash
python app.py
```

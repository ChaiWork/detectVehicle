from ultralytics import YOLO

# Create a new YOLO model from scratch
model = YOLO("yolo26n.yaml")

# 2. Train the model
# Using 50 epochs ensures the model actually learns the patterns
results = model.train(
    data="config.yaml",
    epochs=100,
    imgsz=960,
    batch=8,
    device="cpu",
    workers=0
)
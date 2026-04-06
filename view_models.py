import joblib
import os

print("📂 Loading all saved models...\n")

model_files = [f for f in os.listdir('models') if f.endswith('.pkl')]

for file in model_files:
    model_path = os.path.join('models', file)
    model = joblib.load(model_path)

    # Get model name from filename
    model_name = file.replace('_class.pkl', '').replace('_reg.pkl', '').replace('_', ' ')

    print(f"✅ Loaded: {model_name}")
    print(f"   File size : {os.path.getsize(model_path) / 1024:.1f} KB")
    print(f"   Model type: {type(model.named_steps['model']).__name__}")
    print("-" * 60)

print("\n🎉 All models loaded successfully!")
print("These are ready to use for predictions.")
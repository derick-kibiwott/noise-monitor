import subprocess
import sys


def setup_project():
  print("1/2 Installing Python packages from requirements.txt...")
  subprocess.check_call(
      [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"]
  )

  print("\n2/2 Building custom model folder...")
  subprocess.check_call([sys.executable, "setup_model.py"])

  print("\n🎉 Setup complete! Run 'python app.py' to start the app.")


if __name__ == "__main__":
  setup_project()

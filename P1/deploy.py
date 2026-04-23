#!/usr/bin/env python3
"""
==================================================================
DEPLOYMENT HELPER SCRIPT
==================================================================
This script helps deploy the Career Placement Forecasting System
to various platforms.

Usage:
python deploy.py [platform]

Platforms:
- local: Run locally (default)
- ngrok: Create public tunnel with ngrok
- streamlit-cloud: Prepare for Streamlit Cloud
- heroku: Prepare for Heroku deployment

==================================================================
"""

import os
import sys
import subprocess
import platform

def run_command(command, description=""):
    """Run a shell command and return success status."""
    print(f"[*] {description}")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"[✓] {description} completed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"[✗] {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def check_requirements():
    """Check if all required files exist."""
    required_files = [
        "streamlit_app.py",
        "dataset.csv",
        "best_model.pkl",
        "scaler.pkl",
        "encoders.pkl",
        "feature_columns.pkl"
    ]

    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)

    if missing_files:
        print("[✗] Missing required files:")
        for file in missing_files:
            print(f"    - {file}")
        print("\nRun the setup first:")
        print("python dataset_generation.py")
        print("python preprocess.py")
        print("python model.py")
        return False

    print("[✓] All required files found")
    return True

def deploy_local():
    """Deploy locally."""
    print("\n" + "="*60)
    print("LOCAL DEPLOYMENT")
    print("="*60)

    if not check_requirements():
        return

    print("\n[*] Starting Streamlit app locally...")
    print("App will be available at: http://localhost:8501")
    print("Press Ctrl+C to stop the server")

    # Determine Python executable
    python_cmd = "python"
    if platform.system() == "Windows":
        python_cmd = "python"

    command = f"{python_cmd} -m streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0"
    print(f"Running: {command}")

    try:
        subprocess.run(command, shell=True)
    except KeyboardInterrupt:
        print("\n[✓] Server stopped")

def deploy_ngrok():
    """Deploy with ngrok for public access."""
    print("\n" + "="*60)
    print("NGROK DEPLOYMENT (Public URL)")
    print("="*60)

    if not check_requirements():
        return

    # Check if ngrok is installed
    try:
        import pyngrok
        print("[✓] pyngrok is available")
    except ImportError:
        print("[!] Installing pyngrok...")
        if not run_command("pip install pyngrok", "Installing pyngrok"):
            print("[✗] Failed to install pyngrok. Install manually: pip install pyngrok")
            return

    print("\n[*] Starting ngrok tunnel...")
    print("This will create a public URL for your app")

    try:
        from pyngrok import ngrok

        # Kill any existing tunnels
        ngrok.kill()

        # Start tunnel
        public_url = ngrok.connect(8501)
        print(f"[✓] Public URL: {public_url}")

        print("\n[*] Starting Streamlit app...")
        print("Keep this terminal open. Close with Ctrl+C")

        # Start Streamlit in background
        import threading
        import time

        def start_streamlit():
            os.system("streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0")

        streamlit_thread = threading.Thread(target=start_streamlit)
        streamlit_thread.daemon = True
        streamlit_thread.start()

        print(f"\n🎉 Your app is now live at: {public_url}")
        print("Share this URL with others!")
        print("Press Ctrl+C to stop...")

        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[*] Stopping servers...")
            ngrok.kill()
            print("[✓] Servers stopped")

    except Exception as e:
        print(f"[✗] Ngrok deployment failed: {e}")
        print("Make sure you have ngrok installed and authenticated")

def prepare_streamlit_cloud():
    """Prepare for Streamlit Cloud deployment."""
    print("\n" + "="*60)
    print("STREAMLIT CLOUD PREPARATION")
    print("="*60)

    if not check_requirements():
        return

    print("\n[*] Checking requirements.txt...")
    if not os.path.exists("requirements.txt"):
        print("[!] Creating requirements.txt...")
        with open("requirements.txt", "w") as f:
            f.write("""numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
streamlit==1.28.1
plotly==5.17.0
matplotlib==3.7.2
seaborn==0.12.2
""")
        print("[✓] requirements.txt created")

    print("\n[*] Creating .gitignore...")
    gitignore_content = """__pycache__/
*.pyc
*.pyo
*.pyd
.Python
env/
venv/
.venv/
pip-log.txt
pip-delete-this-directory.txt
.tox/
.coverage
.coverage.*
.cache
nosetests.xml
coverage.xml
*.cover
*.log
.git
.mypy_cache
.pytest_cache
.hypothesis
"""
    with open(".gitignore", "w") as f:
        f.write(gitignore_content)
    print("[✓] .gitignore created")

    print("\n" + "="*60)
    print("DEPLOYMENT INSTRUCTIONS FOR STREAMLIT CLOUD")
    print("="*60)
    print("1. Push your code to GitHub:")
    print("   git init")
    print("   git add .")
    print("   git commit -m 'Initial commit'")
    print("   git branch -M main")
    print("   git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git")
    print("   git push -u origin main")
    print()
    print("2. Go to https://share.streamlit.io")
    print("3. Connect your GitHub account")
    print("4. Select your repository")
    print("5. Set main file path: streamlit_app.py")
    print("6. Click 'Deploy'")
    print()
    print("Your app will be live in 2-3 minutes! 🎉")

def prepare_heroku():
    """Prepare for Heroku deployment."""
    print("\n" + "="*60)
    print("HEROKU PREPARATION")
    print("="*60)

    if not check_requirements():
        return

    print("\n[*] Creating Procfile...")
    procfile_content = "web: streamlit run streamlit_app.py --server.port $PORT --server.headless true --server.enableCORS false --server.enableXsrfProtection false"
    with open("Procfile", "w") as f:
        f.write(procfile_content)
    print("[✓] Procfile created")

    print("\n[*] Creating setup.sh...")
    setup_content = """mkdir -p ~/.streamlit/
echo "[server]
headless = true
port = $PORT
enableCORS = false
enableXsrfProtection = false
" > ~/.streamlit/config.toml"""
    with open("setup.sh", "w") as f:
        f.write(setup_content)
    print("[✓] setup.sh created")

    print("\n" + "="*60)
    print("DEPLOYMENT INSTRUCTIONS FOR HEROKU")
    print("="*60)
    print("1. Install Heroku CLI")
    print("2. Login to Heroku: heroku login")
    print("3. Create app: heroku create your-app-name")
    print("4. Deploy: git push heroku main")
    print("5. Open app: heroku open")
    print()
    print("Note: Heroku free tier may sleep after inactivity")

def main():
    """Main deployment function."""
    print("🎓 Career Placement Forecasting System - Deployment Helper")
    print("="*70)

    if len(sys.argv) < 2:
        platform_choice = "local"
    else:
        platform_choice = sys.argv[1].lower()

    if platform_choice == "local":
        deploy_local()
    elif platform_choice == "ngrok":
        deploy_ngrok()
    elif platform_choice == "streamlit-cloud":
        prepare_streamlit_cloud()
    elif platform_choice == "heroku":
        prepare_heroku()
    else:
        print(f"[✗] Unknown platform: {platform_choice}")
        print("Available platforms: local, ngrok, streamlit-cloud, heroku")
        sys.exit(1)

if __name__ == "__main__":
    main()
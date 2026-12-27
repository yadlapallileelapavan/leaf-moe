# Putting the leaf app to use

## 1. On this computer
Double-click `run_leaf_app.bat`. The app opens at http://localhost:8058.

## 2. On a phone, same Wi-Fi
1. Double-click `run_leaf_app_on_phone.bat`. If Windows asks, allow access on private networks.
2. Type the address it shows into the phone's browser.
3. Tap "Take a photo". The phone does the work; the photo is not uploaded.

Over plain Wi-Fi the app needs the computer to stay on. Installing it and using it offline needs step 3,
because browsers allow that only on secure (https) addresses.

## 3. Online, with GitHub Pages (free)
Nothing has been uploaded yet. When the GitHub account is ready:
1. Create an empty public repository.
2. Push this folder to its `main` branch.
3. In the repository, open Settings, then Pages, and set Source to "GitHub Actions".
4. Open the Actions tab and wait for "Publish the leaf app" to turn green. If it ran before step 3, run it again.
5. Open the address it shows on a phone, then choose "Add to Home screen". It now also works without internet.

## 4. On a Raspberry Pi 4/5 or Jetson Nano
A 64-bit system is needed.
1. Copy the `edge` folder to the board.
2. In that folder, run:

       python3 -m venv env
       . env/bin/activate
       pip install -r requirements.txt
       python3 benchmark.py
       python3 predict.py photo.jpg

3. `benchmark.py` writes `result-<name>.json`. Copy that file back. It holds the device name, speed, memory and accuracy.

Run it three times with nothing else open, and note whether the board has a fan. On a Jetson Nano the old system ships with
Python 3.6, which current ONNX Runtime does not support. Install a newer Python first, or use the Pi.
